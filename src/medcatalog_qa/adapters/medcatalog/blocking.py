"""DuckDB SQL blocking + RapidFuzz multi-field candidate retrieval."""

from __future__ import annotations

import re

import duckdb
from rapidfuzz import fuzz

from medcatalog_qa.core.contracts import (
    BlockingCandidate,
    IncomingHospitalItem,
    MasterDeviceRecord,
)

_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_COMPANY_SUFFIXES = frozenset(
    {
        "inc",
        "incorporated",
        "llc",
        "ltd",
        "limited",
        "corp",
        "corporation",
        "company",
        "co",
        "gmbh",
        "sa",
        "ag",
        "bv",
        "nv",
        "lp",
        "medical",
        "healthcare",
        "surgical",
        "devices",
        "products",
        "technologies",
        "international",
    }
)
_DESC_STOPWORDS = frozenset(
    {
        "with",
        "from",
        "that",
        "this",
        "have",
        "will",
        "your",
        "used",
        "only",
        "each",
        "unit",
        "units",
        "pack",
        "case",
        "size",
        "type",
        "model",
        "code",
        "sterile",
        "nonsterile",
        "single",
        "reusable",
        "disposable",
        "patient",
        "device",
        "medical",
        "surgical",
        "hospital",
        "system",
        "latex",
        "natural",
        "rubber",
        "free",
        "contains",
        "made",
    }
)


def normalize_catalog(value: str) -> str:
    """Uppercase alphanumeric normalization for catalog numbers."""
    return _NON_ALNUM_RE.sub("", value.upper())


def _catalog_variants(value: str) -> list[str]:
    parts = [normalize_catalog(part) for part in re.split(r"[;,/]+", value)]
    return [part for part in parts if part]


def _normalize_company(value: str) -> str:
    tokens = [
        tok for tok in _TOKEN_RE.findall(value.lower()) if tok not in _COMPANY_SUFFIXES
    ]
    if tokens:
        return " ".join(tokens)
    return " ".join(_TOKEN_RE.findall(value.lower()))


def _extract_company_token(value: str) -> str:
    tokens = [
        tok for tok in _TOKEN_RE.findall(value.lower()) if tok not in _COMPANY_SUFFIXES
    ]
    if tokens:
        return tokens[0]
    fallback = _TOKEN_RE.findall(value.lower())
    return fallback[0] if fallback else ""


def _extract_brand_prefix(value: str) -> str:
    alnum = normalize_catalog(value).lower()
    return alnum[:4]


def _extract_keywords(text: str, max_tokens: int = 5) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()
    for tok in _TOKEN_RE.findall(text.lower()):
        if len(tok) < 4 or tok in _DESC_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        candidates.append(tok)
    candidates.sort(key=len, reverse=True)
    return candidates[:max_tokens]


class CatalogBlocker:
    """Two-stage blocker: DuckDB SQL candidate pruning followed by RapidFuzz ranking."""

    def __init__(self, master_records: list[MasterDeviceRecord]) -> None:
        self._records = master_records
        self._by_id: dict[str, MasterDeviceRecord] = {
            rec.record_id: rec for rec in master_records
        }
        self._conn = duckdb.connect(":memory:")
        self._build_index(master_records)

    def _build_index(self, master_records: list[MasterDeviceRecord]) -> None:
        self._conn.execute(
            """
            CREATE TABLE master_catalog (
                record_id VARCHAR PRIMARY KEY,
                catalog_number VARCHAR,
                norm_catalog VARCHAR,
                brand_name VARCHAR,
                norm_brand VARCHAR,
                brand_prefix VARCHAR,
                company_name VARCHAR,
                norm_company VARCHAR,
                company_token VARCHAR,
                medical_specialty VARCHAR,
                device_description VARCHAR,
                product_code_name VARCHAR,
                search_blob VARCHAR
            )
            """
        )
        rows = []
        for rec in master_records:
            norm_cat = normalize_catalog(rec.catalog_number)
            norm_brand = normalize_catalog(rec.brand_name).lower()
            brand_prefix = _extract_brand_prefix(rec.brand_name)
            norm_company = _normalize_company(rec.company_name)
            company_token = _extract_company_token(rec.company_name)
            search_blob = (
                f"{rec.brand_name} {rec.company_name} {rec.device_description} "
                f"{rec.product_code_name} {rec.version_or_model_number}"
            ).lower()
            rows.append(
                (
                    rec.record_id,
                    rec.catalog_number,
                    norm_cat,
                    rec.brand_name,
                    norm_brand,
                    brand_prefix,
                    rec.company_name,
                    norm_company,
                    company_token,
                    rec.medical_specialty,
                    rec.device_description,
                    rec.product_code_name,
                    search_blob,
                )
            )
        if rows:
            self._conn.executemany(
                "INSERT INTO master_catalog VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def close(self) -> None:
        self._conn.close()

    def retrieve(
        self,
        incoming: IncomingHospitalItem,
        top_k: int = 5,
        sql_limit: int = 40,
    ) -> list[BlockingCandidate]:
        """Run DuckDB SQL blocking (max 40 rows) then RapidFuzz multi-field scoring."""
        if not self._records:
            return []

        norm_in_cat = normalize_catalog(incoming.raw_catalog_number)
        cat_prefix = norm_in_cat[:4] if len(norm_in_cat) >= 4 else ""
        in_brand_alnum = normalize_catalog(incoming.raw_brand_name).lower()
        in_brand_prefix = _extract_brand_prefix(incoming.raw_brand_name)
        in_company_token = _extract_company_token(incoming.raw_manufacturer)
        keywords = _extract_keywords(
            f"{incoming.raw_brand_name} {incoming.raw_description}", max_tokens=5
        )
        in_spec = incoming.stated_medical_specialty.strip().lower()

        params: list[object] = []
        cat_exact_expr = "0"
        if norm_in_cat:
            cat_exact_expr = "CASE WHEN norm_catalog = ? THEN 1 ELSE 0 END"
            params.append(norm_in_cat)

        cat_prefix_expr = "0"
        if cat_prefix:
            cat_prefix_expr = (
                "CASE WHEN norm_catalog LIKE ? || '%' OR contains(norm_catalog, ?) "
                "THEN 1 ELSE 0 END"
            )
            params.extend([cat_prefix, cat_prefix])

        brand_expr = "0"
        if len(in_brand_prefix) >= 3:
            brand_token = in_brand_alnum[:6] if len(in_brand_alnum) >= 6 else in_brand_prefix
            brand_expr = (
                "CASE WHEN brand_prefix = ? OR contains(norm_brand, ?) THEN 1 ELSE 0 END"
            )
            params.extend([in_brand_prefix, brand_token])

        company_expr = "0"
        if len(in_company_token) >= 3:
            company_expr = (
                "CASE WHEN company_token = ? OR contains(norm_company, ?) THEN 1 ELSE 0 END"
            )
            params.extend([in_company_token, in_company_token])

        if keywords:
            kw_terms = ["CASE WHEN contains(search_blob, ?) THEN 1 ELSE 0 END" for _ in keywords]
            kw_expr = "(" + " + ".join(kw_terms) + ")"
            params.extend(keywords)
        else:
            kw_expr = "0"

        spec_expr = "0"
        if in_spec:
            spec_expr = "CASE WHEN lower(medical_specialty) = ? THEN 1 ELSE 0 END"
            params.append(in_spec)

        sql = f"""
            WITH blocked AS (
                SELECT
                    record_id,
                    catalog_number,
                    norm_catalog,
                    brand_name,
                    company_name,
                    medical_specialty,
                    device_description,
                    product_code_name,
                    ({cat_exact_expr}) AS cat_exact_hit,
                    ({cat_prefix_expr}) AS cat_prefix_hit,
                    ({brand_expr}) AS brand_hit,
                    ({company_expr}) AS company_hit,
                    ({kw_expr}) AS kw_hits,
                    ({spec_expr}) AS spec_hit
                FROM master_catalog
            )
            SELECT
                record_id,
                catalog_number,
                norm_catalog,
                brand_name,
                company_name,
                medical_specialty,
                device_description,
                product_code_name,
                cat_exact_hit,
                cat_prefix_hit,
                brand_hit,
                company_hit,
                kw_hits,
                spec_hit
            FROM blocked
            WHERE cat_exact_hit = 1
               OR cat_prefix_hit = 1
               OR brand_hit = 1
               OR company_hit = 1
               OR kw_hits >= 1
            ORDER BY (
                cat_exact_hit * 100
                + cat_prefix_hit * 25
                + brand_hit * 20
                + company_hit * 12
                + kw_hits * 6
                + spec_hit * 2
            ) DESC,
            record_id ASC
            LIMIT ?
        """
        params.append(sql_limit)
        blocked_rows = self._conn.execute(sql, params).fetchall()

        in_brand_l = incoming.raw_brand_name.strip().lower()
        in_comp_norm = _normalize_company(incoming.raw_manufacturer)
        in_desc_l = incoming.raw_description.strip().lower()

        scored: list[BlockingCandidate] = []
        for row in blocked_rows:
            (
                record_id,
                cand_catalog,
                cand_norm_cat,
                cand_brand,
                cand_company,
                cand_spec,
                cand_desc,
                cand_pc_name,
                cat_exact_hit,
                cat_prefix_hit,
                brand_hit,
                company_hit,
                kw_hits,
                _spec_hit,
            ) = row

            cand_cat_variants = _catalog_variants(cand_catalog)
            catalog_exact = bool(
                norm_in_cat
                and (norm_in_cat == cand_norm_cat or norm_in_cat in cand_cat_variants)
            )

            cand_brand_l = cand_brand.strip().lower()
            brand_sim = 0.0
            if in_brand_l and cand_brand_l:
                brand_sim = (
                    0.5 * fuzz.WRatio(in_brand_l, cand_brand_l)
                    + 0.5 * fuzz.token_set_ratio(in_brand_l, cand_brand_l)
                ) / 100.0

            cand_comp_norm = _normalize_company(cand_company)
            company_sim = 0.0
            if in_comp_norm and cand_comp_norm:
                company_sim = fuzz.token_set_ratio(in_comp_norm, cand_comp_norm) / 100.0

            cand_full_desc = f"{cand_desc} {cand_pc_name}".strip().lower()
            desc_sim = 0.0
            if in_desc_l and cand_full_desc:
                desc_sim = fuzz.token_set_ratio(in_desc_l, cand_full_desc) / 100.0

            if norm_in_cat:
                if catalog_exact:
                    cat_sim = 1.0
                elif cand_norm_cat:
                    cat_sim = fuzz.WRatio(norm_in_cat, cand_norm_cat) / 100.0
                else:
                    cat_sim = 0.0
                lexical_score = (
                    0.45 * cat_sim
                    + 0.25 * brand_sim
                    + 0.15 * company_sim
                    + 0.15 * desc_sim
                )
            else:
                # Re-weight across non-catalog fields when hospital catalog number is missing.
                lexical_score = 0.86 * (
                    0.45 * brand_sim + 0.25 * company_sim + 0.30 * desc_sim
                )

            lexical_score = max(0.0, min(1.0, round(lexical_score, 4)))

            reasons: list[str] = []
            if catalog_exact or cat_exact_hit:
                reasons.append("catalog_exact")
            elif cat_prefix_hit:
                reasons.append("catalog_prefix")
            if brand_hit:
                reasons.append("brand_prefix")
            if company_hit:
                reasons.append("company_token")
            if kw_hits:
                reasons.append(f"kw:{kw_hits}")

            master_rec = self._by_id.get(record_id)
            scored.append(
                BlockingCandidate(
                    master_id=record_id,
                    brand_name=cand_brand,
                    catalog_number=cand_catalog,
                    company_name=cand_company,
                    medical_specialty=cand_spec,
                    device_description=cand_desc,
                    is_single_use=master_rec.is_single_use if master_rec else None,
                    is_labeled_as_nrl=master_rec.is_labeled_as_nrl if master_rec else None,
                    is_labeled_as_no_nrl=(
                        master_rec.is_labeled_as_no_nrl if master_rec else None
                    ),
                    is_rx=master_rec.is_rx if master_rec else None,
                    is_otc=master_rec.is_otc if master_rec else None,
                    device_count_in_base_package=(
                        master_rec.device_count_in_base_package if master_rec else None
                    ),
                    lexical_score=lexical_score,
                    catalog_exact=catalog_exact,
                    blocking_reason=",".join(reasons) if reasons else "sql_fallback",
                )
            )

        scored.sort(
            key=lambda c: (c.catalog_exact, c.lexical_score),
            reverse=True,
        )
        return scored[:top_k]
