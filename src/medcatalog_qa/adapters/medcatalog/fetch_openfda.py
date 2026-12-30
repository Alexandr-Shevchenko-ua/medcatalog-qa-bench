"""Fetch and normalize CC0-clean FDA UDI device records from openFDA.

Strictly excludes proprietary fields such as ``labeler_duns_number`` (D&B)
and ``gmdn_terms`` (GMDN Agency copyright) while preserving CC0 UDI fields and
openFDA product code metadata.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from medcatalog_qa.core.contracts import MasterDeviceRecord

LOGGER = logging.getLogger(__name__)

OPENFDA_UDI_ENDPOINT = "https://api.fda.gov/device/udi.json"
DEFAULT_MASTER_PATH = Path("data/openfda_master_catalog.jsonl")
DEFAULT_UNSEEN_PATH = Path("data/openfda_unseen_pool.jsonl")

TARGET_QUERIES: tuple[tuple[str, int], ...] = (
    ("is_labeled_as_nrl:true AND _exists_:catalog_number", 80),
    ("is_labeled_as_no_nrl:true AND is_single_use:true AND _exists_:catalog_number", 80),
    ("is_otc:true AND _exists_:catalog_number", 70),
    ("device_count_in_base_package:[2 TO 1000] AND _exists_:catalog_number", 80),
    (
        'product_codes.openfda.medical_specialty_description:"Cardiovascular" '
        "AND _exists_:catalog_number",
        70,
    ),
    (
        'product_codes.openfda.medical_specialty_description:"Orthopedic" '
        "AND _exists_:catalog_number",
        70,
    ),
    (
        'product_codes.openfda.medical_specialty_description:"Anesthesiology" '
        "AND _exists_:catalog_number",
        70,
    ),
    (
        'product_codes.openfda.medical_specialty_description:"General Hospital" '
        "AND _exists_:catalog_number",
        70,
    ),
    (
        'product_codes.openfda.medical_specialty_description:"General & Plastic Surgery" '
        "AND _exists_:catalog_number",
        70,
    ),
)

FORBIDDEN_TERMS: tuple[str, ...] = ("duns", "gmdn")


def _parse_optional_bool(value: Any) -> bool | None:
    """Convert openFDA string/bool flags into Python bool or None."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    return None


def _parse_optional_int(value: Any) -> int | None:
    """Convert openFDA numeric count fields into int or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.isdigit():
            return int(cleaned)
    return None


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split()).strip()


def normalize_openfda_record(raw: dict[str, Any]) -> MasterDeviceRecord | None:
    """Normalize a raw openFDA UDI payload into a CC0-clean MasterDeviceRecord.

    Returns ``None`` if required fields are missing or empty.
    """
    record_id = _clean_text(raw.get("public_device_record_key"))
    brand_name = _clean_text(raw.get("brand_name"))
    catalog_number = _clean_text(raw.get("catalog_number"))
    company_name = _clean_text(raw.get("company_name"))
    device_description = _clean_text(raw.get("device_description"))

    product_codes = raw.get("product_codes")
    if not isinstance(product_codes, list) or not product_codes:
        return None
    first_pc = product_codes[0] if isinstance(product_codes[0], dict) else {}
    openfda_meta = first_pc.get("openfda") if isinstance(first_pc.get("openfda"), dict) else {}
    medical_specialty = _clean_text(openfda_meta.get("medical_specialty_description"))

    if not all(
        [
            record_id,
            brand_name,
            catalog_number,
            company_name,
            device_description,
            medical_specialty,
        ]
    ):
        return None

    record = MasterDeviceRecord(
        record_id=record_id,
        brand_name=brand_name,
        version_or_model_number=_clean_text(raw.get("version_or_model_number")),
        catalog_number=catalog_number,
        company_name=company_name,
        device_description=device_description,
        is_single_use=_parse_optional_bool(raw.get("is_single_use")),
        is_labeled_as_nrl=_parse_optional_bool(raw.get("is_labeled_as_nrl")),
        is_labeled_as_no_nrl=_parse_optional_bool(raw.get("is_labeled_as_no_nrl")),
        is_rx=_parse_optional_bool(raw.get("is_rx")),
        is_otc=_parse_optional_bool(raw.get("is_otc")),
        device_count_in_base_package=_parse_optional_int(raw.get("device_count_in_base_package")),
        product_code=_clean_text(first_pc.get("code")),
        product_code_name=_clean_text(first_pc.get("name")),
        device_class=_clean_text(openfda_meta.get("device_class")),
        medical_specialty=medical_specialty,
    )

    serialized_lower = record.model_dump_json().lower()
    if any(term in serialized_lower for term in FORBIDDEN_TERMS):
        return None
    return record


def fetch_openfda_catalog(
    master_size: int = 400,
    unseen_size: int = 50,
    timeout_seconds: float = 30.0,
) -> tuple[list[MasterDeviceRecord], list[MasterDeviceRecord]]:
    """Fetch, filter, and deduplicate real FDA UDI records into master and unseen pools."""
    deduped: dict[str, MasterDeviceRecord] = {}
    seen_catalog_company: set[tuple[str, str]] = set()

    with httpx.Client(timeout=timeout_seconds) as client:
        for query, limit in TARGET_QUERIES:
            resp = client.get(
                OPENFDA_UDI_ENDPOINT,
                params={"search": query, "limit": limit},
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            for raw_item in results:
                if not isinstance(raw_item, dict):
                    continue
                record = normalize_openfda_record(raw_item)
                if record is None or record.record_id in deduped:
                    continue
                cat_comp_key = (
                    record.catalog_number.upper(),
                    record.company_name.upper(),
                )
                if cat_comp_key in seen_catalog_company:
                    continue
                seen_catalog_company.add(cat_comp_key)
                deduped[record.record_id] = record

    sorted_records = sorted(deduped.values(), key=lambda r: r.record_id)
    master_records = sorted_records[:master_size]
    master_catalog_nums = {r.catalog_number.upper() for r in master_records}
    master_brands = {r.brand_name.upper() for r in master_records}

    unseen_candidates = [
        r
        for r in sorted_records[master_size:]
        if r.catalog_number.upper() not in master_catalog_nums
        and r.brand_name.upper() not in master_brands
    ]
    unseen_records = unseen_candidates[:unseen_size]
    return master_records, unseen_records


def write_records_jsonl(records: list[MasterDeviceRecord], path: Path) -> None:
    """Write Pydantic records deterministically as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json() for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_records_jsonl(path: Path) -> list[MasterDeviceRecord]:
    """Load MasterDeviceRecord items from JSONL."""
    records: list[MasterDeviceRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(MasterDeviceRecord.model_validate(json.loads(stripped)))
    return records


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    master_records, unseen_records = fetch_openfda_catalog()
    write_records_jsonl(master_records, DEFAULT_MASTER_PATH)
    write_records_jsonl(unseen_records, DEFAULT_UNSEEN_PATH)
    LOGGER.info(
        "Saved %d master records to %s and %d unseen records to %s",
        len(master_records),
        DEFAULT_MASTER_PATH,
        len(unseen_records),
        DEFAULT_UNSEEN_PATH,
    )


if __name__ == "__main__":
    main()
