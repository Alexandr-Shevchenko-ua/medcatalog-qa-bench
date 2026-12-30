"""Provider-agnostic LLM adjudication router, prompt builder, and cost estimation."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import ValidationError

from medcatalog_qa.core.contracts import (
    BlockingCandidate,
    ConflictFinding,
    ConflictType,
    IncomingHospitalItem,
    LLMAdjudicationOutput,
    ProviderCallResult,
)

# Reference pricing in USD per 1M tokens: (input_usd_per_1m, output_usd_per_1m).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    # Anthropic
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-opus-4-1": (15.00, 75.00),
    # Google Gemini
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    # Local / deterministic baselines
    "rules+duckdb+rapidfuzz": (0.0, 0.0),
    "local": (0.0, 0.0),
}

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def estimate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call from token counts and MODEL_PRICING_PER_1M."""
    if input_tokens <= 0 and output_tokens <= 0:
        return 0.0

    normalized = model_id.strip().lower()
    if "/" in normalized:
        normalized = normalized.split("/", 1)[1]

    pricing = MODEL_PRICING_PER_1M.get(normalized)
    if pricing is None:
        # Match dated snapshots or variants such as gpt-4o-mini-2024-07-18.
        best_match = ""
        for known_id, rates in MODEL_PRICING_PER_1M.items():
            if normalized.startswith(known_id) and len(known_id) > len(best_match):
                best_match = known_id
                pricing = rates

    if pricing is None:
        return 0.0

    in_rate, out_rate = pricing
    cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
    return round(cost, 8)


@runtime_checkable
class AdjudicationProvider(Protocol):
    """Unified interface for deterministic and LLM catalog QA adjudication providers."""

    def adjudicate(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        rule_findings: list[ConflictFinding],
        available_specialties: list[str],
    ) -> ProviderCallResult: ...


def build_adjudication_prompt(
    incoming: IncomingHospitalItem,
    candidates: list[BlockingCandidate],
    rule_findings: list[ConflictFinding],
    available_specialties: list[str],
) -> tuple[str, str]:
    """Build (system_prompt, user_payload_json) enforcing strict LLMAdjudicationOutput JSON."""
    conflict_values = [ct.value for ct in ConflictType]
    system_prompt = (
        "You are a clinical medical device catalog QA adjudicator.\n"
        "Analyze the incoming hospital catalog row, blocking master candidates, "
        "deterministic rule findings, and allowed medical specialties.\n\n"
        "Output ONLY a single valid JSON object matching this exact schema "
        "(no markdown, no commentary):\n"
        "{\n"
        '  "matched_master_id": string | null,\n'
        '  "predicted_specialty": string,\n'
        '  "conflicts": string[],\n'
        '  "confidence": number,\n'
        '  "rationale": string\n'
        "}\n\n"
        "Rules:\n"
        "1. Set matched_master_id to the exact master_id of the matching candidate, "
        "or null if the item is an out-of-catalog / net-new device (do NOT force a match "
        "when manufacturer, brand, and catalog number clearly indicate a different device).\n"
        "2. Select predicted_specialty from available_specialties when applicable "
        "(or empty string if unknown).\n"
        f"3. conflicts must only contain values from: {conflict_values}. Carefully compare "
        "BOTH structured fields AND narrative text in incoming_item.raw_description against "
        "the matched candidate's FDA clinical attributes (is_labeled_as_nrl, "
        "is_labeled_as_no_nrl, is_single_use, is_rx, is_otc, device_count_in_base_package, "
        "medical_specialty):\n"
        "   - latex_nrl_contradiction: narrative/flag implies natural rubber latex when "
        "candidate has is_labeled_as_no_nrl=true (or latex-free when is_labeled_as_nrl=true).\n"
        "   - single_use_contradiction: narrative/flag implies reusable/autoclavable/multi-use "
        "when candidate has is_single_use=true (or single-use/disposable "
        "when is_single_use=false).\n"
        "   - uom_packaging_mismatch: narrative/pack-size (e.g. box/carton/pack of N units, "
        "multiple pieces per pack, or single loose unit / qty one unpacked from a multipack) "
        "disagrees with candidate's device_count_in_base_package when stated_unit_of_measure "
        "is EA, empty, or pack count conflicts.\n"
        "   - rx_otc_contradiction: Rx vs OTC status contradicts candidate.\n"
        "   - classification_mismatch: incoming stated_medical_specialty disagrees with "
        "candidate's medical_specialty.\n"
        "4. confidence must be a calibrated float in [0.0, 1.0].\n"
        "5. rationale must be concise (<= 600 characters)."
    )

    payload = {
        "incoming_item": incoming.model_dump(mode="json"),
        "candidates": [c.model_dump(mode="json") for c in candidates],
        "rule_findings": [f.model_dump(mode="json") for f in rule_findings],
        "available_specialties": available_specialties,
    }
    user_payload = json.dumps(payload, ensure_ascii=False, indent=2)
    return system_prompt, user_payload


def parse_adjudication_json(raw_text: str) -> LLMAdjudicationOutput:
    """Extract JSON from raw or markdown-fenced model output and validate LLMAdjudicationOutput."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty model response; expected JSON object.")

    candidates_to_try: list[str] = [text]
    for match in _FENCED_JSON_RE.finditer(text):
        inner = match.group(1).strip()
        if inner:
            candidates_to_try.append(inner)

    decoder = json.JSONDecoder()
    last_error: Exception | None = None

    for candidate in candidates_to_try:
        try:
            obj = json.loads(candidate)
            return LLMAdjudicationOutput.model_validate(obj)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc

        # Scan for balanced JSON objects embedded in surrounding prose.
        idx = 0
        while idx < len(candidate):
            brace_pos = candidate.find("{", idx)
            if brace_pos == -1:
                break
            try:
                obj, _ = decoder.raw_decode(candidate, brace_pos)
                if isinstance(obj, dict):
                    return LLMAdjudicationOutput.model_validate(obj)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
            idx = brace_pos + 1

    raise ValueError(f"Failed to parse valid LLMAdjudicationOutput JSON: {last_error}")


def _make_retry_message(raw_text: str, error: Exception) -> str:
    return (
        "Your previous response could not be parsed as valid LLMAdjudicationOutput JSON.\n"
        f"Error: {error}\n"
        f"Previous output snippet: {raw_text[:300]}\n"
        "Return ONLY a single valid JSON object matching the required schema."
    )


class DeterministicBaselineProvider:
    """Zero-cost deterministic baseline provider driven by blocking scores and rule findings."""

    def __init__(
        self,
        *,
        provider_name: str = "deterministic",
        model_id: str = "rules+duckdb+rapidfuzz",
        min_match_score: float = 0.70,
    ) -> None:
        self.provider_name = provider_name
        self.model_id = model_id
        self.min_match_score = min_match_score

    def adjudicate(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        rule_findings: list[ConflictFinding],
        available_specialties: list[str],
    ) -> ProviderCallResult:
        start = time.perf_counter()
        top = candidates[0] if candidates else None
        conflicts: list[ConflictType] = list(
            dict.fromkeys(finding.conflict_type for finding in rule_findings)
        )

        if top is not None and (top.catalog_exact or top.lexical_score >= self.min_match_score):
            matched_id: str | None = top.master_id
            specialty = top.medical_specialty or incoming.stated_medical_specialty
            if specialty and available_specialties and specialty not in available_specialties:
                lowered = {s.lower(): s for s in available_specialties}
                specialty = lowered.get(specialty.lower(), specialty)
            raw_conf = max(top.lexical_score, 0.94) if top.catalog_exact else top.lexical_score
            rationale = (
                f"Deterministic match to {top.master_id} "
                f"(lexical={top.lexical_score:.3f}, catalog_exact={top.catalog_exact}, "
                f"rule_conflicts={len(conflicts)})."
            )
        else:
            matched_id = None
            specialty = incoming.stated_medical_specialty
            top_score = top.lexical_score if top is not None else 0.0
            raw_conf = max(0.35, min(0.85, 1.0 - top_score))
            rationale = (
                f"No deterministic match above threshold {self.min_match_score:.2f} "
                f"(best_lexical={top_score:.3f}, rule_conflicts={len(conflicts)})."
            )

        parsed = LLMAdjudicationOutput(
            matched_master_id=matched_id,
            predicted_specialty=specialty,
            conflicts=conflicts,
            confidence=round(max(0.0, min(1.0, raw_conf)), 6),
            rationale=rationale[:600],
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderCallResult(
            provider_name=self.provider_name,
            model_id=self.model_id,
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            parse_failed=False,
            parse_error=None,
            latency_ms=round(latency_ms, 4),
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
        )


class OpenAICompatProvider:
    """OpenAI-compatible Chat Completions provider (OpenAI, OpenRouter, Ollama, vLLM)."""

    def __init__(
        self,
        model_id: str = "gpt-4.1-mini",
        *,
        base_url: str = "https://api.openai.com/v1",
        provider_name: str = "openai",
        api_key: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.provider_name = provider_name
        self._explicit_api_key = api_key
        self.api_key_env = api_key_env
        self.timeout = timeout
        self._client = client

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        if self.api_key_env:
            key = os.getenv(self.api_key_env, "")
            if not key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
                raise RuntimeError(
                    f"Environment variable {self.api_key_env} is required for {self.provider_name}."
                )
            return key
        return ""

    def _post_chat(
        self,
        client: httpx.Client,
        messages: list[dict[str, str]],
        headers: dict[str, str],
    ) -> tuple[str, int, int]:
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        return str(content or ""), in_tok, out_tok

    def adjudicate(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        rule_findings: list[ConflictFinding],
        available_specialties: list[str],
    ) -> ProviderCallResult:
        api_key = self._resolve_api_key()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        system_prompt, user_payload = build_adjudication_prompt(
            incoming, candidates, rule_findings, available_specialties
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ]

        start = time.perf_counter()
        total_in = 0
        total_out = 0
        raw_text = ""
        parsed: LLMAdjudicationOutput | None = None
        parse_error: str | None = None

        own_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            for attempt in range(2):
                raw_text, in_tok, out_tok = self._post_chat(client, messages, headers)
                total_in += in_tok
                total_out += out_tok
                try:
                    parsed = parse_adjudication_json(raw_text)
                    parse_error = None
                    break
                except ValueError as exc:
                    parse_error = str(exc)
                    if attempt == 0:
                        messages.append({"role": "assistant", "content": raw_text})
                        messages.append(
                            {"role": "user", "content": _make_retry_message(raw_text, exc)}
                        )
        finally:
            if own_client:
                client.close()

        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderCallResult(
            provider_name=self.provider_name,
            model_id=self.model_id,
            parsed=parsed,
            raw_text=raw_text,
            parse_failed=parsed is None,
            parse_error=parse_error,
            latency_ms=round(latency_ms, 4),
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=estimate_cost_usd(self.model_id, total_in, total_out),
        )


class AnthropicProvider:
    """Anthropic Messages API provider with 1 JSON parse retry."""

    def __init__(
        self,
        model_id: str = "claude-haiku-4-5-20251001",
        *,
        base_url: str = "https://api.anthropic.com",
        api_key: str | None = None,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.provider_name = "anthropic"
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self._explicit_api_key = api_key
        self.timeout = timeout
        self._client = client

    def _resolve_api_key(self) -> str:
        key = (
            self._explicit_api_key
            if self._explicit_api_key is not None
            else os.getenv("ANTHROPIC_API_KEY", "")
        )
        if not key:
            raise RuntimeError("Environment variable ANTHROPIC_API_KEY is required for anthropic.")
        return key

    def _post_messages(
        self,
        client: httpx.Client,
        system_prompt: str,
        messages: list[dict[str, str]],
        headers: dict[str, str],
    ) -> tuple[str, int, int]:
        body = {
            "model": self.model_id,
            "max_tokens": 1024,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": messages,
        }
        resp = client.post(f"{self.base_url}/v1/messages", headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content") or []
        text = "".join(
            b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        )
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        return text, in_tok, out_tok

    def adjudicate(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        rule_findings: list[ConflictFinding],
        available_specialties: list[str],
    ) -> ProviderCallResult:
        api_key = self._resolve_api_key()
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        system_prompt, user_payload = build_adjudication_prompt(
            incoming, candidates, rule_findings, available_specialties
        )
        messages: list[dict[str, str]] = [{"role": "user", "content": user_payload}]

        start = time.perf_counter()
        total_in = 0
        total_out = 0
        raw_text = ""
        parsed: LLMAdjudicationOutput | None = None
        parse_error: str | None = None

        own_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            for attempt in range(2):
                raw_text, in_tok, out_tok = self._post_messages(
                    client, system_prompt, messages, headers
                )
                total_in += in_tok
                total_out += out_tok
                try:
                    parsed = parse_adjudication_json(raw_text)
                    parse_error = None
                    break
                except ValueError as exc:
                    parse_error = str(exc)
                    if attempt == 0:
                        messages.append({"role": "assistant", "content": raw_text})
                        messages.append(
                            {"role": "user", "content": _make_retry_message(raw_text, exc)}
                        )
        finally:
            if own_client:
                client.close()

        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderCallResult(
            provider_name=self.provider_name,
            model_id=self.model_id,
            parsed=parsed,
            raw_text=raw_text,
            parse_failed=parsed is None,
            parse_error=parse_error,
            latency_ms=round(latency_ms, 4),
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=estimate_cost_usd(self.model_id, total_in, total_out),
        )


class GeminiProvider:
    """Google Gemini generateContent REST API provider with JSON mode and 1 parse retry."""

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key: str | None = None,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.provider_name = "gemini"
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self._explicit_api_key = api_key
        self.timeout = timeout
        self._client = client

    def _resolve_api_key(self) -> str:
        key = (
            self._explicit_api_key
            if self._explicit_api_key is not None
            else os.getenv("GEMINI_API_KEY", "")
        )
        if not key:
            raise RuntimeError("Environment variable GEMINI_API_KEY is required for gemini.")
        return key

    def _post_generate(
        self,
        client: httpx.Client,
        system_prompt: str,
        contents: list[dict[str, Any]],
        headers: dict[str, str],
    ) -> tuple[str, int, int]:
        url = f"{self.base_url}/models/{self.model_id}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        resp = client.post(url, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        cands = data.get("candidates") or []
        text = ""
        if cands:
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or 0)
        out_tok = int(usage.get("candidatesTokenCount") or 0)
        return text, in_tok, out_tok

    def adjudicate(
        self,
        incoming: IncomingHospitalItem,
        candidates: list[BlockingCandidate],
        rule_findings: list[ConflictFinding],
        available_specialties: list[str],
    ) -> ProviderCallResult:
        api_key = self._resolve_api_key()
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        system_prompt, user_payload = build_adjudication_prompt(
            incoming, candidates, rule_findings, available_specialties
        )
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": user_payload}]}]

        start = time.perf_counter()
        total_in = 0
        total_out = 0
        raw_text = ""
        parsed: LLMAdjudicationOutput | None = None
        parse_error: str | None = None

        own_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            for attempt in range(2):
                raw_text, in_tok, out_tok = self._post_generate(
                    client, system_prompt, contents, headers
                )
                total_in += in_tok
                total_out += out_tok
                try:
                    parsed = parse_adjudication_json(raw_text)
                    parse_error = None
                    break
                except ValueError as exc:
                    parse_error = str(exc)
                    if attempt == 0:
                        contents.append({"role": "model", "parts": [{"text": raw_text}]})
                        contents.append(
                            {
                                "role": "user",
                                "parts": [{"text": _make_retry_message(raw_text, exc)}],
                            }
                        )
        finally:
            if own_client:
                client.close()

        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderCallResult(
            provider_name=self.provider_name,
            model_id=self.model_id,
            parsed=parsed,
            raw_text=raw_text,
            parse_failed=parsed is None,
            parse_error=parse_error,
            latency_ms=round(latency_ms, 4),
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=estimate_cost_usd(self.model_id, total_in, total_out),
        )


def create_provider(
    provider_name: str,
    model_id: str | None = None,
    base_url: str | None = None,
) -> AdjudicationProvider:
    """Instantiate an AdjudicationProvider by name with env-var profile defaults."""
    name = provider_name.strip().lower()

    if name in ("deterministic", "baseline"):
        return DeterministicBaselineProvider(model_id=model_id or "rules+duckdb+rapidfuzz")
    if name == "openai":
        return OpenAICompatProvider(
            model_id=model_id or os.getenv("OPENAI_MODEL") or "gpt-4.1-mini",
            base_url=base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
            provider_name="openai",
            api_key_env="OPENAI_API_KEY",
        )
    if name == "openrouter":
        return OpenAICompatProvider(
            model_id=model_id or os.getenv("OPENROUTER_MODEL") or "openai/gpt-4.1-mini",
            base_url=(
                base_url or os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"
            ),
            provider_name="openrouter",
            api_key_env="OPENROUTER_API_KEY",
        )
    if name == "ollama":
        return OpenAICompatProvider(
            model_id=model_id or os.getenv("OLLAMA_MODEL") or "llama3.1:8b",
            base_url=base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434/v1",
            provider_name="ollama",
            api_key_env=None,
        )
    if name in ("vllm", "openai_compat", "openai-compat"):
        return OpenAICompatProvider(
            model_id=model_id or os.getenv("VLLM_MODEL") or "local-model",
            base_url=base_url or os.getenv("VLLM_BASE_URL") or "http://localhost:8000/v1",
            provider_name=name,
            api_key_env="OPENAI_API_KEY",
        )
    if name == "anthropic":
        return AnthropicProvider(
            model_id=model_id or os.getenv("ANTHROPIC_MODEL") or "claude-haiku-4-5-20251001",
            base_url=base_url or os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com",
        )
    if name == "gemini":
        return GeminiProvider(
            model_id=model_id or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash",
            base_url=(
                base_url
                or os.getenv("GEMINI_BASE_URL")
                or "https://generativelanguage.googleapis.com/v1beta"
            ),
        )

    raise ValueError(f"Unsupported adjudication provider: {provider_name!r}")
