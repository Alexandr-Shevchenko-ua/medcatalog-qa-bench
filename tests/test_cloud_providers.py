"""Mocked HTTP transport tests for OpenAI-compatible, Anthropic, and Gemini providers."""

from __future__ import annotations

import json

import httpx
import pytest

from medcatalog_qa.core.contracts import (
    BlockingCandidate,
    ConflictType,
    IncomingHospitalItem,
)
from medcatalog_qa.core.router import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatProvider,
    create_provider,
    estimate_cost_usd,
)


def _sample_inputs() -> tuple[IncomingHospitalItem, list[BlockingCandidate], list[str]]:
    incoming = IncomingHospitalItem(
        item_id="item_100",
        raw_brand_name="AlphaStent Pro",
        raw_catalog_number="AS-100",
        raw_manufacturer="AlphaMed",
        raw_description="Single-use non-latex coronary stent, 1 unit.",
        stated_medical_specialty="Cardiovascular",
    )
    candidates = [
        BlockingCandidate(
            master_id="M_100",
            brand_name="AlphaStent Pro",
            catalog_number="AS-100",
            company_name="AlphaMed Inc.",
            medical_specialty="Cardiovascular",
            device_description="Coronary stent, single use, latex free.",
            is_single_use=True,
            is_labeled_as_no_nrl=True,
            device_count_in_base_package=1,
            lexical_score=0.94,
            catalog_exact=True,
            blocking_reason="catalog_exact",
        )
    ]
    return incoming, candidates, ["Cardiovascular", "Orthopedic"]


def test_openai_compat_provider_success_and_cost() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        payload = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "matched_master_id": "M_100",
                                "predicted_specialty": "Cardiovascular",
                                "conflicts": [],
                                "confidence": 0.96,
                                "rationale": "Exact catalog match.",
                            }
                        ),
                    }
                }
            ],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 80},
        }
        return httpx.Response(200, json=payload)

    incoming, candidates, specialties = _sample_inputs()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatProvider(
            model_id="gpt-4o-mini",
            api_key="test-openai-key",
            client=client,
        )
        res = provider.adjudicate(incoming, candidates, [], specialties)

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == "Bearer test-openai-key"
    assert res.parse_failed is False
    assert res.parsed is not None
    assert res.parsed.matched_master_id == "M_100"
    assert res.input_tokens == 1200
    assert res.output_tokens == 80
    assert res.estimated_cost_usd == pytest.approx(estimate_cost_usd("gpt-4o-mini", 1200, 80))
    assert res.estimated_cost_usd > 0.0


def test_openai_compat_provider_retry_on_malformed_json() -> None:
    attempts = 0
    seen_messages: list[list[dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_messages.append(body["messages"])
        if attempts == 1:
            content = "not valid json {"
            usage = {"prompt_tokens": 500, "completion_tokens": 20}
        else:
            content = json.dumps(
                {
                    "matched_master_id": "M_100",
                    "predicted_specialty": "Cardiovascular",
                    "conflicts": ["latex_nrl_contradiction"],
                    "confidence": 0.91,
                    "rationale": "Recovered on retry.",
                }
            )
            usage = {"prompt_tokens": 600, "completion_tokens": 45}
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}], "usage": usage},
        )

    incoming, candidates, specialties = _sample_inputs()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatProvider(
            model_id="gpt-4o-mini",
            api_key="test-openai-key",
            client=client,
        )
        res = provider.adjudicate(incoming, candidates, [], specialties)

    assert attempts == 2
    assert len(seen_messages[1]) == 4
    assert res.parse_failed is False
    assert res.parsed is not None
    assert res.parsed.conflicts == [ConflictType.LATEX_NRL]
    assert res.input_tokens == 1100
    assert res.output_tokens == 65
    assert res.estimated_cost_usd == pytest.approx(estimate_cost_usd("gpt-4o-mini", 1100, 65))


def test_anthropic_provider_headers_payload_and_usage() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["x_api_key"] = request.headers.get("x-api-key")
        captured["anthropic_version"] = request.headers.get("anthropic-version")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "matched_master_id": None,
                                "predicted_specialty": "Cardiovascular",
                                "conflicts": [],
                                "confidence": 0.88,
                                "rationale": "Out of catalog.",
                            }
                        ),
                    }
                ],
                "usage": {"input_tokens": 1000, "output_tokens": 50},
            },
        )

    incoming, candidates, specialties = _sample_inputs()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            model_id="claude-3-5-haiku-latest",
            api_key="test-anthropic-key",
            client=client,
        )
        res = provider.adjudicate(incoming, candidates, [], specialties)

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["x_api_key"] == "test-anthropic-key"
    assert captured["anthropic_version"] == "2023-06-01"
    assert res.parse_failed is False
    assert res.parsed is not None
    assert res.parsed.matched_master_id is None
    assert res.input_tokens == 1000
    assert res.output_tokens == 50
    assert res.estimated_cost_usd == pytest.approx(
        estimate_cost_usd("claude-3-5-haiku-latest", 1000, 50)
    )
    assert res.estimated_cost_usd > 0.0


def test_gemini_provider_payload_usage_and_cost() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["x_goog_api_key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "matched_master_id": "M_100",
                                            "predicted_specialty": "Cardiovascular",
                                            "conflicts": ["single_use_contradiction"],
                                            "confidence": 0.93,
                                            "rationale": "Single-use mismatch.",
                                        }
                                    )
                                }
                            ],
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 60},
            },
        )

    incoming, candidates, specialties = _sample_inputs()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = GeminiProvider(
            model_id="gemini-2.5-flash",
            api_key="test-gemini-key",
            client=client,
        )
        res = provider.adjudicate(incoming, candidates, [], specialties)

    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert captured["x_goog_api_key"] == "test-gemini-key"
    body = captured["body"]
    assert isinstance(body, dict)
    assert "systemInstruction" in body
    assert "contents" in body
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert res.parse_failed is False
    assert res.parsed is not None
    assert res.parsed.conflicts == [ConflictType.SINGLE_USE]
    assert res.input_tokens == 900
    assert res.output_tokens == 60
    assert res.estimated_cost_usd == pytest.approx(
        estimate_cost_usd("gemini-2.5-flash", 900, 60)
    )
    assert res.estimated_cost_usd > 0.0


def test_create_provider_uses_env_profiles_and_rejects_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.openai.invalid/v1")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")

    oa = create_provider("openai")
    assert isinstance(oa, OpenAICompatProvider)
    assert oa.model_id == "gpt-4.1"
    assert oa.base_url == "https://example.openai.invalid/v1"

    ant = create_provider("anthropic")
    assert isinstance(ant, AnthropicProvider)
    assert ant.model_id == "claude-sonnet-4-5"

    gem = create_provider("gemini")
    assert isinstance(gem, GeminiProvider)
    assert gem.model_id == "gemini-2.5-pro"

    with pytest.raises(ValueError, match="Unsupported adjudication provider"):
        create_provider("unsupported-internal-provider")
