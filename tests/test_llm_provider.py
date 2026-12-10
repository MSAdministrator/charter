"""Tests for charter.llm -- LLMProvider protocol and invoke_validated."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, Field

from charter.errors import LLMError, LLMParseError, LLMValidationError
from charter.llm.provider import LLMResponse, invoke_validated


class VerdictOutput(BaseModel):
    verdict: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class MockLLMProvider:
    """Controllable mock that returns canned responses."""

    def __init__(self, responses: list[tuple[dict[str, Any], LLMResponse]]) -> None:
        self._responses = list(responses)
        self._call_count = 0

    async def invoke(self, system_prompt, user_message, **kwargs) -> LLMResponse:
        raise NotImplementedError

    async def invoke_json(self, system_prompt, user_message, **kwargs) -> tuple[dict[str, Any], LLMResponse]:
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return self._responses[idx]


@pytest.mark.asyncio
async def test_invoke_validated_success():
    resp = LLMResponse(text='{"verdict":"malicious","confidence":0.9,"rationale":"bad"}')
    mock = MockLLMProvider([({"verdict": "malicious", "confidence": 0.9, "rationale": "bad"}, resp)])

    result, _llm_resp = await invoke_validated(mock, "sys", "user", VerdictOutput)
    assert isinstance(result, VerdictOutput)
    assert result.verdict == "malicious"
    assert result.confidence == 0.9


@pytest.mark.asyncio
async def test_invoke_validated_retries_on_validation_error():
    bad_resp = LLMResponse(text="bad")
    good_resp = LLMResponse(text='{"verdict":"ok","confidence":0.8}')

    mock = MockLLMProvider(
        [
            ({"verdict": "ok", "confidence": 2.0}, bad_resp),
            ({"verdict": "ok", "confidence": 0.8}, good_resp),
        ]
    )

    result, _ = await invoke_validated(mock, "sys", "user", VerdictOutput, retries=2)
    assert result.confidence == 0.8
    assert mock._call_count == 2


@pytest.mark.asyncio
async def test_invoke_validated_exhausts_retries():
    bad_resp = LLMResponse(text="bad")

    mock = MockLLMProvider(
        [
            ({"verdict": "ok", "confidence": 2.0}, bad_resp),
            ({"verdict": "ok", "confidence": 3.0}, bad_resp),
            ({"verdict": "ok", "confidence": 4.0}, bad_resp),
        ]
    )

    with pytest.raises(LLMValidationError) as exc_info:
        await invoke_validated(mock, "sys", "user", VerdictOutput, retries=2)
    assert exc_info.value.validation_errors


@pytest.mark.asyncio
async def test_invoke_validated_json_parse_error():
    class BadJsonLLM:
        async def invoke_json(self, *args, **kwargs):
            raise ValueError("Not JSON")

    with pytest.raises(LLMError, match="Failed to get valid JSON"):
        await invoke_validated(BadJsonLLM(), "sys", "user", VerdictOutput, retries=1)


def test_llm_response_json_property():
    resp = LLMResponse(text='{"key": "value"}')
    assert resp.json == {"key": "value"}

    resp2 = LLMResponse(text="not json")
    assert resp2.json is None


def test_llm_response_trace_id():
    resp = LLMResponse(text="hello", trace_id="abc123")
    assert resp.trace_id == "abc123"


async def test_invoke_validated_accumulates_retry_telemetry() -> None:
    """Retry spend must be reported, not just the successful attempt's.

    ``invoke_validated`` retries on validation failure, and each retry is a real
    billed call.  Returning only the last response would hide that spend from
    ``PhaseResult.record_llm_response`` and therefore from ``max_cost`` -- the
    silent-overspend failure mode the budget exists to prevent.
    """

    class Retrying:
        """Fails validation once, then succeeds. Each call costs the same."""

        def __init__(self) -> None:
            self.calls = 0

        async def invoke(self, system_prompt: str, user_message: str, **kwargs: Any) -> LLMResponse:
            raise NotImplementedError

        async def invoke_json(
            self, system_prompt: str, user_message: str, **kwargs: Any
        ) -> tuple[dict[str, Any], LLMResponse]:
            self.calls += 1
            body = {"wrong": "shape"} if self.calls == 1 else {"verdict": "benign"}
            return body, LLMResponse(text="", tokens_in=100, tokens_out=50, cost=0.001)

    class Verdict(BaseModel):
        verdict: str

    provider = Retrying()
    _validated, response = await invoke_validated(provider, "sys", "user", Verdict)

    assert provider.calls == 2, "expected one failed attempt then a retry"
    assert response.cost == pytest.approx(0.002), "both attempts must be billed"
    assert response.tokens_in == 200
    assert response.tokens_out == 100


# ---------------------------------------------------------------------------
# Parse failures are retried and their spend is kept
# ---------------------------------------------------------------------------


class _Answer(BaseModel):
    value: int


class _FlakyJSON:
    """Fails to parse ``failures`` times, then answers. Each call costs 1.0."""

    def __init__(self, failures: int) -> None:
        self.calls = 0
        self._failures = failures

    async def invoke_json(self, system_prompt: str, user_message: str, **kwargs: Any) -> Any:
        self.calls += 1
        resp = LLMResponse(text="", tokens_in=10, tokens_out=5, cost=1.0)
        if self.calls <= self._failures:
            raise LLMParseError("not JSON", response=resp)
        return {"value": 7}, resp


async def test_parse_failures_are_retried_and_counted() -> None:
    provider = _FlakyJSON(failures=2)

    answer, resp = await invoke_validated(provider, "s", "u", _Answer, retries=2)  # type: ignore[arg-type]

    assert answer.value == 7
    assert provider.calls == 3
    assert resp.cost == pytest.approx(3.0)
    assert resp.tokens_in == 30


async def test_exhausted_parse_retries_report_their_spend() -> None:
    provider = _FlakyJSON(failures=5)

    with pytest.raises(LLMParseError) as caught:
        await invoke_validated(provider, "s", "u", _Answer, retries=2)  # type: ignore[arg-type]

    assert provider.calls == 3
    assert caught.value.response is not None
    assert caught.value.response.cost == pytest.approx(3.0)
