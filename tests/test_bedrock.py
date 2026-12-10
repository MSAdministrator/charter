"""Tests for charter.llm.bedrock -- BedrockLLM with mocked boto3."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from charter.errors import LLMError
from charter.llm.bedrock import FALLBACK_PRICE, MODEL_PRICES, BedrockLLM, ModelPrice, estimate_cost, price_for
from charter.llm.provider import spend_sink
from charter.models import PhaseResult


def _mock_converse_response(text: str = "Hello", tokens_in: int = 10, tokens_out: int = 5) -> dict[str, Any]:
    return {
        "output": {"message": {"content": [{"text": text}]}},
        "usage": {"inputTokens": tokens_in, "outputTokens": tokens_out},
        "stopReason": "end_turn",
    }


@pytest.fixture
def mock_boto3():
    with patch(
        "charter.llm.bedrock.BedrockLLM._client", new_callable=lambda: property(lambda self: MagicMock())
    ) as mock_prop:
        yield mock_prop


@pytest.mark.asyncio
async def test_invoke_returns_response():
    llm = BedrockLLM()
    llm.model_id = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    llm.max_tokens = 4096
    llm.temperature = 0.0

    mock_client = MagicMock()
    mock_client.converse.return_value = _mock_converse_response("Test response", 15, 8)

    with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: mock_client)):
        resp = await llm.invoke("system", "user", trace_id="trace-1")

    assert resp.text == "Test response"
    assert resp.tokens_in == 15
    assert resp.tokens_out == 8
    assert resp.trace_id == "trace-1"
    assert resp.cost > 0


@pytest.mark.asyncio
async def test_invoke_json_parses_response():
    llm = BedrockLLM()
    llm.model_id = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    llm.max_tokens = 4096
    llm.temperature = 0.0

    mock_client = MagicMock()
    mock_client.converse.return_value = _mock_converse_response('{"verdict": "safe"}', 20, 10)

    with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: mock_client)):
        parsed, resp = await llm.invoke_json("system", "user")

    assert parsed == {"verdict": "safe"}
    assert resp.tokens_in == 20


@pytest.mark.asyncio
async def test_invoke_json_strips_code_fences():
    llm = BedrockLLM()
    llm.model_id = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    llm.max_tokens = 4096
    llm.temperature = 0.0

    mock_client = MagicMock()
    mock_client.converse.return_value = _mock_converse_response('```json\n{"key": "val"}\n```', 10, 5)

    with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: mock_client)):
        parsed, _ = await llm.invoke_json("sys", "usr")

    assert parsed == {"key": "val"}


@pytest.mark.asyncio
async def test_invoke_raises_llm_error_on_boto_exception():
    llm = BedrockLLM()
    llm.model_id = "test-model"
    llm.max_tokens = 100
    llm.temperature = 0.0

    mock_client = MagicMock()
    mock_client.converse.side_effect = RuntimeError("Throttling exceeded")

    with (
        patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: mock_client)),
        pytest.raises(LLMError, match="Bedrock invocation failed"),
    ):
        await llm.invoke("sys", "usr")


@pytest.mark.asyncio
async def test_invoke_json_raises_on_invalid_json():
    llm = BedrockLLM()
    llm.model_id = "test-model"
    llm.max_tokens = 100
    llm.temperature = 0.0

    mock_client = MagicMock()
    mock_client.converse.return_value = _mock_converse_response("not json at all", 10, 5)

    with (
        patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: mock_client)),
        pytest.raises(LLMError, match="not valid JSON"),
    ):
        await llm.invoke_json("sys", "usr")


def test_cost_uses_the_documented_rate() -> None:
    cost = estimate_cost("us.anthropic.claude-haiku-4-5-20251001-v1:0", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == pytest.approx(1.0 + 5.0)


def test_cache_tokens_have_their_own_rates() -> None:
    """Cache reads cost about 0.1x input; they used to be billed at the full rate."""
    reads = estimate_cost("claude-sonnet-4-6", input_tokens=0, output_tokens=0, cache_read_tokens=100_000)
    writes = estimate_cost("claude-sonnet-4-6", input_tokens=0, output_tokens=0, cache_write_tokens=100_000)

    assert reads == pytest.approx(0.03)
    assert writes == pytest.approx(0.375)


def test_longest_key_wins() -> None:
    """``opus-5`` must not capture ``opus-5-5``, which is priced differently."""
    assert price_for("us.anthropic.claude-opus-5-5-v1:0") == MODEL_PRICES["opus-5-5"]
    assert price_for("us.anthropic.claude-opus-5-v1:0") == MODEL_PRICES["opus-5"]


def test_long_prompt_tier_applies_above_its_threshold() -> None:
    short = estimate_cost("claude-haiku-5-5", input_tokens=100_000, output_tokens=0)
    long = estimate_cost("claude-haiku-5-5", input_tokens=100_001, output_tokens=0)

    assert short == pytest.approx(0.01)
    assert long == pytest.approx(100_001 * 0.50 / 1_000_000)


def test_unknown_model_falls_back_and_warns(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    from charter.llm import bedrock

    # The warning fires once per process; start from a clean slate so the test
    # does not depend on which tests ran before it in this worker.
    monkeypatch.setattr(bedrock, "_warned_unpriced", set())
    with caplog.at_level("WARNING"):
        cost = estimate_cost("unknown-model-v9", input_tokens=1_000_000, output_tokens=0)

    assert cost == pytest.approx(FALLBACK_PRICE.input)
    assert any(r.message == "bedrock_model_unpriced" for r in caplog.records)


def test_deployment_prices_override_the_defaults() -> None:
    llm = BedrockLLM(prices={"haiku-4-5": ModelPrice(2.0, 10.0)})
    raw = {"usage": {"inputTokens": 1_000_000, "outputTokens": 0}}

    _tokens_in, _tokens_out, cost = llm._usage(raw, "us.anthropic.claude-haiku-4-5-20251001-v1:0")

    assert cost == pytest.approx(2.0)


async def test_invoke_reads_text_after_a_non_text_first_block() -> None:
    llm, client = BedrockLLM(), MagicMock()
    client.converse.return_value = {
        "output": {"message": {"content": [{"reasoningContent": {}}, {"text": "answer"}]}},
        "usage": {"inputTokens": 1, "outputTokens": 1},
    }
    with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: client)):
        resp = await llm.invoke("sys", "usr")

    assert resp.text == "answer"


async def test_invoke_without_text_raises_llm_error() -> None:
    llm, client = BedrockLLM(), MagicMock()
    client.converse.return_value = {"output": {"message": {"content": []}}, "stopReason": "max_tokens"}
    with (
        patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: client)),
        pytest.raises(LLMError, match="no text content"),
    ):
        await llm.invoke("sys", "usr")


def test_no_mutable_state_on_instance():
    llm = BedrockLLM()
    assert not hasattr(llm, "total_tokens_in")
    assert not hasattr(llm, "total_tokens_out")
    assert not hasattr(llm, "total_cost")
    assert not hasattr(llm, "call_count")


# ---------------------------------------------------------------------------
# A cancelled call is still billed, so its spend must still be recorded
# ---------------------------------------------------------------------------


def _blocking_client(release: threading.Event, response: dict[str, Any]) -> MagicMock:
    """A client whose ``converse`` returns only once ``release`` is set."""

    def converse(**params: Any) -> dict[str, Any]:
        release.wait(5)
        return response

    client = MagicMock()
    client.converse.side_effect = converse
    return client


async def _wait_for_charge(sink: PhaseResult) -> None:
    for _ in range(200):
        if sink.cost > 0:
            return
        await asyncio.sleep(0.01)


async def test_a_cancelled_call_is_charged_to_the_spend_sink_when_it_completes():
    """A phase timeout cancels the awaiting coroutine, not the boto3 thread.

    The request completes and is billed; before this fix the response was
    discarded and ``max_cost`` never saw the spend.
    """
    llm = BedrockLLM()
    release = threading.Event()
    client = _blocking_client(release, _mock_converse_response("late", 100, 50))
    sink = PhaseResult(phase_name="timed-out")
    token = spend_sink.set(sink)
    try:
        with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: client)):
            task = asyncio.create_task(llm.invoke("system", "user", trace_id="t-1"))
            await asyncio.sleep(0.05)  # let the call enter the worker thread
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert sink.cost == 0.0, "nothing is charged until the vendor actually answers"
            release.set()
            await _wait_for_charge(sink)
    finally:
        spend_sink.reset(token)

    assert sink.tokens_in == 100
    assert sink.tokens_out == 50
    assert sink.cost > 0


async def test_a_cancelled_call_with_no_sink_is_logged_not_raised(caplog):
    llm = BedrockLLM()
    release = threading.Event()
    client = _blocking_client(release, _mock_converse_response("late", 10, 5))
    assert spend_sink.get() is None

    with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: client)):
        task = asyncio.create_task(llm.invoke_with_tools("system", "user", tools=[]))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        with caplog.at_level(logging.WARNING, logger="charter.llm.bedrock"):
            for _ in range(200):
                if any(r.msg == "llm_call_completed_after_cancel" for r in caplog.records):
                    break
                await asyncio.sleep(0.01)

    [record] = [r for r in caplog.records if r.msg == "llm_call_completed_after_cancel"]
    assert record.charged is False


async def test_a_cancelled_call_that_then_fails_charges_nothing():
    llm = BedrockLLM()
    release = threading.Event()

    def converse(**params: Any) -> dict[str, Any]:
        release.wait(5)
        raise RuntimeError("ThrottlingException")

    client = MagicMock()
    client.converse.side_effect = converse
    sink = PhaseResult(phase_name="p")
    token = spend_sink.set(sink)
    try:
        with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: client)):
            task = asyncio.create_task(llm.invoke("system", "user"))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            await asyncio.sleep(0.1)
    finally:
        spend_sink.reset(token)

    assert sink.cost == 0.0 and sink.tokens_in == 0


@pytest.mark.parametrize(
    ("message", "retryable"),
    [
        ("An error occurred (ThrottlingException) when calling Converse", True),
        ("ServiceUnavailableException: try later", True),
        ("An error occurred (ValidationException): bad request", False),
        ("connection reset", False),
    ],
)
async def test_bedrock_failures_are_classified_as_retryable_or_not(message, retryable):
    llm = BedrockLLM()
    client = MagicMock()
    client.converse.side_effect = RuntimeError(message)

    with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: client)):
        with pytest.raises(LLMError) as exc:
            await llm.invoke("system", "user")
        with pytest.raises(LLMError) as exc_tools:
            await llm.invoke_with_tools("system", "user", tools=[])

    for err in (exc.value, exc_tools.value):
        assert err.retryable is retryable
        assert message in str(err)
        assert isinstance(err.raw, RuntimeError)


async def test_orphaned_spend_carries_the_model_and_trace_id():
    class Ledger:
        def __init__(self) -> None:
            self.responses: list[Any] = []

        def record_llm_response(self, response: Any) -> None:
            self.responses.append(response)

    llm = BedrockLLM()
    llm.model_id = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    release = threading.Event()
    client = _blocking_client(release, _mock_converse_response("late", 7, 3))
    ledger = Ledger()
    token = spend_sink.set(ledger)
    try:
        with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: client)):
            task = asyncio.create_task(llm.invoke("system", "user", trace_id="trace-9"))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            for _ in range(200):
                if ledger.responses:
                    break
                await asyncio.sleep(0.01)
    finally:
        spend_sink.reset(token)

    [response] = ledger.responses
    assert response.model == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert response.trace_id == "trace-9"
    assert response.text == ""
    assert (response.tokens_in, response.tokens_out) == (7, 3)
