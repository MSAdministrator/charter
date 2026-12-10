"""
Live Bedrock integration test -- opt-in, skipped by default.

Everything else in this suite runs offline against fakes.  This file is the one
place that talks to real AWS, because a mock can only prove the framework is
self-consistent; it cannot prove Bedrock accepts what we send.  The tool-use wire
format in ``BedrockLLM`` was derived from the botocore service model, and this
test is what keeps that derivation honest over time.

Run it deliberately::

    CHARTER_LIVE_BEDROCK=1 uv run pytest tests/test_bedrock_live.py -v

Requires an active AWS session with ``bedrock-runtime:Converse`` and access to
``CHARTER_LIVE_MODEL`` (defaults to Haiku).  Credentials are resolved from the
ambient profile by boto3; nothing here reads or records them.  Cost is a few
hundred tokens of Haiku -- fractions of a cent.
"""

from __future__ import annotations

import os

import pytest

from charter.contracts import (
    AgentContract,
    Identity,
    PhaseSpec,
    ProblemFraming,
    ToolSpec,
    WorkflowSpec,
)
from charter.execution import WorkflowExecutor
from charter.llm.bedrock import DEFAULT_MODEL, BedrockLLM
from charter.llm.provider import STOP_REASON_TOOL_USE
from charter.models import AgentTask
from charter.tools import ToolRegistry
from charter.types import PhaseStatus
from tests.test_execution import PassthroughAgent

pytestmark = pytest.mark.skipif(
    os.environ.get("CHARTER_LIVE_BEDROCK") != "1",
    reason="live AWS test; set CHARTER_LIVE_BEDROCK=1 to run",
)

LIVE_MODEL = os.environ.get("CHARTER_LIVE_MODEL", DEFAULT_MODEL)


def _llm() -> BedrockLLM:
    return BedrockLLM(
        profile_name=os.environ.get("CHARTER_LIVE_PROFILE"),
        region=os.environ.get("AWS_REGION", "us-east-1"),
        model_id=LIVE_MODEL,
        max_tokens=256,
    )


WEATHER_TOOL = ToolSpec(
    name="get_weather",
    description="Get the current weather for a city.",
    input_schema={
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name"}},
        "required": ["city"],
    },
)


async def test_live_text_invocation() -> None:
    """The text-only path works against real Bedrock and reports real telemetry."""
    resp = await _llm().invoke("You are terse. Answer with digits only.", "What is 2+2?")

    assert "4" in resp.text
    assert resp.tokens_in > 0 and resp.tokens_out > 0
    assert resp.cost > 0
    assert resp.stop_reason == "end_turn"


async def test_live_model_requests_a_tool() -> None:
    """Bedrock accepts our ``toolConfig`` and returns a parseable ``toolUse``.

    This is the assertion that the offline tests cannot make: that the request
    shape is one AWS actually accepts.
    """
    resp = await _llm().invoke_with_tools(
        "You use tools when they are available.",
        "What is the weather in Seattle? Use the tool.",
        tools=[WEATHER_TOOL],
    )

    assert resp.stop_reason == STOP_REASON_TOOL_USE
    assert resp.wants_tools is True
    assert len(resp.tool_calls) == 1
    call = resp.tool_calls[0]
    assert call.name == "get_weather"
    assert call.id, "Bedrock must supply a toolUseId to correlate the result"
    assert isinstance(call.input, dict) and "city" in call.input


async def test_live_tool_result_round_trip() -> None:
    """A ``build_history`` payload is accepted and the model uses the result.

    Exercises the verbatim-echo requirement end to end: if the assistant turn
    were reconstructed rather than echoed, this call would fail with a
    ValidationException instead of returning an answer.
    """
    llm = _llm()
    first = await llm.invoke_with_tools(
        "You use tools when they are available.",
        "What is the weather in Seattle? Use the tool.",
        tools=[WEATHER_TOOL],
    )
    assert first.tool_calls, "expected the model to request the tool"

    from charter.tools import ToolResult

    results = [ToolResult(tool_use_id=c.id, name=c.name, content="52F, light rain") for c in first.tool_calls]
    history = llm.build_history([], first, results)

    second = await llm.invoke_with_tools(
        "You use tools when they are available.",
        "",
        tools=[WEATHER_TOOL],
        history=history,
    )

    assert second.stop_reason == "end_turn"
    assert "52" in second.text or "rain" in second.text.lower()


async def test_live_end_to_end_agent_run() -> None:
    """A full agent run: contract -> executor -> mediated tool loop -> result.

    The payoff test. Confirms the pieces compose against real Bedrock, and that
    cost telemetry lands on the result without the handler bookkeeping it.
    """
    contract = AgentContract(
        identity=Identity(name="live-weather", role="assistant"),
        problem=ProblemFraming(statement="Answer weather questions using tools."),
        tools=[WEATHER_TOOL],
        workflow=WorkflowSpec(max_iterations=4, phases=[PhaseSpec(name="answer")]),
    )

    registry = ToolRegistry(contract=contract)

    async def get_weather(payload: dict[str, object]) -> str:
        # Side-effect free: echoes a fixed reading for whatever city was asked.
        return f"{payload.get('city', 'unknown')}: 52F, light rain"

    registry.register("get_weather", get_weather)

    executor = WorkflowExecutor(PassthroughAgent(contract), llm=_llm(), tools=registry, max_cost=0.50)

    async def answer(task, phase_result, prior):  # type: ignore[no-untyped-def]
        loop = await prior["_tools"](
            "You answer weather questions. Use the tool, then state the reading.",
            "What is the weather in Seattle?",
        )
        return {"answer": loop.text, "tool_calls": len(loop.tool_calls)}

    executor.register_handler("answer", answer)
    assert executor.validate_tools() == [], "every declared tool should be bound"

    result = await executor.run(AgentTask(input_data={"city": "Seattle"}))

    assert result.status == PhaseStatus.COMPLETED, result.error
    assert result.flat_output["tool_calls"] >= 1, "the model should have used the tool"
    assert "52" in result.flat_output["answer"] or "rain" in result.flat_output["answer"].lower()
    assert result.total_cost > 0, "executor-mediated spend must reach the result"
    assert result.total_tokens_in > 0
