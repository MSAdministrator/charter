"""
Tests for charter.agentic -- the model/tool exchange loop.

Uses a scripted fake provider throughout: no network, no boto3, no credentials.
The fake is the point of the design -- the loop is provider-agnostic, so a
local stand-in exercises it completely.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from charter.agentic import ToolLoopResult, run_tool_loop
from charter.base import BaseAgent
from charter.contracts import (
    AgentContract,
    Identity,
    PhaseSpec,
    ProblemFraming,
    ToolSpec,
    WorkflowSpec,
)
from charter.execution import WorkflowExecutor
from charter.llm.provider import STOP_REASON_TOOL_USE, LLMResponse
from charter.models import AgentResult, AgentTask, PhaseResult
from charter.tools import ToolCall, ToolRegistry, ToolResult
from charter.types import PhaseStatus


class FakeToolLLM:
    """Scripted ToolLLMProvider. Replays a fixed list of responses in order.

    Satisfies the protocol structurally -- no inheritance, matching the
    framework's Protocol-based extension model.
    """

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.histories: list[list[Any]] = []
        self.offered_tools: list[list[str]] = []

    async def invoke_with_tools(
        self,
        system_prompt: str,
        user_message: str,
        *,
        tools: list[ToolSpec],
        history: list[Any] | None = None,
        model_id: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        trace_id: str = "",
    ) -> LLMResponse:
        self.calls += 1
        self.histories.append(list(history or []))
        self.offered_tools.append([t.name for t in tools])
        if not self._responses:
            return LLMResponse(text="done", stop_reason="end_turn")
        return self._responses.pop(0)

    def build_history(
        self,
        history: list[Any],
        response: LLMResponse,
        results: list[ToolResult],
    ) -> list[Any]:
        return [*history, {"assistant": response.text}, {"tool_results": [r.tool_use_id for r in results]}]


def _tool_response(*calls: ToolCall, cost: float = 0.01, tokens: int = 100) -> LLMResponse:
    return LLMResponse(
        text="calling tools",
        stop_reason=STOP_REASON_TOOL_USE,
        tool_calls=list(calls),
        cost=cost,
        tokens_in=tokens,
        tokens_out=tokens // 4,
    )


def _final_response(text: str = "all done", cost: float = 0.01, tokens: int = 100) -> LLMResponse:
    return LLMResponse(
        text=text,
        stop_reason="end_turn",
        cost=cost,
        tokens_in=tokens,
        tokens_out=tokens // 4,
    )


def _contract(*tools: ToolSpec, phases: list[PhaseSpec] | None = None) -> AgentContract:
    return AgentContract(
        identity=Identity(name="loop-test", role="test"),
        problem=ProblemFraming(statement="Exercise the tool loop"),
        tools=list(tools),
        workflow=WorkflowSpec(phases=phases or [PhaseSpec(name="analyze")]),
    )


async def _echo(payload: dict[str, Any]) -> dict[str, Any]:
    return {"echoed": payload}


def _registry(contract: AgentContract, **handlers: Any) -> ToolRegistry:
    registry = ToolRegistry(contract=contract)
    registry.register_all(handlers or {t.name: _echo for t in contract.tools})
    return registry


class PassthroughAgent(BaseAgent):
    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError("Use WorkflowExecutor instead")


# ---------------------------------------------------------------------------
# Loop control flow
# ---------------------------------------------------------------------------


async def test_loop_dispatches_tools_then_returns_final_text() -> None:
    contract = _contract(ToolSpec(name="search"))
    registry = _registry(contract)
    llm = FakeToolLLM(
        [
            _tool_response(ToolCall(id="t1", name="search", input={"q": "phishing"})),
            _final_response("verdict: benign"),
        ]
    )

    result = await run_tool_loop(llm, "sys", "user", registry=registry)

    assert result.text == "verdict: benign"
    assert result.iterations == 2
    assert [c.name for c in result.tool_calls] == ["search"]
    assert result.tool_results[0].content == {"echoed": {"q": "phishing"}}
    assert result.exhausted is False


async def test_loop_returns_immediately_when_no_tools_requested() -> None:
    contract = _contract(ToolSpec(name="search"))
    llm = FakeToolLLM([_final_response("answered directly")])

    result = await run_tool_loop(llm, "sys", "user", registry=_registry(contract))

    assert result.iterations == 1
    assert result.tool_calls == []
    assert llm.calls == 1


async def test_loop_runs_multiple_tools_in_one_turn() -> None:
    contract = _contract(ToolSpec(name="a"), ToolSpec(name="b"))
    llm = FakeToolLLM(
        [
            _tool_response(
                ToolCall(id="t1", name="a", input={}),
                ToolCall(id="t2", name="b", input={}),
            ),
            _final_response(),
        ]
    )

    result = await run_tool_loop(llm, "sys", "user", registry=_registry(contract))

    assert [c.name for c in result.tool_calls] == ["a", "b"]
    assert len(result.tool_results) == 2


async def test_loop_feeds_history_forward() -> None:
    """Each turn must see the prior exchange, or the model loops forever."""
    contract = _contract(ToolSpec(name="search"))
    llm = FakeToolLLM(
        [
            _tool_response(ToolCall(id="t1", name="search", input={})),
            _tool_response(ToolCall(id="t2", name="search", input={})),
            _final_response(),
        ]
    )

    await run_tool_loop(llm, "sys", "user", registry=_registry(contract))

    assert llm.histories[0] == [], "first call has no history"
    assert len(llm.histories[1]) == 2, "second call sees assistant turn + tool results"
    assert len(llm.histories[2]) == 4, "history accumulates"


async def test_loop_offers_only_registered_tools() -> None:
    contract = _contract(ToolSpec(name="implemented"), ToolSpec(name="declared_only"))
    registry = ToolRegistry(contract=contract)
    registry.register("implemented", _echo)
    llm = FakeToolLLM([_final_response()])

    await run_tool_loop(llm, "sys", "user", registry=registry)

    assert llm.offered_tools[0] == ["implemented"]


# ---------------------------------------------------------------------------
# Bounds -- tool results are untrusted and must not drive unbounded spend
# ---------------------------------------------------------------------------


async def test_loop_stops_at_max_iterations() -> None:
    """A model that never stops asking must be cut off."""
    contract = _contract(ToolSpec(name="search"))
    llm = FakeToolLLM([_tool_response(ToolCall(id=f"t{i}", name="search", input={})) for i in range(50)])

    result = await run_tool_loop(llm, "sys", "user", registry=_registry(contract), max_iterations=3)

    assert result.iterations == 3
    assert result.exhausted is True
    assert "max_iterations" in result.halted_reason
    assert llm.calls == 3


async def test_loop_respects_max_tool_calls() -> None:
    contract = _contract(ToolSpec(name="search"))
    llm = FakeToolLLM(
        [
            _tool_response(
                ToolCall(id="t1", name="search", input={}),
                ToolCall(id="t2", name="search", input={}),
                ToolCall(id="t3", name="search", input={}),
            ),
            _tool_response(ToolCall(id="t4", name="search", input={})),
            _final_response(),
        ]
    )

    result = await run_tool_loop(llm, "sys", "user", registry=_registry(contract), max_tool_calls=2)

    assert len(result.tool_calls) == 2, "call budget must clamp within a turn"
    assert result.exhausted is True
    assert "tool call budget" in result.halted_reason


async def test_loop_halts_when_should_halt_returns_true() -> None:
    contract = _contract(ToolSpec(name="search"))
    llm = FakeToolLLM([_tool_response(ToolCall(id="t1", name="search", input={}))] * 5)
    iterations = {"n": 0}

    def halt_after_two() -> bool:
        iterations["n"] += 1
        return iterations["n"] > 2

    result = await run_tool_loop(llm, "sys", "user", registry=_registry(contract), should_halt=halt_after_two)

    assert result.halted_reason == "halted before completion"
    assert llm.calls == 2


async def test_loop_returns_when_provider_signals_tools_but_parses_none() -> None:
    """A provider bug must not become an infinite spend loop.

    Looping again would re-send an identical request for an identical empty
    result, so returning is the only safe move.
    """
    contract = _contract(ToolSpec(name="search"))
    llm = FakeToolLLM([LLMResponse(text="", stop_reason=STOP_REASON_TOOL_USE, tool_calls=[])] * 5)

    result = await run_tool_loop(llm, "sys", "user", registry=_registry(contract))

    assert llm.calls == 1
    assert "no tool calls" in result.halted_reason


async def test_failing_tool_does_not_abort_the_loop() -> None:
    """The model should get the error and be able to recover."""

    async def boom(payload: dict[str, Any]) -> Any:
        raise RuntimeError("service down")

    contract = _contract(ToolSpec(name="broken", retry_limit=0))
    registry = ToolRegistry(contract=contract)
    registry.register("broken", boom)
    llm = FakeToolLLM(
        [
            _tool_response(ToolCall(id="t1", name="broken", input={})),
            _final_response("recovered without the tool"),
        ]
    )

    result = await run_tool_loop(llm, "sys", "user", registry=registry)

    assert result.text == "recovered without the tool"
    assert len(result.errored_tools) == 1
    assert "service down" in result.errored_tools[0].content


# ---------------------------------------------------------------------------
# Telemetry -- the framework owns the LLM call, so accounting is mandatory
# ---------------------------------------------------------------------------


async def test_loop_accumulates_telemetry_across_iterations() -> None:
    contract = _contract(ToolSpec(name="search"))
    llm = FakeToolLLM(
        [
            _tool_response(ToolCall(id="t1", name="search", input={}), cost=0.02, tokens=1000),
            _tool_response(ToolCall(id="t2", name="search", input={}), cost=0.03, tokens=2000),
            _final_response(cost=0.01, tokens=500),
        ]
    )

    result = await run_tool_loop(llm, "sys", "user", registry=_registry(contract))

    assert result.cost == pytest.approx(0.06)
    assert result.tokens_in == 3500
    assert result.tokens_out == 875


async def test_loop_records_telemetry_onto_phase_result() -> None:
    """This is the mechanism that makes max_cost enforceable."""
    contract = _contract(ToolSpec(name="search"))
    phase = PhaseResult(phase_name="analyze")
    llm = FakeToolLLM(
        [
            _tool_response(ToolCall(id="t1", name="search", input={}), cost=0.02, tokens=1000),
            _final_response(cost=0.01, tokens=500),
        ]
    )

    await run_tool_loop(llm, "sys", "user", registry=_registry(contract), phase_result=phase)

    assert phase.cost == pytest.approx(0.03)
    assert phase.tokens_in == 1500
    assert phase.tokens_out == 375


# ---------------------------------------------------------------------------
# Executor integration
# ---------------------------------------------------------------------------


async def test_executor_exposes_tool_loop_to_handlers() -> None:
    contract = _contract(ToolSpec(name="search"))
    registry = _registry(contract)
    llm = FakeToolLLM(
        [
            _tool_response(ToolCall(id="t1", name="search", input={"q": "x"}), cost=0.02, tokens=1000),
            _final_response("benign", cost=0.01, tokens=500),
        ]
    )

    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent, llm=llm, tools=registry)

    async def handler(task, phase_result, prior):
        loop = await prior["_tools"]("sys", "classify this")
        return {"verdict": loop.text, "tools_used": [c.name for c in loop.tool_calls]}

    executor.register_handler("analyze", handler)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.COMPLETED
    assert result.flat_output["verdict"] == "benign"
    assert result.flat_output["tools_used"] == ["search"]
    # Telemetry reached the result without the handler reporting anything.
    assert result.total_cost == pytest.approx(0.03)
    assert result.total_tokens_in == 1500


async def test_executor_max_cost_halts_tool_loop_midflight() -> None:
    """``max_cost`` must stop a loop that is spending, not just check between phases.

    Two things have to hold: the loop stops early (rather than burning all 20
    scripted responses), and the run itself then fails on budget. The phase
    output carries the halt reason -- the run-level ``output`` is empty because
    a budget-failed run never merges phase outputs.
    """
    contract = _contract(ToolSpec(name="search"))
    registry = _registry(contract)
    llm = FakeToolLLM([_tool_response(ToolCall(id=f"t{i}", name="search", input={}), cost=0.02) for i in range(20)])

    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent, llm=llm, tools=registry, max_cost=0.03)

    async def handler(task, phase_result, prior):
        loop = await prior["_tools"]("sys", "go")
        return {"halted": loop.halted_reason, "iterations": loop.iterations}

    executor.register_handler("analyze", handler)
    result = await executor.run(AgentTask())

    assert llm.calls < 20, f"budget should curtail spending, but made {llm.calls} calls"

    phase = result.phases[0]
    assert phase.output["halted"] == "halted before completion"
    assert phase.cost > 0.03, "the phase recorded real spend without handler bookkeeping"

    assert result.status == PhaseStatus.FAILED
    assert result.error is not None and "Cost budget exceeded" in result.error


async def test_max_cost_is_cumulative_across_phases() -> None:
    """The budget covers the whole run, not each phase separately.

    Previously the mid-flight halt compared only the *current* phase's cost
    against ``max_cost``, so every phase began again on a full budget: a run of
    N phases could spend N times the limit.  Here phase one consumes 90% of the
    budget, so phase two must be curtailed almost immediately rather than
    granted a fresh 0.01 to spend.
    """
    contract = _contract(
        ToolSpec(name="search"),
        phases=[PhaseSpec(name="first"), PhaseSpec(name="second", depends_on=["first"])],
    )
    registry = _registry(contract)
    llm = FakeToolLLM(
        [
            # Phase one: a single cheap call that ends the turn at 90% of budget.
            _final_response(cost=0.009),
            # Phase two: would happily burn 0.01 per call, ten times over.
            *[_tool_response(ToolCall(id=f"t{i}", name="search", input={}), cost=0.01) for i in range(10)],
        ]
    )

    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent, llm=llm, tools=registry, max_cost=0.01)

    async def handler(task, phase_result, prior):
        await prior["_tools"]("sys", "go")
        return {"ok": True}

    executor.register_handler("first", handler)
    executor.register_handler("second", handler)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.FAILED
    assert result.error is not None and "Cost budget exceeded" in result.error

    # One call for phase one, then phase two halts after a single call takes the
    # run over budget -- not after spending a second full budget of its own.
    assert llm.calls == 2, f"expected the run budget to curtail phase two immediately, got {llm.calls} calls"
    assert result.total_cost == pytest.approx(0.019)


async def test_run_tools_without_llm_raises_clear_error() -> None:
    contract = _contract(ToolSpec(name="search"))
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    with pytest.raises(ValueError, match="requires WorkflowExecutor"):
        await executor.run_tools("sys", "user", PhaseResult(phase_name="analyze"))


def test_validate_tools_reports_unregistered() -> None:
    contract = _contract(ToolSpec(name="a"), ToolSpec(name="b"))
    agent = PassthroughAgent(contract)

    registry = ToolRegistry(contract=contract)
    registry.register("a", _echo)

    assert WorkflowExecutor(agent, tools=registry).validate_tools() == ["b"]
    assert sorted(WorkflowExecutor(agent).validate_tools()) == ["a", "b"]


async def test_handlers_without_tools_configured_see_no_tools_key() -> None:
    """Existing handlers must be unaffected when no tool support is configured."""
    contract = _contract()
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)
    seen: dict[str, Any] = {}

    async def handler(task, phase_result, prior):
        seen.update({"has_tools": "_tools" in prior})
        return {"ok": True}

    executor.register_handler("analyze", handler)
    await executor.run(AgentTask())

    assert seen["has_tools"] is False


async def test_caller_supplied_result_accumulates_progress() -> None:
    """A caller-owned result collects progress as the loop runs.

    This is what makes a cancelled loop recoverable: the caller still holds the
    object, so whatever the loop had done survives the coroutine dying.
    """
    contract = _contract(ToolSpec(name="search"))
    registry = _registry(contract)
    llm = FakeToolLLM(
        [
            _tool_response(ToolCall(id="t1", name="search", input={}), cost=0.01),
            _final_response("done", cost=0.01),
        ]
    )

    caller_owned = ToolLoopResult()
    returned = await run_tool_loop(llm, "sys", "go", registry=registry, result=caller_owned)

    assert returned is caller_owned, "the caller's object should be the one populated"
    assert caller_owned.iterations == 2
    assert [c.name for c in caller_owned.tool_calls] == ["search"]
    assert caller_owned.cost == pytest.approx(0.02)


async def test_cancelled_loop_leaves_partial_progress_in_caller_result() -> None:
    """Cancelling mid-flight must not discard completed round-trips.

    The tokens for those round-trips are billed whether or not the loop
    finishes, so throwing the work away is pure loss.
    """
    contract = _contract(ToolSpec(name="search"))
    registry = _registry(contract)

    class Stalls:
        """Answers once with a tool call, then hangs forever."""

        def __init__(self) -> None:
            self.calls = 0

        async def invoke_with_tools(self, system_prompt, user_message, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            if self.calls == 1:
                return _tool_response(ToolCall(id="t1", name="search", input={}), cost=0.01)
            await asyncio.sleep(30)
            raise AssertionError("unreachable")

        def build_history(self, history, response, results):  # type: ignore[no-untyped-def]
            return [*history, {"turn": response.text}]

    partial = ToolLoopResult()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            run_tool_loop(Stalls(), "sys", "go", registry=registry, result=partial),
            timeout=0.25,
        )

    assert partial.iterations == 1, "the completed round-trip should be recorded"
    assert [c.name for c in partial.tool_calls] == ["search"]
    assert partial.cost == pytest.approx(0.01), "billed spend must survive cancellation"


async def test_phase_timeout_salvages_partial_tool_output() -> None:
    """A timed-out phase reports what its tool loop achieved, marked partial.

    Previously such a phase returned ``output={}`` -- so a run that spent
    122k tokens looked identical to one that did nothing.
    """
    contract = _contract(
        ToolSpec(name="search"),
        phases=[PhaseSpec(name="analyze", timeout_seconds=0.3)],
    )
    registry = _registry(contract)

    class Stalls:
        def __init__(self) -> None:
            self.calls = 0

        async def invoke_with_tools(self, system_prompt, user_message, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            if self.calls == 1:
                return _tool_response(ToolCall(id="t1", name="search", input={}), cost=0.01)
            await asyncio.sleep(30)
            raise AssertionError("unreachable")

        def build_history(self, history, response, results):  # type: ignore[no-untyped-def]
            return [*history, {"turn": response.text}]

    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent, llm=Stalls(), tools=registry)

    async def handler(task, phase_result, prior):
        await prior["_tools"]("sys", "go")
        return {"never": "reached"}

    executor.register_handler("analyze", handler)
    result = await executor.run(AgentTask())

    phase = result.phases[0]
    assert phase.status == PhaseStatus.TIMED_OUT
    assert phase.output.get("partial") is True, "salvaged output must be marked partial"
    assert phase.output.get("tools_used") == ["search"]
    assert phase.output.get("iterations") == 1
    assert phase.cost == pytest.approx(0.01), "spend is recorded even on timeout"


async def test_completed_phase_output_is_not_marked_partial() -> None:
    """The salvage path must not touch a phase that returned normally."""
    contract = _contract(ToolSpec(name="search"), phases=[PhaseSpec(name="analyze")])
    registry = _registry(contract)
    llm = FakeToolLLM([_final_response("all done", cost=0.01)])
    executor = WorkflowExecutor(PassthroughAgent(contract), llm=llm, tools=registry)

    async def handler(task, phase_result, prior):
        loop = await prior["_tools"]("sys", "go")
        return {"summary": loop.text}

    executor.register_handler("analyze", handler)
    result = await executor.run(AgentTask())

    assert result.phases[0].status == PhaseStatus.COMPLETED
    assert "partial" not in result.phases[0].output
    assert result.phases[0].output["summary"] == "all done"


async def test_note_pause_extends_a_live_phase_deadline() -> None:
    """Time credited back to a phase must not count against its timeout.

    A phase timeout bounds how long the *agent* may work. An approval prompt
    blocks inside the handler, so without crediting it a human's deliberation
    cancels the very work they just authorised: a job approved after four
    minutes would be discarded by a 180-second deadline.
    """
    contract = _contract(phases=[PhaseSpec(name="gated", timeout_seconds=0.3)])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def handler(task, phase_result, prior):
        await asyncio.sleep(0.2)
        # Stand in for a human taking longer than the whole budget.
        executor.note_pause("gated", 0.5)
        await asyncio.sleep(0.35)
        return {"approved": True}

    executor.register_handler("gated", handler)
    result = await executor.run(AgentTask())

    assert result.phases[0].status == PhaseStatus.COMPLETED, "the credited pause should have saved it"
    assert result.phases[0].output == {"approved": True}


async def test_without_the_credit_the_same_work_times_out() -> None:
    """The companion to the test above: the credit is what makes the difference."""
    contract = _contract(phases=[PhaseSpec(name="gated", timeout_seconds=0.3)])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def handler(task, phase_result, prior):
        await asyncio.sleep(0.2)
        await asyncio.sleep(0.35)  # no pause reported
        return {"approved": True}

    executor.register_handler("gated", handler)
    result = await executor.run(AgentTask())

    assert result.phases[0].status == PhaseStatus.TIMED_OUT


async def test_note_pause_is_a_noop_for_an_unknown_phase() -> None:
    """Reporting a pause for a finished or unknown phase must not raise.

    The gate fires from inside a tool call and cannot know the phase is already
    unwinding; a crash there would take down a run over bookkeeping.
    """
    contract = _contract(phases=[PhaseSpec(name="a")])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    executor.note_pause("nonexistent", 1.0)
    executor.note_pause("a", 0.0)
    executor.note_pause("a", -5.0)


async def test_note_pause_only_extends_never_shortens() -> None:
    """A negative or zero credit is ignored rather than tightening a deadline."""
    contract = _contract(phases=[PhaseSpec(name="quick", timeout_seconds=0.4)])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def handler(task, phase_result, prior):
        executor.note_pause("quick", -10.0)  # must not bring the deadline forward
        await asyncio.sleep(0.15)
        return {"ok": True}

    executor.register_handler("quick", handler)
    result = await executor.run(AgentTask())

    assert result.phases[0].status == PhaseStatus.COMPLETED


async def test_deadline_survives_an_operator_slower_than_the_timeout() -> None:
    """The end-to-end case that failed live, through the real registry.

    A human took longer than the phase deadline. Crediting the pause afterwards
    hit an already-expired timeout, ``reschedule`` raised ``RuntimeError``, and
    ``ToolRegistry`` treated the raising callback as a denial -- refusing the scan
    the operator had just approved. Suspending before the wait is what fixes it.
    """
    contract = _contract(
        ToolSpec(name="startScan", timeout_seconds=5.0),
        phases=[PhaseSpec(name="scan", timeout_seconds=0.3)],
    )
    executor: WorkflowExecutor

    async def slow_operator(call: ToolCall, spec: ToolSpec) -> bool:
        executor.suspend_deadline("scan")
        started = asyncio.get_running_loop().time()
        try:
            await asyncio.sleep(0.5)  # longer than the phase's whole deadline
            return True
        finally:
            executor.resume_deadline("scan", asyncio.get_running_loop().time() - started)

    registry = ToolRegistry(
        contract=contract,
        approval_callback=slow_operator,
        require_approval_for=["startScan"],
    )
    registry.register("startScan", lambda payload: asyncio.sleep(0, result="scan-42"))

    llm = FakeToolLLM(
        [
            _tool_response(ToolCall(id="h1", name="startScan", input={"name": "h"}), cost=0.01),
            _final_response("scan started", cost=0.01),
        ]
    )
    executor = WorkflowExecutor(PassthroughAgent(contract), llm=llm, tools=registry)

    async def handler(task, phase_result, prior):
        loop = await prior["_tools"]("sys", "start the scan")
        return {"errors": len(loop.errored_tools), "tools": [c.name for c in loop.tool_calls]}

    executor.register_handler("scan", handler)
    result = await executor.run(AgentTask())

    phase = result.phases[0]
    assert phase.status == PhaseStatus.COMPLETED, f"the approved scan should have run: {phase.error}"
    assert phase.output["errors"] == 0, "approval must not have been read as a denial"
    assert phase.output["tools"] == ["startScan"]


async def test_note_pause_after_expiry_does_not_raise() -> None:
    """A late credit is a no-op, never an exception.

    ``note_pause`` runs inside an approval callback, where a raised exception is
    treated as a denial -- so a bookkeeping failure would silently refuse work.
    """
    contract = _contract(phases=[PhaseSpec(name="slow", timeout_seconds=0.1)])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def handler(task, phase_result, prior):
        await asyncio.sleep(0.3)
        return {}

    executor.register_handler("slow", handler)
    result = await executor.run(AgentTask())

    assert result.phases[0].status == PhaseStatus.TIMED_OUT
    # The deadline is long gone; both of these must be quiet no-ops.
    executor.note_pause("slow", 10.0)
    executor.resume_deadline("slow", 10.0)


# ---------------------------------------------------------------------------
# Only offered tools are callable
# ---------------------------------------------------------------------------


async def test_a_tool_that_was_not_offered_cannot_be_called() -> None:
    """Registration alone must not make a tool callable; the offer is the authorisation."""
    ran: list[str] = []

    async def handler(payload: dict[str, Any]) -> str:
        ran.append("withheld")
        return "ran"

    contract = AgentContract(
        identity=Identity(name="offer", role="test"),
        problem=ProblemFraming(statement="offer"),
        tools=[ToolSpec(name="withheld")],
    )
    registry = ToolRegistry(contract=contract, require_schema=True)
    registry.register("withheld", handler)
    provider = FakeToolLLM([_tool_response(ToolCall(id="c1", name="withheld"))])

    result = await run_tool_loop(provider, "s", "u", registry=registry)

    assert provider.offered_tools[0] == []
    assert ran == []
    assert result.tool_results[0].is_error
    assert "not offered" in result.tool_results[0].content


async def test_a_truncated_batch_still_answers_every_call_in_the_history() -> None:
    """Bedrock rejects a turn whose tool results don't match the previous turn's calls."""
    contract = AgentContract(
        identity=Identity(name="cap", role="test"),
        problem=ProblemFraming(statement="cap"),
        tools=[ToolSpec(name="lookup")],
    )
    registry = ToolRegistry(contract=contract)

    async def lookup(payload: dict[str, Any]) -> str:
        return "ok"

    registry.register("lookup", lookup)
    calls = [ToolCall(id=f"c{i}", name="lookup") for i in range(4)]
    provider = FakeToolLLM([_tool_response(*calls)])

    result = await run_tool_loop(provider, "s", "u", registry=registry, max_tool_calls=3)

    answered = provider.histories[1][-1]["tool_results"]
    assert answered == ["c0", "c1", "c2", "c3"]
    assert [c.id for c in result.tool_calls] == ["c0", "c1", "c2"]
