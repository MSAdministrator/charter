"""
Executor safety guarantees: the cost budget, phase deadlines, and escalation.

Each test pins a control that used to fail open -- the budget overspent by
concurrent phases, a deadline lost to overlapping approvals, a NaN score read
as certainty, an escalation that was recorded and then ignored.
"""

from __future__ import annotations

import asyncio
import itertools
from typing import Any

import pytest

from charter.base import BaseAgent
from charter.confidence import calculate_weighted_confidence, check_human_review_threshold
from charter.contracts import (
    AgentContract,
    EscalationPolicy,
    Identity,
    PhaseSpec,
    ProblemFraming,
    ToolSpec,
    WorkflowSpec,
)
from charter.execution import WorkflowExecutor
from charter.llm.provider import STOP_REASON_TOOL_USE, LLMResponse
from charter.models import AgentResult, AgentTask, ConfidenceFactors, PhaseResult
from charter.tools import ToolCall, ToolRegistry, ToolResult
from charter.types import ConfidenceLevel, EscalationAction, PhaseStatus, WorkflowMode


class PassthroughAgent(BaseAgent):
    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError


def _contract(
    phases: list[PhaseSpec],
    *,
    mode: WorkflowMode = WorkflowMode.PIPELINE,
    action: EscalationAction = EscalationAction.REQUEST_REVIEW,
    tools: list[ToolSpec] | None = None,
) -> AgentContract:
    return AgentContract(
        identity=Identity(name="safety", role="test"),
        problem=ProblemFraming(statement="Pin executor safety"),
        tools=tools or [],
        workflow=WorkflowSpec(
            mode=mode,
            phases=phases,
            escalation_policy=EscalationPolicy(threshold=0.5, action=action),
        ),
    )


class AlwaysCallsTools:
    """A provider whose every turn requests another tool call, at a fixed cost."""

    def __init__(self, cost: float) -> None:
        self._cost = cost
        self._ids = itertools.count()

    async def invoke_with_tools(self, system_prompt: str, user_message: str, **kwargs: Any) -> LLMResponse:
        await asyncio.sleep(0)
        return LLMResponse(
            text="again",
            stop_reason=STOP_REASON_TOOL_USE,
            tool_calls=[ToolCall(id=f"c{next(self._ids)}", name="lookup")],
            cost=self._cost,
        )

    def build_history(self, history: list[Any], response: LLMResponse, results: list[ToolResult]) -> list[Any]:
        return [*history, response.text]


async def _lookup(payload: dict[str, Any]) -> str:
    return "ok"


def _scored(score: float):
    async def handler(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        phase_result.confidence = score
        return {"done": True}

    return handler


# ---------------------------------------------------------------------------
# Cost budget
# ---------------------------------------------------------------------------


async def test_concurrent_phases_share_one_budget() -> None:
    """Three phases in one wave used to each spend the full budget: 18.0 against 5.0."""
    phases = [PhaseSpec(name=n, parallel_group=1) for n in ("a", "b", "c")]
    contract = _contract(phases, tools=[ToolSpec(name="lookup")])
    registry = ToolRegistry(contract=contract)
    registry.register("lookup", _lookup)
    executor = WorkflowExecutor(
        PassthroughAgent(contract), llm=AlwaysCallsTools(cost=1.0), tools=registry, max_cost=5.0
    )

    async def spend(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        await prior["_tools"]("system", "keep going", max_iterations=50)
        return {}

    for name in ("a", "b", "c"):
        executor.register_handler(name, spend)

    result = await executor.run(AgentTask(input_data={}))

    # Each phase may overshoot by the one call whose cost is unknowable until
    # it returns, so the ceiling is the budget plus one call per phase.
    assert result.total_cost <= 5.0 + 3 * 1.0
    assert result.status == PhaseStatus.FAILED


# ---------------------------------------------------------------------------
# Deadlines
# ---------------------------------------------------------------------------


async def test_overlapping_suspensions_restore_the_real_deadline() -> None:
    """Two concurrent approvals used to leave the phase with an hour on its clock."""
    contract = _contract([PhaseSpec(name="p", timeout_seconds=0.3)])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def approve() -> None:
        executor.suspend_deadline("p")
        await asyncio.sleep(0.05)
        executor.resume_deadline("p", 0.05)

    async def handler(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        await asyncio.gather(approve(), approve())
        await asyncio.sleep(2)
        return {"finished": True}

    executor.register_handler("p", handler)

    result = await executor.run(AgentTask(input_data={}))

    assert result.phases[0].status == PhaseStatus.TIMED_OUT


async def test_a_single_suspension_still_credits_the_wait() -> None:
    contract = _contract([PhaseSpec(name="p", timeout_seconds=0.2)])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def handler(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        executor.suspend_deadline("p")
        await asyncio.sleep(0.3)
        executor.resume_deadline("p", 0.3)
        return {"finished": True}

    executor.register_handler("p", handler)

    result = await executor.run(AgentTask(input_data={}))

    assert result.status == PhaseStatus.COMPLETED


# ---------------------------------------------------------------------------
# NaN confidence
# ---------------------------------------------------------------------------


def test_nan_is_never_read_as_confidence() -> None:
    nan = float("nan")

    assert ConfidenceLevel.from_score(nan) == ConfidenceLevel.VERY_LOW
    assert check_human_review_threshold(nan) is True
    assert calculate_weighted_confidence(ConfidenceFactors(signal_strength=nan, corroboration=1.0)) < 1.0


async def test_a_nan_phase_score_escalates() -> None:
    contract = _contract([PhaseSpec(name="p")])
    executor = WorkflowExecutor(PassthroughAgent(contract))
    executor.register_handler("p", _scored(float("nan")))

    result = await executor.run(AgentTask(input_data={}))

    assert len(result.escalations) == 1
    assert result.needs_review is True


# ---------------------------------------------------------------------------
# Escalation acts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [WorkflowMode.PIPELINE, WorkflowMode.AUTONOMOUS])
async def test_halt_stops_the_run(mode: WorkflowMode) -> None:
    phases = [PhaseSpec(name="first"), PhaseSpec(name="second", depends_on=["first"])]
    contract = _contract(phases, mode=mode, action=EscalationAction.HALT)
    executor = WorkflowExecutor(PassthroughAgent(contract))
    second_ran = False

    async def second(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        nonlocal second_ran
        second_ran = True
        return {}

    executor.register_handler("first", _scored(0.2))
    executor.register_handler("second", second)

    result = await executor.run(AgentTask(input_data={}))

    assert result.status == PhaseStatus.ESCALATED
    assert result.needs_review is True
    assert second_ran is False


@pytest.mark.parametrize("mode", [WorkflowMode.PIPELINE, WorkflowMode.AUTONOMOUS])
async def test_request_review_finishes_but_flags_the_run(mode: WorkflowMode) -> None:
    phases = [PhaseSpec(name="first"), PhaseSpec(name="second", depends_on=["first"])]
    contract = _contract(phases, mode=mode, action=EscalationAction.REQUEST_REVIEW)
    executor = WorkflowExecutor(PassthroughAgent(contract))
    executor.register_handler("first", _scored(0.2))
    executor.register_handler("second", _scored(0.9))

    result = await executor.run(AgentTask(input_data={}))

    assert result.status == PhaseStatus.COMPLETED
    assert result.needs_review is True
    assert [e.phase for e in result.escalations] == ["first"]


async def test_halt_applies_to_a_phase_in_a_parallel_wave() -> None:
    phases = [PhaseSpec(name="a", parallel_group=1), PhaseSpec(name="b", parallel_group=1)]
    contract = _contract(phases, action=EscalationAction.HALT)
    executor = WorkflowExecutor(PassthroughAgent(contract))
    executor.register_handler("a", _scored(0.9))
    executor.register_handler("b", _scored(0.1))

    result = await executor.run(AgentTask(input_data={}))

    assert result.status == PhaseStatus.ESCALATED


async def test_an_unscored_phase_does_not_escalate() -> None:
    contract = _contract([PhaseSpec(name="p")], action=EscalationAction.HALT)
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def unscored(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        return {"done": True}

    executor.register_handler("p", unscored)

    result = await executor.run(AgentTask(input_data={}))

    assert result.status == PhaseStatus.COMPLETED
    assert result.escalations == []


# ---------------------------------------------------------------------------
# Retries and timeouts
# ---------------------------------------------------------------------------


async def test_a_retry_starts_without_the_failed_attempts_decisions() -> None:
    """0.9 from a failed attempt and 0.1 from the retry used to average to 0.5."""
    contract = _contract([PhaseSpec(name="p", retry_limit=1)])
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)
    attempts = 0

    async def handler(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        confidence = 0.9 if attempts == 1 else 0.1
        agent.record_decision(phase_result, decision="d", rationale="r", confidence=confidence)
        if attempts == 1:
            raise RuntimeError("transient")
        return {"ok": True}

    executor.register_handler("p", handler)

    result = await executor.run(AgentTask(input_data={}))

    phase = result.phases[0]
    assert phase.confidence == pytest.approx(0.1)
    assert len(phase.decisions) == 1


async def test_a_handlers_own_timeout_error_is_a_failure_not_a_phase_timeout() -> None:
    contract = _contract([PhaseSpec(name="p", timeout_seconds=10)])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def handler(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("upstream API timed out")

    executor.register_handler("p", handler)

    result = await executor.run(AgentTask(input_data={}))

    assert result.phases[0].status == PhaseStatus.FAILED
    assert "upstream API timed out" in (result.phases[0].error or "")


# ---------------------------------------------------------------------------
# Concurrent runs
# ---------------------------------------------------------------------------


async def test_concurrent_runs_on_one_executor_do_not_share_a_budget() -> None:
    """Each run's tool loop must see only its own spend, never another run's.

    One run spends 3.0, inside the 3.5 budget; two interleaved runs sharing
    state would see 4.0 before their third call and halt early.
    """
    from charter.regression import RegressionRunner, Scenario

    contract = _contract([PhaseSpec(name="p")], tools=[ToolSpec(name="lookup")])
    registry = ToolRegistry(contract=contract)
    registry.register("lookup", _lookup)
    executor = WorkflowExecutor(
        PassthroughAgent(contract), llm=AlwaysCallsTools(cost=1.0), tools=registry, max_cost=3.5
    )

    async def spend(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        await prior["_tools"]("system", "go", max_iterations=3)
        return {"ok": True}

    executor.register_handler("p", spend)
    runs: list[AgentResult] = []

    async def run(task: AgentTask) -> AgentResult:
        result = await executor.run(task)
        runs.append(result)
        return result

    await RegressionRunner(run, concurrency=2).run(
        [Scenario(scenario_id="a", input_data={}), Scenario(scenario_id="b", input_data={})]
    )

    assert [r.total_cost for r in runs] == [3.0, 3.0]


def test_regression_runner_rejects_zero_concurrency() -> None:
    from charter.regression import RegressionRunner

    with pytest.raises(ValueError, match="concurrency"):
        RegressionRunner(lambda task: None, concurrency=0)


# ---------------------------------------------------------------------------
# Learned lessons reach the run
# ---------------------------------------------------------------------------


async def test_learned_lessons_are_retrieved_for_the_task() -> None:
    from charter.context import ContextEngine

    class Lessons:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def retrieve_lessons(self, agent_id: str, query: str, max_results: int = 5) -> list[dict[str, Any]]:
            self.queries.append(query)
            return [{"summary": "last time this domain was benign"}]

    lessons = Lessons()
    contract = _contract([PhaseSpec(name="p")])
    executor = WorkflowExecutor(PassthroughAgent(contract), context_engine=ContextEngine(learned_provider=lessons))
    seen: list[Any] = []

    async def handler(task: AgentTask, phase_result: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        seen.append(prior["_context"].lessons)
        return {}

    executor.register_handler("p", handler)

    await executor.run(AgentTask(input_data={"indicator": "example.com", "notes": ["seen in mail"]}))

    assert lessons.queries == ["example.com seen in mail"]
    assert seen == [[{"summary": "last time this domain was benign"}]]
