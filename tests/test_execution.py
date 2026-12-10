"""Tests for charter.execution -- pipeline and autonomous workflow modes."""

from __future__ import annotations

import asyncio

import pytest

from charter.base import BaseAgent
from charter.contracts import (
    AgentContract,
    Identity,
    PhaseSpec,
    ProblemFraming,
    WorkflowSpec,
)
from charter.execution import WorkflowExecutor
from charter.models import AgentResult, AgentTask
from charter.types import PhaseStatus, WorkflowMode


class PassthroughAgent(BaseAgent):
    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError("Use WorkflowExecutor instead")


def _make_pipeline_contract(phases: list[PhaseSpec]) -> AgentContract:
    return AgentContract(
        identity=Identity(name="pipeline-test", role="test"),
        problem=ProblemFraming(statement="Test pipeline execution"),
        workflow=WorkflowSpec(mode=WorkflowMode.PIPELINE, phases=phases),
    )


def _make_autonomous_contract(phases: list[PhaseSpec], max_iterations: int = 10) -> AgentContract:
    return AgentContract(
        identity=Identity(name="auto-test", role="test"),
        problem=ProblemFraming(statement="Test autonomous execution"),
        workflow=WorkflowSpec(mode=WorkflowMode.AUTONOMOUS, phases=phases, max_iterations=max_iterations),
    )


@pytest.mark.asyncio
async def test_pipeline_sequential():
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="step1"),
            PhaseSpec(name="step2", depends_on=["step1"]),
            PhaseSpec(name="step3", depends_on=["step2"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    order: list[str] = []

    async def handler(task, phase_result, prior):
        order.append(phase_result.phase_name)
        return {"done": True}

    executor.register_handler("step1", handler)
    executor.register_handler("step2", handler)
    executor.register_handler("step3", handler)

    task = AgentTask()
    result = await executor.run(task)

    assert result.status == PhaseStatus.COMPLETED
    assert order == ["step1", "step2", "step3"]
    assert len(result.phases) == 3


@pytest.mark.asyncio
async def test_pipeline_parallel_group():
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="init"),
            PhaseSpec(name="enrich_a", depends_on=["init"], parallel_group=1),
            PhaseSpec(name="enrich_b", depends_on=["init"], parallel_group=1),
            PhaseSpec(name="decide", depends_on=["enrich_a", "enrich_b"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def handler(task, phase_result, prior):
        return {"phase": phase_result.phase_name}

    for name in ["init", "enrich_a", "enrich_b", "decide"]:
        executor.register_handler(name, handler)

    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.COMPLETED
    completed_names = [p.phase_name for p in result.phases if p.status == PhaseStatus.COMPLETED]
    assert "enrich_a" in completed_names
    assert "enrich_b" in completed_names
    assert "decide" in completed_names


@pytest.mark.asyncio
async def test_pipeline_phase_failure_stops():
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="step1"),
            PhaseSpec(name="step2", depends_on=["step1"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def fail_handler(task, phase_result, prior):
        raise RuntimeError("Boom")

    async def ok_handler(task, phase_result, prior):
        return {"ok": True}

    executor.register_handler("step1", fail_handler)
    executor.register_handler("step2", ok_handler)

    result = await executor.run(AgentTask())
    assert result.status == PhaseStatus.FAILED
    assert "step1" in result.error


@pytest.mark.asyncio
async def test_pipeline_missing_handler():
    contract = _make_pipeline_contract([PhaseSpec(name="no_handler")])
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    result = await executor.run(AgentTask())
    assert result.phases[0].status == PhaseStatus.FAILED
    assert "No handler" in result.phases[0].error


@pytest.mark.asyncio
async def test_pipeline_timeout():
    contract = _make_pipeline_contract([PhaseSpec(name="slow", timeout_seconds=0.1)])
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def slow_handler(task, phase_result, prior):
        await asyncio.sleep(5)
        return {}

    executor.register_handler("slow", slow_handler)
    result = await executor.run(AgentTask())

    assert result.phases[0].status == PhaseStatus.TIMED_OUT


@pytest.mark.asyncio
async def test_pipeline_retry():
    contract = _make_pipeline_contract([PhaseSpec(name="flaky", retry_limit=2, timeout_seconds=5.0)])
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    call_count = 0

    async def flaky_handler(task, phase_result, prior):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise RuntimeError("Not yet")
        return {"attempt": call_count}

    executor.register_handler("flaky", flaky_handler)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.COMPLETED
    assert call_count == 3


@pytest.mark.asyncio
async def test_autonomous_mode():
    contract = _make_autonomous_contract(
        [
            PhaseSpec(name="observe"),
            PhaseSpec(name="orient", depends_on=["observe"]),
            PhaseSpec(name="decide", depends_on=["orient"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    executed: list[str] = []

    async def handler(task, phase_result, prior):
        executed.append(phase_result.phase_name)
        return {"done": True}

    executor.register_handler("observe", handler)
    executor.register_handler("orient", handler)
    executor.register_handler("decide", handler)

    result = await executor.run(AgentTask())
    assert result.status == PhaseStatus.COMPLETED
    assert executed == ["observe", "orient", "decide"]


@pytest.mark.asyncio
async def test_autonomous_max_iterations():
    contract = _make_autonomous_contract(
        [PhaseSpec(name=f"phase_{i}") for i in range(20)],
        max_iterations=3,
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def handler(task, phase_result, prior):
        return {}

    for i in range(20):
        executor.register_handler(f"phase_{i}", handler)

    result = await executor.run(AgentTask())
    assert len(result.phases) <= 3


@pytest.mark.asyncio
async def test_autonomous_failed_phase_fails_the_run():
    """A failed phase must fail the run, exactly as in pipeline mode.

    Returning COMPLETED here would mean an agent whose phase raised still looks
    successful to every downstream consumer -- a silent no-verdict.
    """
    contract = _make_autonomous_contract(
        [
            PhaseSpec(name="a"),
            PhaseSpec(name="b", depends_on=["a"]),
        ]
    )
    executor = WorkflowExecutor(PassthroughAgent(contract))

    ran: list[str] = []

    async def boom(task, phase_result, prior):
        ran.append(phase_result.phase_name)
        raise RuntimeError("handler exploded")

    async def ok(task, phase_result, prior):
        ran.append(phase_result.phase_name)
        return {"x": 1}

    executor.register_handler("a", boom)
    executor.register_handler("b", ok)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.FAILED
    assert result.error is not None and "handler exploded" in result.error
    assert ran == ["a"], "the run should stop at the failure, not press on"


@pytest.mark.asyncio
async def test_autonomous_iteration_cap_with_phases_left_fails():
    """Truncation by ``max_iterations`` is a failure, not a completion.

    The run was cut short with work outstanding; reporting COMPLETED would hide
    that the agent never reached its final phase.
    """
    contract = _make_autonomous_contract(
        [PhaseSpec(name="a"), PhaseSpec(name="b", depends_on=["a"])],
        max_iterations=1,
    )
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def handler(task, phase_result, prior):
        return {"x": 1}

    executor.register_handler("a", handler)
    executor.register_handler("b", handler)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.FAILED
    assert result.error is not None
    assert "not executed: b" in result.error
    assert "1 iteration" in result.error


@pytest.mark.asyncio
async def test_autonomous_agent_directed_stop_still_completes():
    """An agent that deliberately stops early has completed, not failed.

    ``select_next_phase`` returning None is the documented way to end a run --
    it must stay distinguishable from running out of iterations, or the hook
    becomes unusable.
    """
    contract = _make_autonomous_contract(
        [
            PhaseSpec(name="a"),
            PhaseSpec(name="b", depends_on=["a"]),
        ]
    )

    class StopsAfterFirst(PassthroughAgent):
        def select_next_phase(self, available, executed, completed):
            if "a" in executed:
                return None
            return available["a"]

    executor = WorkflowExecutor(StopsAfterFirst(contract))

    async def handler(task, phase_result, prior):
        return {"x": 1}

    executor.register_handler("a", handler)
    executor.register_handler("b", handler)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.COMPLETED
    assert result.output == {"a": {"x": 1}}


@pytest.mark.asyncio
async def test_autonomous_timed_out_phase_fails_the_run():
    """A timeout is a failure too, not just an exception.

    ``TIMED_OUT`` is a separate status from ``FAILED``; checking only the latter
    would let a hung phase pass as success.
    """
    contract = _make_autonomous_contract([PhaseSpec(name="slow", timeout_seconds=0.01)])
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def slow(task, phase_result, prior):
        await asyncio.sleep(1)
        return {}

    executor.register_handler("slow", slow)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.FAILED
    assert result.phases[0].status == PhaseStatus.TIMED_OUT


@pytest.mark.asyncio
async def test_merged_output():
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="a"),
            PhaseSpec(name="b", depends_on=["a"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def handler_a(task, pr, prior):
        return {"key_a": 1}

    async def handler_b(task, pr, prior):
        return {"key_b": 2}

    executor.register_handler("a", handler_a)
    executor.register_handler("b", handler_b)

    result = await executor.run(AgentTask())
    assert result.output["a"]["key_a"] == 1
    assert result.output["b"]["key_b"] == 2


@pytest.mark.asyncio
async def test_parallel_group_with_exception():
    """Parallel phases where one raises an exception should not crash the other."""
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="init"),
            PhaseSpec(name="good", depends_on=["init"], parallel_group=1),
            PhaseSpec(name="bad", depends_on=["init"], parallel_group=1),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def ok_handler(task, phase_result, prior):
        return {"status": "ok"}

    async def fail_handler(task, phase_result, prior):
        raise ValueError("boom")

    executor.register_handler("init", ok_handler)
    executor.register_handler("good", ok_handler)
    executor.register_handler("bad", fail_handler)

    result = await executor.run(AgentTask())
    phase_names = {p.phase_name: p for p in result.phases}
    assert phase_names["good"].status == PhaseStatus.COMPLETED
    assert phase_names["bad"].status == PhaseStatus.FAILED
    assert "boom" in phase_names["bad"].error


@pytest.mark.asyncio
async def test_parallel_group_all_succeed():
    """All phases in a parallel group succeed and feed into the next phase."""
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="a", parallel_group=0),
            PhaseSpec(name="b", parallel_group=0),
            PhaseSpec(name="merge", depends_on=["a", "b"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def handler(task, phase_result, prior):
        return {"from": phase_result.phase_name}

    async def merge_handler(task, phase_result, prior):
        return {"a": prior.get("a"), "b": prior.get("b")}

    executor.register_handler("a", handler)
    executor.register_handler("b", handler)
    executor.register_handler("merge", merge_handler)

    result = await executor.run(AgentTask())
    assert result.status == PhaseStatus.COMPLETED
    assert result.output["merge"]["a"]["from"] == "a"
    assert result.output["merge"]["b"]["from"] == "b"


@pytest.mark.asyncio
async def test_cost_budget_exceeded_pipeline():
    """Pipeline stops when cost budget is exceeded."""
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="step1"),
            PhaseSpec(name="step2", depends_on=["step1"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent, max_cost=0.001)

    async def expensive_handler(task, phase_result, prior):
        phase_result.cost = 0.01
        return {"done": True}

    executor.register_handler("step1", expensive_handler)
    executor.register_handler("step2", expensive_handler)

    result = await executor.run(AgentTask())
    assert result.status == PhaseStatus.FAILED
    assert "Cost budget exceeded" in result.error


@pytest.mark.asyncio
async def test_cost_budget_not_exceeded():
    """Pipeline completes when within cost budget."""
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="step1"),
            PhaseSpec(name="step2", depends_on=["step1"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent, max_cost=1.0)

    async def cheap_handler(task, phase_result, prior):
        phase_result.cost = 0.001
        return {"done": True}

    executor.register_handler("step1", cheap_handler)
    executor.register_handler("step2", cheap_handler)

    result = await executor.run(AgentTask())
    assert result.status == PhaseStatus.COMPLETED


@pytest.mark.asyncio
async def test_cost_budget_exceeded_autonomous():
    """Autonomous mode stops when cost budget is exceeded."""
    contract = _make_autonomous_contract(
        [
            PhaseSpec(name="phase_0"),
            PhaseSpec(name="phase_1", depends_on=["phase_0"]),
            PhaseSpec(name="phase_2", depends_on=["phase_1"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent, max_cost=0.005)

    async def expensive_handler(task, phase_result, prior):
        phase_result.cost = 0.01
        return {"done": True}

    for name in ["phase_0", "phase_1", "phase_2"]:
        executor.register_handler(name, expensive_handler)

    result = await executor.run(AgentTask())
    assert result.status == PhaseStatus.FAILED
    assert "Cost budget exceeded" in result.error


def test_validate_handlers_all_registered():
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="a"),
            PhaseSpec(name="b", depends_on=["a"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def handler(task, phase_result, prior):
        return {}

    executor.register_handler("a", handler)
    executor.register_handler("b", handler)

    assert executor.validate_handlers() == []


def test_validate_handlers_missing():
    contract = _make_pipeline_contract(
        [
            PhaseSpec(name="a"),
            PhaseSpec(name="b", depends_on=["a"]),
            PhaseSpec(name="c", depends_on=["b"]),
        ]
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def handler(task, phase_result, prior):
        return {}

    executor.register_handler("a", handler)

    missing = executor.validate_handlers()
    assert "b" in missing
    assert "c" in missing
    assert "a" not in missing
