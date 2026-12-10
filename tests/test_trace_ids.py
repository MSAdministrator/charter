"""Tests for trace_id threading across models and execution."""

from __future__ import annotations

from uuid import uuid4

import pytest

from charter.base import BaseAgent
from charter.contracts import AgentContract, Identity, PhaseSpec, ProblemFraming, WorkflowSpec
from charter.execution import WorkflowExecutor
from charter.models import AgentResult, AgentTask, DecisionRecord, PhaseResult
from charter.types import WorkflowMode


class TraceAgent(BaseAgent):
    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError


def test_task_has_trace_id():
    task = AgentTask()
    assert task.trace_id
    assert len(task.trace_id) == 32


def test_trace_id_propagates_to_result():
    contract = AgentContract(
        identity=Identity(name="trace-test", role="test"),
        problem=ProblemFraming(statement="Test tracing"),
    )
    agent = TraceAgent(contract)
    task = AgentTask(trace_id="my-trace-123")
    result = agent.create_result(task)
    assert result.trace_id == "my-trace-123"


def test_trace_id_propagates_to_phase():
    contract = AgentContract(
        identity=Identity(name="trace-test", role="test"),
        problem=ProblemFraming(statement="Test tracing"),
    )
    agent = TraceAgent(contract)
    phase = agent.create_phase_result("test_phase", trace_id="my-trace-123")
    assert phase.trace_id == "my-trace-123"


def test_trace_id_propagates_to_decision():
    contract = AgentContract(
        identity=Identity(name="trace-test", role="test"),
        problem=ProblemFraming(statement="Test tracing"),
    )
    agent = TraceAgent(contract)
    phase = agent.create_phase_result("decide", trace_id="trace-abc")
    record = agent.record_decision(
        phase,
        decision="test",
        rationale="reason",
        confidence=0.8,
    )
    assert record.trace_id == "trace-abc"


@pytest.mark.asyncio
async def test_executor_threads_trace_id():
    contract = AgentContract(
        identity=Identity(name="trace-test", role="test"),
        problem=ProblemFraming(statement="Test"),
        workflow=WorkflowSpec(
            mode=WorkflowMode.PIPELINE,
            phases=[PhaseSpec(name="step1")],
        ),
    )
    agent = TraceAgent(contract)
    executor = WorkflowExecutor(agent)

    async def handler(task, phase_result, prior):
        assert phase_result.trace_id == "exec-trace-42"
        return {"ok": True}

    executor.register_handler("step1", handler)
    task = AgentTask(trace_id="exec-trace-42")
    result = await executor.run(task)

    assert result.trace_id == "exec-trace-42"
    assert result.phases[0].trace_id == "exec-trace-42"


def test_decision_deduplication():
    """_aggregate_telemetry should not duplicate decisions on repeated calls."""
    task_id = uuid4()
    result = AgentResult(task_id=task_id, overall_confidence=0.8)

    phase = PhaseResult(phase_name="test")
    record = DecisionRecord(agent_id="a", phase="test", decision="d1", confidence=0.8)
    phase.decisions.append(record)
    result.phases.append(phase)

    result._aggregate_telemetry()
    assert len(result.decisions) == 1

    result._aggregate_telemetry()
    assert len(result.decisions) == 1
