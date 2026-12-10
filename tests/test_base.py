"""Tests for charter.base -- abstract agent, boundaries, escalation."""

from __future__ import annotations

import pytest

from charter.base import BaseAgent
from charter.models import AgentResult, AgentTask, ConfidenceFactors
from charter.types import EscalationAction, PhaseStatus


class StubAgent(BaseAgent):
    """Minimal concrete agent for testing the base class."""

    async def execute(self, task: AgentTask) -> AgentResult:
        result = self.create_result(task)
        phase = self.create_phase_result("stub_phase")
        phase.mark_started()

        factors = ConfidenceFactors(
            signal_strength=0.8,
            corroboration=0.7,
            data_completeness=0.9,
            historical_accuracy=0.6,
            boundary_compliance=1.0,
        )
        score, level = self.calculate_confidence(factors)

        self.record_decision(
            phase,
            decision="test_decision",
            rationale="test_rationale",
            confidence=score,
            factors=factors,
        )
        phase.mark_completed({"decision": "test_decision"})
        phase.confidence = score

        result.phases.append(phase)
        result.overall_confidence = score
        result.confidence_level = level
        result.mark_completed({"verdict": "test"})
        return result


@pytest.fixture
def stub_agent(sample_contract) -> StubAgent:
    return StubAgent(sample_contract)


def test_agent_id(stub_agent):
    assert stub_agent.agent_id == "test-agent@0.1.0"


@pytest.mark.asyncio
async def test_execute(stub_agent, sample_task):
    result = await stub_agent.execute(sample_task)
    assert result.status == PhaseStatus.COMPLETED
    assert result.overall_confidence > 0.0
    assert len(result.phases) == 1
    assert result.phases[0].phase_name == "stub_phase"


@pytest.mark.asyncio
async def test_decision_recording(stub_agent, sample_task):
    result = await stub_agent.execute(sample_task)
    assert len(result.decisions) >= 1
    decision = result.decisions[0]
    assert decision.decision == "test_decision"
    assert decision.agent_id == "test-agent@0.1.0"


def test_check_boundaries(stub_agent):
    output = {"some_key": "value"}
    violations = stub_agent.check_boundaries(output)
    assert isinstance(violations, list)


def test_should_escalate_low(stub_agent):
    assert stub_agent.should_escalate(0.3) is True


def test_should_escalate_high(stub_agent):
    assert stub_agent.should_escalate(0.9) is False


def test_apply_escalation(stub_agent, sample_task):
    result = stub_agent.create_result(sample_task)
    record = stub_agent.apply_escalation(result, "decide", 0.3)

    assert len(result.escalations) == 1
    assert record.action_taken == EscalationAction.REQUEST_REVIEW
    assert record.phase == "decide"
    assert record.confidence == 0.3


def test_create_result(stub_agent, sample_task):
    result = stub_agent.create_result(sample_task)
    assert result.task_id == sample_task.task_id
    assert result.agent_id == "test-agent@0.1.0"
    assert result.status == PhaseStatus.RUNNING


def test_create_phase_result(stub_agent):
    pr = stub_agent.create_phase_result("test_phase")
    assert pr.phase_name == "test_phase"
    assert pr.status == PhaseStatus.PENDING
