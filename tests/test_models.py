"""Tests for charter.models -- runtime data types."""

from charter.models import (
    AgentResult,
    AgentTask,
    DecisionRecord,
    EscalationRecord,
    PhaseResult,
)
from charter.types import ConfidenceLevel, EscalationAction, PhaseStatus


def test_agent_task_defaults():
    task = AgentTask()
    assert task.task_id is not None
    assert task.input_data == {}
    assert task.timeout_seconds == 300.0


def test_agent_task_elapsed():
    task = AgentTask()
    assert task.elapsed_since_creation() >= 0.0


def test_confidence_factors_weights(high_confidence_factors):
    weights = high_confidence_factors.weights
    assert len(weights) == 5
    total_weight = sum(w for _, w in weights)
    assert abs(total_weight - 1.0) < 0.01


def test_decision_record_correction():
    record = DecisionRecord(decision="malicious", rationale="SPF fail + new domain")
    assert not record.was_corrected

    record.correction = "benign"
    record.correction_rationale = "Known internal relay"
    assert record.was_corrected


def test_phase_result_lifecycle():
    pr = PhaseResult(phase_name="enrich")
    assert pr.status == PhaseStatus.PENDING
    assert pr.duration_seconds is None

    pr.mark_started()
    assert pr.status == PhaseStatus.RUNNING
    assert pr.started_at is not None

    pr.mark_completed({"signals": 3})
    assert pr.status == PhaseStatus.COMPLETED
    assert pr.output["signals"] == 3
    assert pr.duration_seconds is not None
    assert pr.duration_seconds >= 0.0


def test_phase_result_failure():
    pr = PhaseResult(phase_name="decide")
    pr.mark_started()
    pr.mark_failed("LLM timeout")
    assert pr.status == PhaseStatus.FAILED
    assert pr.error == "LLM timeout"


def test_phase_result_timeout():
    pr = PhaseResult(phase_name="slow")
    pr.mark_started()
    pr.mark_timed_out()
    assert pr.status == PhaseStatus.TIMED_OUT
    assert "exceeded timeout" in pr.error


def test_agent_result_lifecycle(sample_task):
    result = AgentResult(task_id=sample_task.task_id, agent_id="test@1.0")

    phase = PhaseResult(phase_name="observe", tokens_in=100, tokens_out=50, cost=0.001)
    phase.mark_started()
    phase.mark_completed({"found": True})
    result.phases.append(phase)

    result.mark_completed({"verdict": "malicious"})
    assert result.status == PhaseStatus.COMPLETED
    assert result.total_tokens_in == 100
    assert result.total_tokens_out == 50
    assert result.total_cost == 0.001
    assert result.duration_seconds is not None


def test_agent_result_failure(sample_task):
    result = AgentResult(task_id=sample_task.task_id)
    result.mark_failed("Critical error")
    assert result.status == PhaseStatus.FAILED
    assert result.error == "Critical error"


def test_escalation_record():
    record = EscalationRecord(
        phase="decide",
        confidence=0.35,
        confidence_level=ConfidenceLevel.LOW,
        action_taken=EscalationAction.REQUEST_REVIEW,
        message="Low confidence on verdict",
    )
    assert record.phase == "decide"
    assert record.confidence == 0.35


def test_agent_result_serialization(sample_task):
    result = AgentResult(task_id=sample_task.task_id, agent_id="test@1.0")
    data = result.model_dump(mode="json")
    restored = AgentResult.model_validate(data)
    assert restored.task_id == result.task_id
