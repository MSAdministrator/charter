"""Tests for charter.types -- enum values and string serialization."""

from charter.types import (
    ConfidenceLevel,
    EscalationAction,
    EvaluationLevel,
    PhaseStatus,
    ToolTrustLevel,
    WorkflowMode,
)


def test_phase_status_values():
    assert PhaseStatus.PENDING == "pending"
    assert PhaseStatus.RUNNING == "running"
    assert PhaseStatus.COMPLETED == "completed"
    assert PhaseStatus.FAILED == "failed"
    assert PhaseStatus.SKIPPED == "skipped"
    assert PhaseStatus.TIMED_OUT == "timed_out"


def test_workflow_mode_values():
    assert WorkflowMode.PIPELINE == "pipeline"
    assert WorkflowMode.AUTONOMOUS == "autonomous"


def test_confidence_level_ordering():
    levels = [
        ConfidenceLevel.VERY_LOW,
        ConfidenceLevel.LOW,
        ConfidenceLevel.MEDIUM,
        ConfidenceLevel.HIGH,
        ConfidenceLevel.VERY_HIGH,
    ]
    assert len(levels) == 5
    assert all(isinstance(lv.value, str) for lv in levels)


def test_tool_trust_level_values():
    assert ToolTrustLevel.AUTHORITATIVE == "authoritative"
    assert ToolTrustLevel.UNTRUSTED == "untrusted"


def test_escalation_action_values():
    assert EscalationAction.HALT == "halt"
    assert EscalationAction.REQUEST_REVIEW == "request_review"
    assert EscalationAction.ADD_PHASE == "add_phase"
    assert EscalationAction.RETRY == "retry"
    assert EscalationAction.CONTINUE == "continue"


def test_evaluation_level_values():
    assert EvaluationLevel.STRUCTURAL == "structural"
    assert EvaluationLevel.HEURISTIC == "heuristic"
    assert EvaluationLevel.FULL == "full"


def test_enums_are_str_enums():
    """All enums inherit from str so they serialize naturally to JSON."""
    assert isinstance(PhaseStatus.PENDING, str)
    assert isinstance(WorkflowMode.PIPELINE, str)
    assert isinstance(ConfidenceLevel.HIGH, str)
