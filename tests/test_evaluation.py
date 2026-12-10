"""Tests for charter.evaluation -- structural + heuristic validation."""

from __future__ import annotations

from uuid import uuid4

from charter.contracts import AgentContract
from charter.evaluation import (
    DecisionLogger,
    EvaluationCheck,
    EvaluationEngine,
    EvaluationResult,
    log_decisions,
)
from charter.models import AgentResult, DecisionRecord, PhaseResult
from charter.types import EvaluationLevel, PhaseStatus


def _make_result(sample_contract, *, include_phases=True, include_output=True) -> AgentResult:
    result = AgentResult(
        task_id=uuid4(),
        agent_id=sample_contract.agent_id,
        overall_confidence=0.85,
    )
    if include_phases:
        for phase_spec in sample_contract.workflow.phases:
            pr = PhaseResult(phase_name=phase_spec.name, status=PhaseStatus.COMPLETED)
            result.phases.append(pr)
    if include_output:
        result.output = {"verdict": "malicious", "confidence": 0.85, "rationale": "SPF fail + new domain"}
    return result


def test_full_evaluation_passes(sample_contract):
    engine = EvaluationEngine()
    result = _make_result(sample_contract)
    eval_result = engine.evaluate(result, sample_contract)

    assert eval_result.passed is True
    assert eval_result.total_checks >= 4
    assert eval_result.passed_checks == eval_result.total_checks


def test_missing_required_fields(sample_contract):
    engine = EvaluationEngine()
    result = _make_result(sample_contract, include_output=False)
    result.output = {"verdict": "malicious"}

    eval_result = engine.evaluate(result, sample_contract, level=EvaluationLevel.STRUCTURAL)
    field_check = next(c for c in eval_result.checks if c.name == "required_fields")
    assert field_check.passed is False
    assert "confidence" in field_check.message


def test_missing_phases(sample_contract):
    engine = EvaluationEngine()
    result = _make_result(sample_contract, include_phases=False)

    eval_result = engine.evaluate(result, sample_contract, level=EvaluationLevel.STRUCTURAL)
    phase_check = next(c for c in eval_result.checks if c.name == "phase_coverage")
    assert phase_check.passed is False


def test_confidence_out_of_range(sample_contract):
    engine = EvaluationEngine()
    result = _make_result(sample_contract)
    result.overall_confidence = 1.5

    eval_result = engine.evaluate(result, sample_contract, level=EvaluationLevel.STRUCTURAL)
    conf_check = next(c for c in eval_result.checks if c.name == "confidence_range")
    assert conf_check.passed is False


def test_type_mismatch_warning(sample_contract):
    engine = EvaluationEngine()
    result = _make_result(sample_contract)
    result.output["confidence"] = "not_a_float"

    eval_result = engine.evaluate(result, sample_contract, level=EvaluationLevel.STRUCTURAL)
    type_check = next(c for c in eval_result.checks if c.name == "output_types")
    assert type_check.passed is False
    assert type_check.is_warning


def test_custom_heuristic(sample_contract):
    engine = EvaluationEngine()

    def require_two_signals(result: AgentResult, contract: AgentContract) -> EvaluationCheck:
        signals = result.output.get("signals", 0)
        return EvaluationCheck(
            name="min_signals",
            passed=signals >= 2,
            level=EvaluationLevel.HEURISTIC,
            message=f"Found {signals} signals, need >= 2",
        )

    engine.register_heuristic(require_two_signals)

    result = _make_result(sample_contract)
    result.output["signals"] = 1

    eval_result = engine.evaluate(result, sample_contract, level=EvaluationLevel.HEURISTIC)
    heuristic_check = next(c for c in eval_result.checks if c.name == "min_signals")
    assert heuristic_check.passed is False


def test_heuristic_exception_handling(sample_contract):
    engine = EvaluationEngine()

    def broken_heuristic(result: AgentResult, contract: AgentContract) -> EvaluationCheck:
        raise ValueError("Unexpected error")

    engine.register_heuristic(broken_heuristic)

    result = _make_result(sample_contract)
    eval_result = engine.evaluate(result, sample_contract, level=EvaluationLevel.HEURISTIC)
    assert eval_result.passed is False
    assert any("exception" in e.lower() for e in eval_result.errors)


def test_evaluation_result_counts():
    er = EvaluationResult()
    er.add_check(EvaluationCheck(name="a", passed=True, level=EvaluationLevel.STRUCTURAL))
    er.add_check(EvaluationCheck(name="b", passed=False, level=EvaluationLevel.STRUCTURAL, message="fail"))
    er.add_check(
        EvaluationCheck(name="c", passed=False, level=EvaluationLevel.HEURISTIC, message="warn", severity="warning")
    )

    assert er.total_checks == 3
    assert er.passed_checks == 1
    assert er.passed is False
    assert len(er.errors) == 1
    assert len(er.warnings) == 1


class FakeDecisionLogger:
    def __init__(self):
        self.decisions: list[DecisionRecord] = []
        self.evaluations: list[tuple[str, EvaluationResult]] = []

    def log_decision(self, record: DecisionRecord) -> None:
        self.decisions.append(record)

    def log_evaluation(self, agent_id: str, result: EvaluationResult) -> None:
        self.evaluations.append((agent_id, result))


def test_decision_logger_protocol():
    logger_impl = FakeDecisionLogger()
    assert isinstance(logger_impl, DecisionLogger)


def test_log_decisions_helper(sample_contract):
    result = _make_result(sample_contract)
    result.decisions = [DecisionRecord(decision="test", rationale="testing")]

    logger_impl = FakeDecisionLogger()
    eval_result = EvaluationResult()
    log_decisions(result, logger_impl, eval_result)

    assert len(logger_impl.decisions) == 1
    assert len(logger_impl.evaluations) == 1
