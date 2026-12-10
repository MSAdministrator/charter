"""Evaluation engine -- structural and heuristic validation of agent results.

Two levels of checking:
  1. Structural: required fields present, types correct, output schema met.
  2. Heuristic:  domain-specific rules registered by concrete agents
     (e.g. "malicious verdict requires >= 2 corroborating signals").

Also defines the DecisionLogger protocol for persisting audit records.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from .contracts import AgentContract
from .models import AgentResult, DecisionRecord
from .types import EvaluationLevel

logger = logging.getLogger(__name__)


class EvaluationCheck(BaseModel):
    """Result of a single validation check."""

    name: str
    passed: bool
    level: EvaluationLevel
    message: str = ""
    severity: str = "error"

    @property
    def is_warning(self) -> bool:
        """True when a failed check is a warning rather than an error."""
        return self.severity == "warning"


class EvaluationResult(BaseModel):
    """Aggregated outcome of all evaluation checks."""

    passed: bool = True
    checks: list[EvaluationCheck] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def add_check(self, check: EvaluationCheck) -> None:
        """Record a check, counting it as an error or a warning when it failed."""
        self.checks.append(check)
        if not check.passed:
            if check.is_warning:
                self.warnings.append(f"[{check.name}] {check.message}")
            else:
                self.passed = False
                self.errors.append(f"[{check.name}] {check.message}")

    @property
    def total_checks(self) -> int:
        """Number of checks run."""
        return len(self.checks)

    @property
    def passed_checks(self) -> int:
        """Number of checks that passed."""
        return sum(1 for c in self.checks if c.passed)


HeuristicFn = Callable[[AgentResult, AgentContract], EvaluationCheck]


@runtime_checkable
class DecisionLogger(Protocol):
    """Persists decision records to structured logs, database, etc."""

    def log_decision(self, record: DecisionRecord) -> None:
        """Persist one decision record."""

    def log_evaluation(self, agent_id: str, result: EvaluationResult) -> None:
        """Persist one evaluation result for an agent."""


class EvaluationEngine:
    """Validates an AgentResult against its contract.

    Structural checks are built-in.  Heuristic checks are pluggable
    via ``register_heuristic()``.
    """

    def __init__(self) -> None:
        """Create an engine with no heuristic checks registered."""
        self._heuristics: list[HeuristicFn] = []

    def register_heuristic(self, fn: HeuristicFn) -> None:
        """Register a heuristic check, run at the ``HEURISTIC`` and ``FULL`` levels."""
        self._heuristics.append(fn)

    def evaluate(
        self,
        result: AgentResult,
        contract: AgentContract,
        level: EvaluationLevel = EvaluationLevel.FULL,
    ) -> EvaluationResult:
        """Check a result against its contract.

        Args:
            result: The run to evaluate.
            contract: The contract the run was meant to satisfy.
            level: Which checks to run.

        Returns:
            The checks run and whether the result passed.
        """
        eval_result = EvaluationResult()

        if level in (EvaluationLevel.STRUCTURAL, EvaluationLevel.FULL):
            self._run_structural_checks(result, contract, eval_result)

        if level in (EvaluationLevel.HEURISTIC, EvaluationLevel.FULL):
            self._run_heuristic_checks(result, contract, eval_result)

        return eval_result

    def _run_structural_checks(
        self,
        result: AgentResult,
        contract: AgentContract,
        eval_result: EvaluationResult,
    ) -> None:
        eval_result.add_check(self._check_required_fields(result, contract))
        eval_result.add_check(self._check_phase_coverage(result, contract))
        eval_result.add_check(self._check_confidence_range(result))
        eval_result.add_check(self._check_output_types(result, contract))

    def _run_heuristic_checks(
        self,
        result: AgentResult,
        contract: AgentContract,
        eval_result: EvaluationResult,
    ) -> None:
        for heuristic in self._heuristics:
            try:
                check = heuristic(result, contract)
                eval_result.add_check(check)
            except Exception as exc:
                eval_result.add_check(
                    EvaluationCheck(
                        name=getattr(heuristic, "__name__", "unknown_heuristic"),
                        passed=False,
                        level=EvaluationLevel.HEURISTIC,
                        message=f"Heuristic raised exception: {exc}",
                    )
                )

    @staticmethod
    def _check_required_fields(result: AgentResult, contract: AgentContract) -> EvaluationCheck:
        output = result.flat_output
        missing: list[str] = []
        for field_spec in contract.output.fields:
            if field_spec.required and field_spec.name not in output:
                missing.append(field_spec.name)

        if missing:
            return EvaluationCheck(
                name="required_fields",
                passed=False,
                level=EvaluationLevel.STRUCTURAL,
                message=f"Missing required output fields: {', '.join(missing)}",
            )
        return EvaluationCheck(
            name="required_fields",
            passed=True,
            level=EvaluationLevel.STRUCTURAL,
            message="All required fields present",
        )

    @staticmethod
    def _check_phase_coverage(result: AgentResult, contract: AgentContract) -> EvaluationCheck:
        expected = {p.name for p in contract.workflow.phases}
        actual = {p.phase_name for p in result.phases}
        missing = expected - actual

        if missing:
            return EvaluationCheck(
                name="phase_coverage",
                passed=False,
                level=EvaluationLevel.STRUCTURAL,
                message=f"Phases not executed: {', '.join(sorted(missing))}",
                severity="warning",
            )
        return EvaluationCheck(
            name="phase_coverage",
            passed=True,
            level=EvaluationLevel.STRUCTURAL,
            message="All contract phases executed",
        )

    @staticmethod
    def _check_confidence_range(result: AgentResult) -> EvaluationCheck:
        if not 0.0 <= result.overall_confidence <= 1.0:
            return EvaluationCheck(
                name="confidence_range",
                passed=False,
                level=EvaluationLevel.STRUCTURAL,
                message=f"Overall confidence {result.overall_confidence} outside [0.0, 1.0]",
            )
        return EvaluationCheck(
            name="confidence_range",
            passed=True,
            level=EvaluationLevel.STRUCTURAL,
            message="Confidence within valid range",
        )

    @staticmethod
    def _check_output_types(result: AgentResult, contract: AgentContract) -> EvaluationCheck:
        """Best-effort type check on output values against declared field types."""
        type_map: dict[str, type] = {
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "list": list,
            "dict": dict,
        }
        output = result.flat_output
        mismatches: list[str] = []
        for field_spec in contract.output.fields:
            if field_spec.name in output:
                expected_type = type_map.get(field_spec.type)
                if expected_type and not isinstance(output[field_spec.name], expected_type):
                    actual = type(output[field_spec.name]).__name__
                    mismatches.append(f"{field_spec.name}: expected {field_spec.type}, got {actual}")

        if mismatches:
            return EvaluationCheck(
                name="output_types",
                passed=False,
                level=EvaluationLevel.STRUCTURAL,
                message=f"Type mismatches: {'; '.join(mismatches)}",
                severity="warning",
            )
        return EvaluationCheck(
            name="output_types",
            passed=True,
            level=EvaluationLevel.STRUCTURAL,
            message="All output types match",
        )


def log_decisions(
    result: AgentResult,
    decision_logger: DecisionLogger,
    eval_result: EvaluationResult | None = None,
) -> None:
    """Convenience: push all decisions and optional evaluation to a logger."""
    for decision in result.decisions:
        decision_logger.log_decision(decision)
    if eval_result:
        decision_logger.log_evaluation(result.agent_id, eval_result)
