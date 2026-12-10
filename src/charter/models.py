"""Runtime data types for the Charter agent framework.

These models carry mutable, per-run state -- tasks flowing in, results
flowing out, per-phase telemetry, and decision audit records.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from .types import ConfidenceLevel, EscalationAction, PhaseStatus


@runtime_checkable
class _Telemetry(Protocol):
    """Structural type for anything carrying LLM call telemetry.

    Declared structurally so ``models`` never imports ``llm.provider``
    (which would create a cycle).  ``LLMResponse`` satisfies it.
    """

    tokens_in: int
    tokens_out: int
    cost: float


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_id() -> UUID:
    return uuid4()


class AgentTask(BaseModel):
    """Inbound work item for an agent."""

    task_id: UUID = Field(default_factory=_new_id)
    trace_id: str = Field(default_factory=lambda: uuid4().hex)
    agent_id: str = ""
    input_data: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)
    timeout_seconds: float = 300.0
    priority: int = 0

    def elapsed_since_creation(self) -> float:
        """Seconds since the task was created."""
        return (_utcnow() - self.created_at).total_seconds()


class ConfidenceFactors(BaseModel):
    """Multi-dimensional confidence breakdown.

    Each factor is [0.0, 1.0] and carries a weight for the weighted average.
    """

    signal_strength: float = 0.0
    signal_weight: float = 0.3
    corroboration: float = 0.0
    corroboration_weight: float = 0.25
    data_completeness: float = 0.0
    completeness_weight: float = 0.2
    historical_accuracy: float = 0.0
    historical_weight: float = 0.15
    boundary_compliance: float = 0.0
    boundary_weight: float = 0.1

    @property
    def weights(self) -> list[tuple[float, float]]:
        """Each factor paired with its weight."""
        return [
            (self.signal_strength, self.signal_weight),
            (self.corroboration, self.corroboration_weight),
            (self.data_completeness, self.completeness_weight),
            (self.historical_accuracy, self.historical_weight),
            (self.boundary_compliance, self.boundary_weight),
        ]


class DecisionRecord(BaseModel):
    """Audit trail for a single decision point.

    Captures what was decided, why, and -- after human review -- what should
    have been decided.  These records feed the learning loop.
    """

    record_id: UUID = Field(default_factory=_new_id)
    agent_id: str = ""
    task_id: UUID | None = None
    trace_id: str = ""
    phase: str = ""
    timestamp: datetime = Field(default_factory=_utcnow)

    decision: str = ""
    rationale: str = ""
    confidence: float = 0.0
    confidence_factors: ConfidenceFactors = Field(default_factory=ConfidenceFactors)
    tools_used: list[str] = Field(default_factory=list)
    context_refs: list[str] = Field(default_factory=list)

    correction: str | None = None
    correction_rationale: str | None = None
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None

    @property
    def was_corrected(self) -> bool:
        """True when a reviewer corrected the decision."""
        return self.correction is not None


class PhaseResult(BaseModel):
    """Outcome of a single workflow phase."""

    phase_name: str
    trace_id: str = ""
    status: PhaseStatus = PhaseStatus.PENDING
    started_at: datetime | None = None
    completed_at: datetime | None = None
    output: dict[str, Any] = Field(default_factory=dict)
    decisions: list[DecisionRecord] = Field(default_factory=list)
    confidence: float = 0.0
    confidence_factors: ConfidenceFactors | None = None
    error: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    retry_count: int = 0

    @property
    def duration_seconds(self) -> float | None:
        """Seconds the phase ran, once it has finished."""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None

    def mark_started(self) -> None:
        """Mark the phase as running."""
        self.status = PhaseStatus.RUNNING
        self.started_at = _utcnow()

    def mark_completed(self, output: dict[str, Any] | None = None) -> None:
        """Mark the phase completed, keeping its output."""
        self.status = PhaseStatus.COMPLETED
        self.completed_at = _utcnow()
        if output:
            self.output = output

    def mark_failed(self, error: str) -> None:
        """Mark the phase failed with an error."""
        self.status = PhaseStatus.FAILED
        self.completed_at = _utcnow()
        self.error = error

    def mark_timed_out(self) -> None:
        """Mark the phase as having exceeded its timeout."""
        self.status = PhaseStatus.TIMED_OUT
        self.completed_at = _utcnow()
        self.error = f"Phase '{self.phase_name}' exceeded timeout"

    def record_llm_response(self, response: _Telemetry) -> None:
        """Accumulate token and cost telemetry from an LLM call.

        Additive, so a phase that makes several calls sums them.  This is the
        bridge that makes ``max_cost`` enforceable: without it nothing
        populates ``cost`` and the framework reports zero spend.
        """
        self.tokens_in += response.tokens_in
        self.tokens_out += response.tokens_out
        self.cost += response.cost

    def reset_for_retry(self) -> None:
        """Clear a failed attempt's outcome before the phase is retried.

        Token and cost totals are kept: the failed attempt's spend is real and
        still counts against the budget.  Everything that describes the
        attempt's *result* -- output, decisions, confidence, error -- is cleared.
        """
        self.status = PhaseStatus.RUNNING
        self.output = {}
        self.decisions = []
        self.confidence = 0.0
        self.confidence_factors = None
        self.error = None
        self.completed_at = None

    def derive_confidence(self) -> float:
        """Set ``confidence`` to the mean confidence of recorded decisions.

        Returns the derived score.  A phase with no decisions is left alone,
        so an explicit handler assignment is never clobbered.
        """
        scores = [d.confidence for d in self.decisions]
        if not scores:
            return self.confidence
        self.confidence = round(sum(scores) / len(scores), 4)
        return self.confidence


class EscalationRecord(BaseModel):
    """When and why the agent escalated."""

    phase: str
    confidence: float
    confidence_level: ConfidenceLevel
    action_taken: EscalationAction
    message: str = ""
    timestamp: datetime = Field(default_factory=_utcnow)


class AgentResult(BaseModel):
    """Complete output from an agent run."""

    task_id: UUID
    trace_id: str = ""
    agent_id: str = ""
    status: PhaseStatus = PhaseStatus.PENDING
    started_at: datetime = Field(default_factory=_utcnow)
    completed_at: datetime | None = None
    output: dict[str, Any] = Field(default_factory=dict)
    phases: list[PhaseResult] = Field(default_factory=list)
    decisions: list[DecisionRecord] = Field(default_factory=list)
    escalations: list[EscalationRecord] = Field(default_factory=list)
    overall_confidence: float = 0.0
    confidence_level: ConfidenceLevel = ConfidenceLevel.VERY_LOW
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost: float = 0.0
    error: str | None = None
    #: Set when an escalation policy asked for review without halting the run,
    #: or when a boundary rule could not be verified.
    needs_review: bool = False
    #: Boundary rules the final output was checked against and violated.
    boundary_violations: list[str] = Field(default_factory=list)
    #: Boundary rules no evaluator could check; they need a human.
    unverified_boundaries: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_seconds(self) -> float | None:
        """Seconds the run took, once it has finished."""
        if self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None

    @property
    def flat_output(self) -> dict[str, Any]:
        """Output with per-phase nesting flattened one level.

        ``WorkflowExecutor`` nests each phase's output under its phase name,
        which is useful for tracing but hides the fields a contract declares
        in ``OutputSpec``.  This exposes both views: nested keys are kept, and
        each phase's dict output is merged over the top level so declared
        fields are reachable.  Later phases win, matching the intuition that
        the final phase produces the agent's answer.

        Consumers that validate against ``contract.output.fields``
        (``EvaluationEngine``, ``RegressionRunner``) read this rather than
        ``output``.  Degrades to ``output`` when nothing is nested.
        """
        flat: dict[str, Any] = dict(self.output)
        for value in self.output.values():
            if isinstance(value, dict):
                flat.update(value)
        return flat

    def mark_completed(self, output: dict[str, Any] | None = None) -> None:
        """Mark the run completed and roll up its telemetry."""
        self.status = PhaseStatus.COMPLETED
        self.completed_at = _utcnow()
        if output:
            self.output = output
        self._aggregate_telemetry()

    def mark_failed(self, error: str) -> None:
        """Mark the run failed and roll up its telemetry."""
        self.status = PhaseStatus.FAILED
        self.completed_at = _utcnow()
        self.error = error
        self._aggregate_telemetry()

    def mark_escalated(self, reason: str) -> None:
        """Stop the run because an escalation policy's action is ``HALT``."""
        self.status = PhaseStatus.ESCALATED
        self.completed_at = _utcnow()
        self.error = reason
        self.needs_review = True
        self._aggregate_telemetry()

    def _aggregate_telemetry(self) -> None:
        self.total_tokens_in = sum(p.tokens_in for p in self.phases)
        self.total_tokens_out = sum(p.tokens_out for p in self.phases)
        self.total_cost = sum(p.cost for p in self.phases)
        seen_ids = {d.record_id for d in self.decisions}
        for phase in self.phases:
            for d in phase.decisions:
                if d.record_id not in seen_ids:
                    self.decisions.append(d)
                    seen_ids.add(d.record_id)
        self._aggregate_confidence()

    def _aggregate_confidence(self) -> None:
        """Roll per-phase confidence up into the result.

        Averages the confidence of completed phases that actually reported a
        score.  A caller who assigned ``overall_confidence`` explicitly keeps
        it -- this only fills the otherwise-permanent 0.0 default.
        """
        if self.overall_confidence:
            return
        scores = [p.confidence for p in self.phases if p.status == PhaseStatus.COMPLETED and p.confidence > 0.0]
        if not scores:
            return
        self.overall_confidence = round(sum(scores) / len(scores), 4)
        self.confidence_level = ConfidenceLevel.from_score(self.overall_confidence)
