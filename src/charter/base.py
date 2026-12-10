"""Abstract base agent.

Subclasses bring their own LLM client and implement ``execute()``.
The base class provides confidence calculation, boundary checking,
escalation logic, and decision recording -- all driven by the
agent's contract.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from .boundaries import BoundaryEvaluator, RuleBasedBoundaryEvaluator
from .confidence import calculate_weighted_confidence, check_human_review_threshold, get_confidence_level
from .contracts import AgentContract, PhaseSpec
from .models import (
    AgentResult,
    AgentTask,
    ConfidenceFactors,
    DecisionRecord,
    EscalationRecord,
    PhaseResult,
)
from .types import ConfidenceLevel, PhaseStatus

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract foundation for all framework agents.

    Concrete agents override ``execute()`` and optionally
    ``calculate_confidence()`` if they need custom factor logic.
    """

    def __init__(
        self,
        contract: AgentContract,
        *,
        boundary_evaluator: BoundaryEvaluator | None = None,
    ) -> None:
        """Bind the agent to its contract.

        Args:
            contract: The contract that defines the agent.
            boundary_evaluator: Checks output against the contract's boundaries;
                defaults to ``RuleBasedBoundaryEvaluator``.
        """
        self.contract = contract
        self._boundary_evaluator = boundary_evaluator or RuleBasedBoundaryEvaluator()

    @property
    def agent_id(self) -> str:
        """The contract's ``name@version`` identifier."""
        return self.contract.agent_id

    @abstractmethod
    async def execute(self, task: AgentTask) -> AgentResult:
        """Run the agent's workflow and return a result."""
        ...

    def select_next_phase(
        self,
        available: dict[str, PhaseSpec],
        executed: set[str],
        completed: dict[str, Any],
    ) -> PhaseSpec | None:
        """Choose the next phase to run in ``AUTONOMOUS`` mode.

        This is the hook that makes autonomous mode agent-directed: override it
        to pick a phase based on what prior phases produced (``completed``),
        for example asking an LLM to decide, or short-circuiting the remaining
        phases once a verdict is settled.  Return ``None`` to end the run.

        The default implementation returns the first phase whose declared
        dependencies are satisfied, which reproduces contract order.  Only
        phases that are actually runnable should be returned; the executor
        does not re-validate the choice.
        """
        for name, spec in available.items():
            if name in executed:
                continue
            if all(dep in completed for dep in spec.depends_on):
                return spec
        return None

    def calculate_confidence(self, factors: ConfidenceFactors) -> tuple[float, ConfidenceLevel]:
        """Compute overall confidence from multi-dimensional factors.

        Returns (raw_score, discrete_level).
        """
        score = calculate_weighted_confidence(factors)
        level = get_confidence_level(score)
        return score, level

    def check_boundaries(self, output: dict[str, Any]) -> list[str]:
        """Validate output against the contract's boundary rules.

        Returns a list of violation descriptions (empty == all good).
        """
        return self._boundary_evaluator.evaluate(self.contract.boundaries, output)

    async def check_boundaries_async(self, output: dict[str, Any]) -> list[str]:
        """Validate output against the boundary rules without blocking the loop.

        Use this from phase handlers.  An evaluator that offers
        ``evaluate_async`` (``LLMBoundaryEvaluator``) is awaited; a synchronous
        one (``RuleBasedBoundaryEvaluator``) is cheap and called directly.
        """
        evaluate_async = getattr(self._boundary_evaluator, "evaluate_async", None)
        if evaluate_async is not None:
            violations: list[str] = await evaluate_async(self.contract.boundaries, output)
            return violations
        return self._boundary_evaluator.evaluate(self.contract.boundaries, output)

    def should_escalate(self, confidence: float) -> bool:
        """Check whether the current confidence warrants escalation."""
        policy = self.contract.workflow.escalation_policy
        return check_human_review_threshold(confidence, threshold=policy.threshold)

    def apply_escalation(
        self,
        result: AgentResult,
        phase_name: str,
        confidence: float,
    ) -> EscalationRecord:
        """Create and attach an escalation record to the result."""
        policy = self.contract.workflow.escalation_policy
        level = get_confidence_level(confidence)
        message = policy.message_template or (
            f"Agent '{self.agent_id}' escalated during phase '{phase_name}': "
            f"confidence {confidence:.2f} ({level.value}) below threshold {policy.threshold}"
        )
        record = EscalationRecord(
            phase=phase_name,
            confidence=confidence,
            confidence_level=level,
            action_taken=policy.action,
            message=message,
        )
        result.escalations.append(record)
        logger.warning("agent_escalation", extra={"agent_id": self.agent_id, "phase": phase_name, "record": message})
        return record

    def record_decision(
        self,
        phase_result: PhaseResult,
        *,
        decision: str,
        rationale: str,
        confidence: float,
        factors: ConfidenceFactors | None = None,
        tools_used: list[str] | None = None,
        context_refs: list[str] | None = None,
        trace_id: str = "",
    ) -> DecisionRecord:
        """Create a decision record and attach it to the phase."""
        record = DecisionRecord(
            agent_id=self.agent_id,
            phase=phase_result.phase_name,
            trace_id=trace_id or phase_result.trace_id,
            decision=decision,
            rationale=rationale,
            confidence=confidence,
            confidence_factors=factors or ConfidenceFactors(),
            tools_used=tools_used or [],
            context_refs=context_refs or [],
        )
        phase_result.decisions.append(record)
        return record

    def create_result(self, task: AgentTask) -> AgentResult:
        """Initialize an AgentResult bound to a task."""
        return AgentResult(
            task_id=task.task_id,
            trace_id=task.trace_id,
            agent_id=self.agent_id,
            status=PhaseStatus.RUNNING,
        )

    def create_phase_result(self, phase_name: str, *, trace_id: str = "") -> PhaseResult:
        """Initialize a PhaseResult for a named phase."""
        return PhaseResult(phase_name=phase_name, trace_id=trace_id)
