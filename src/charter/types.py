"""Shared enums and constants for the Charter agent framework.

All symbolic values used across contracts, models, and execution
are defined here to prevent stringly-typed coupling.
"""

from __future__ import annotations

import math
from enum import StrEnum


class PhaseStatus(StrEnum):
    """Lifecycle state of a workflow phase."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    TIMED_OUT = "timed_out"
    #: A run stopped by an escalation policy whose action is ``HALT``.
    ESCALATED = "escalated"


class WorkflowMode(StrEnum):
    """How phases are orchestrated within an agent run."""

    PIPELINE = "pipeline"
    AUTONOMOUS = "autonomous"


class ConfidenceLevel(StrEnum):
    """Discretized confidence band for human-readable reporting."""

    VERY_HIGH = "very_high"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    VERY_LOW = "very_low"

    @classmethod
    def from_score(cls, score: float) -> ConfidenceLevel:
        """Map a [0.0, 1.0] confidence score to a discrete level.

        Lives here rather than in ``confidence`` so that ``models`` can map
        scores to levels without importing ``confidence`` (which imports
        ``models``).  ``confidence.get_confidence_level`` delegates here.
        """
        clamped = clamp_score(score)
        for threshold, level in _CONFIDENCE_THRESHOLDS:
            if clamped >= threshold:
                return level
        return cls.VERY_LOW


def clamp_score(value: float) -> float:
    """Clamp a confidence value to [0.0, 1.0], mapping NaN and infinities to 0.0.

    ``min(1.0, nan)`` is ``1.0``, so a plain clamp turns a broken scorer's NaN
    into maximum confidence.  Treating any non-finite value as no confidence
    means it escalates instead.
    """
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


_CONFIDENCE_THRESHOLDS: list[tuple[float, ConfidenceLevel]] = [
    (0.90, ConfidenceLevel.VERY_HIGH),
    (0.75, ConfidenceLevel.HIGH),
    (0.55, ConfidenceLevel.MEDIUM),
    (0.35, ConfidenceLevel.LOW),
    (0.00, ConfidenceLevel.VERY_LOW),
]


class ToolTrustLevel(StrEnum):
    """How much the framework trusts a tool's output without verification."""

    AUTHORITATIVE = "authoritative"
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    UNTRUSTED = "untrusted"


class EscalationAction(StrEnum):
    """What to do when confidence falls below threshold."""

    HALT = "halt"
    REQUEST_REVIEW = "request_review"
    ADD_PHASE = "add_phase"
    RETRY = "retry"
    CONTINUE = "continue"


class EvaluationLevel(StrEnum):
    """Depth of evaluation to apply to an agent result."""

    STRUCTURAL = "structural"
    HEURISTIC = "heuristic"
    FULL = "full"
