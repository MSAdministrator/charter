"""Multi-factor confidence scoring.

Provides a weighted-average confidence calculation over multiple signal
dimensions, maps raw scores to discrete levels, and checks whether a
score warrants human review.
"""

from __future__ import annotations

import math

from .models import ConfidenceFactors
from .types import _CONFIDENCE_THRESHOLDS, ConfidenceLevel, clamp_score

#: Retained as a module-level alias for backwards compatibility; the
#: canonical table lives in ``types`` so ``models`` can use it too.
_LEVEL_THRESHOLDS = _CONFIDENCE_THRESHOLDS

_DEFAULT_REVIEW_THRESHOLD = 0.6


def calculate_weighted_confidence(factors: ConfidenceFactors) -> float:
    """Compute a weighted average over all confidence dimensions.

    Each factor value is clamped to [0.0, 1.0], with NaN and infinities counted
    as 0.0.  If total weight is zero (degenerate case), returns 0.0.
    """
    total_weight = 0.0
    weighted_sum = 0.0

    for value, weight in factors.weights:
        clamped = clamp_score(value)
        w = weight if math.isfinite(weight) and weight > 0.0 else 0.0
        weighted_sum += clamped * w
        total_weight += w

    if total_weight == 0.0:
        return 0.0

    return round(weighted_sum / total_weight, 4)


def get_confidence_level(score: float) -> ConfidenceLevel:
    """Map a [0.0, 1.0] confidence score to a discrete level."""
    return ConfidenceLevel.from_score(score)


def check_human_review_threshold(
    score: float,
    threshold: float = _DEFAULT_REVIEW_THRESHOLD,
) -> bool:
    """Return True when the score is low enough to warrant human review.

    A non-finite score always warrants review: it means the scorer is broken,
    not that the result is certain.
    """
    if not math.isfinite(score):
        return True
    return score < threshold
