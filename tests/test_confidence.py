"""Tests for charter.confidence -- scoring, levels, and review thresholds."""

from charter.confidence import calculate_weighted_confidence, check_human_review_threshold, get_confidence_level
from charter.models import ConfidenceFactors
from charter.types import ConfidenceLevel


def test_weighted_confidence_high(high_confidence_factors):
    score = calculate_weighted_confidence(high_confidence_factors)
    assert 0.85 < score <= 1.0


def test_weighted_confidence_low(low_confidence_factors):
    score = calculate_weighted_confidence(low_confidence_factors)
    assert 0.0 < score < 0.5


def test_weighted_confidence_zero_weights():
    factors = ConfidenceFactors(
        signal_weight=0.0,
        corroboration_weight=0.0,
        completeness_weight=0.0,
        historical_weight=0.0,
        boundary_weight=0.0,
    )
    assert calculate_weighted_confidence(factors) == 0.0


def test_weighted_confidence_clamping():
    factors = ConfidenceFactors(signal_strength=1.5, corroboration=-0.5)
    score = calculate_weighted_confidence(factors)
    assert 0.0 <= score <= 1.0


def test_level_very_high():
    assert get_confidence_level(0.95) == ConfidenceLevel.VERY_HIGH


def test_level_high():
    assert get_confidence_level(0.80) == ConfidenceLevel.HIGH


def test_level_medium():
    assert get_confidence_level(0.60) == ConfidenceLevel.MEDIUM


def test_level_low():
    assert get_confidence_level(0.40) == ConfidenceLevel.LOW


def test_level_very_low():
    assert get_confidence_level(0.10) == ConfidenceLevel.VERY_LOW


def test_level_boundary_90():
    assert get_confidence_level(0.90) == ConfidenceLevel.VERY_HIGH


def test_level_boundary_zero():
    assert get_confidence_level(0.0) == ConfidenceLevel.VERY_LOW


def test_level_boundary_one():
    assert get_confidence_level(1.0) == ConfidenceLevel.VERY_HIGH


def test_review_needed_below_threshold():
    assert check_human_review_threshold(0.5) is True


def test_review_not_needed_above_threshold():
    assert check_human_review_threshold(0.8) is False


def test_review_custom_threshold():
    assert check_human_review_threshold(0.7, threshold=0.8) is True
    assert check_human_review_threshold(0.9, threshold=0.8) is False
