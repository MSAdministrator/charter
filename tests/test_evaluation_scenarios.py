"""The example agents pass their gold scenario suites, and the calibration maths holds.

This exercises charter's own `RegressionRunner` end to end -- the way a user
would gate an agent's quality -- and unit-tests the calibration helpers in
`examples/evaluate.py` against known values.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_evaluate() -> ModuleType:
    path = ROOT / "examples" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("examples.evaluate", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ev = _load_evaluate()


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------


def test_brier_score_on_known_values():
    # (0.9 right) -> 0.01, (0.8 right) -> 0.04, (0.2 wrong) -> 0.04
    assert ev.brier_score([(0.9, True), (0.8, True), (0.2, False)]) == pytest.approx(0.03)


def test_brier_score_is_zero_for_perfect_predictions():
    assert ev.brier_score([(1.0, True), (0.0, False)]) == 0.0


def test_brier_score_is_one_for_perfectly_wrong_predictions():
    assert ev.brier_score([(1.0, False), (0.0, True)]) == pytest.approx(1.0)


def test_empty_predictions_score_zero():
    assert ev.brier_score([]) == 0.0
    assert ev.expected_calibration_error([]) == 0.0


def test_ece_is_zero_when_confidence_matches_accuracy():
    # Eight runs called 0.5 confident, exactly half correct: perfectly calibrated.
    predictions = [(0.5, i % 2 == 0) for i in range(8)]
    assert ev.expected_calibration_error(predictions, bins=10) == pytest.approx(0.0)


def test_ece_flags_overconfidence():
    # Called 0.95 confident but always wrong: large gap.
    predictions = [(0.95, False) for _ in range(10)]
    assert ev.expected_calibration_error(predictions, bins=10) == pytest.approx(0.95)


# ---------------------------------------------------------------------------
# The example agents pass their gold suites
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(ev.SUITES))
async def test_every_example_passes_its_gold_scenarios(name: str) -> None:
    report, predictions = await ev.evaluate(name)
    assert report.total >= 2
    assert report.pass_rate == 1.0, [
        (r.scenario_id, r.status.value, r.check_failures, r.execution_error) for r in report.results
    ]
    assert len(predictions) == report.total
    # Deterministic handlers get the gold answer, so confidence should be well calibrated.
    assert ev.brier_score(predictions) < 0.1
