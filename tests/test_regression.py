"""Tests for charter.regression -- scenario-based evaluation."""

from __future__ import annotations

import pytest

from charter.models import AgentResult, AgentTask
from charter.regression import RegressionRunner, Scenario
from charter.types import PhaseStatus


def _make_scenario(**kwargs) -> Scenario:
    defaults = {
        "scenario_id": "test-001",
        "name": "Test scenario",
        "input_data": {"message": "hello"},
    }
    defaults.update(kwargs)
    return Scenario(**defaults)


@pytest.mark.asyncio
async def test_scenario_passes():
    async def run_fn(task: AgentTask) -> AgentResult:
        result = AgentResult(task_id=task.task_id, overall_confidence=0.85, status=PhaseStatus.COMPLETED)
        result.output = {"verdict": "safe"}
        result.completed_at = result.started_at
        return result

    scenario = _make_scenario(
        expected_verdict="safe",
        min_confidence=0.7,
        max_confidence=1.0,
    )

    runner = RegressionRunner(run_fn)
    report = await runner.run([scenario])

    assert report.total == 1
    assert report.passed == 1
    assert report.pass_rate == 1.0
    assert report.results[0].passed


@pytest.mark.asyncio
async def test_scenario_fails_confidence():
    async def run_fn(task: AgentTask) -> AgentResult:
        result = AgentResult(task_id=task.task_id, overall_confidence=0.3, status=PhaseStatus.COMPLETED)
        result.output = {"verdict": "safe"}
        result.completed_at = result.started_at
        return result

    scenario = _make_scenario(
        expected_verdict="safe",
        min_confidence=0.7,
        max_confidence=1.0,
    )

    runner = RegressionRunner(run_fn)
    report = await runner.run([scenario])

    assert report.total == 1
    assert report.failed == 1
    assert not report.results[0].passed
    assert not report.results[0].confidence_in_range


@pytest.mark.asyncio
async def test_scenario_fails_verdict():
    async def run_fn(task: AgentTask) -> AgentResult:
        result = AgentResult(task_id=task.task_id, overall_confidence=0.85, status=PhaseStatus.COMPLETED)
        result.output = {"verdict": "malicious"}
        result.completed_at = result.started_at
        return result

    scenario = _make_scenario(expected_verdict="safe")
    runner = RegressionRunner(run_fn)
    report = await runner.run([scenario])

    assert not report.results[0].output_match


@pytest.mark.asyncio
async def test_scenario_execution_error():
    async def run_fn(task: AgentTask) -> AgentResult:
        raise RuntimeError("LLM is down")

    scenario = _make_scenario()
    runner = RegressionRunner(run_fn)
    report = await runner.run([scenario])

    assert report.total == 1
    assert report.results[0].status == PhaseStatus.FAILED
    assert "LLM is down" in report.results[0].execution_error


@pytest.mark.asyncio
async def test_multiple_scenarios_concurrency():
    call_count = 0

    async def run_fn(task: AgentTask) -> AgentResult:
        nonlocal call_count
        call_count += 1
        result = AgentResult(task_id=task.task_id, overall_confidence=0.9, status=PhaseStatus.COMPLETED)
        result.output = {}
        result.completed_at = result.started_at
        return result

    scenarios = [_make_scenario(scenario_id=f"s-{i}") for i in range(5)]
    runner = RegressionRunner(run_fn, concurrency=3)
    report = await runner.run(scenarios)

    assert report.total == 5
    assert call_count == 5


def test_scenario_model():
    s = Scenario(
        scenario_id="test",
        input_data={"key": "value"},
        expected_verdict="malicious",
        min_confidence=0.5,
        tags=["email", "phishing"],
    )
    assert s.scenario_id == "test"
    assert s.expected_verdict == "malicious"
