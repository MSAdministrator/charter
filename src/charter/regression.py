"""Regression runner -- scenario-based evaluation for agent quality gating.

Defines a ``Scenario`` model (input + expected output + confidence range)
and a ``RegressionRunner`` that executes scenarios against an agent,
compares results, and produces a structured report.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from .models import AgentResult, AgentTask
from .types import PhaseStatus

logger = logging.getLogger(__name__)


class Scenario(BaseModel):
    """A single test scenario for regression evaluation."""

    scenario_id: str
    name: str = ""
    description: str = ""
    input_data: dict[str, Any]
    expected_output: dict[str, Any] = Field(default_factory=dict)
    expected_verdict: str | None = None
    min_confidence: float = 0.0
    max_confidence: float = 1.0
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScenarioResult(BaseModel):
    """Outcome of running a single scenario."""

    scenario_id: str
    passed: bool = False
    output_match: bool = False
    confidence_in_range: bool = False
    actual_confidence: float = 0.0
    actual_output: dict[str, Any] = Field(default_factory=dict)
    status: PhaseStatus = PhaseStatus.PENDING
    check_failures: list[str] = Field(default_factory=list)
    execution_error: str | None = None
    duration_seconds: float = 0.0


class RegressionReport(BaseModel):
    """Aggregated regression run report."""

    total: int = 0
    passed: int = 0
    failed: int = 0
    errored: int = 0
    pass_rate: float = 0.0
    results: list[ScenarioResult] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RegressionRunner:
    """Executes a suite of scenarios against an agent and compares results.

    The runner needs a callable that takes an ``AgentTask`` and returns
    an ``AgentResult`` -- typically ``WorkflowExecutor.run`` or
    ``BaseAgent.execute``.

    A single ``WorkflowExecutor`` runs one task at a time, so passing its
    ``run`` with ``concurrency > 1`` is safe but not parallel.  For parallel
    scenarios, pass a function that builds an executor per task.
    """

    def __init__(
        self,
        run_fn: Any,
        *,
        concurrency: int = 1,
    ) -> None:
        """Create a runner.

        Args:
            run_fn: Async callable taking an ``AgentTask`` and returning an
                ``AgentResult``.
            concurrency: Most scenarios run at once.

        Raises:
            ValueError: When ``concurrency`` is below 1.
        """
        if concurrency < 1:
            raise ValueError(f"concurrency must be at least 1, got {concurrency}")
        self._run_fn = run_fn
        self._concurrency = concurrency

    async def run(self, scenarios: list[Scenario]) -> RegressionReport:
        """Run every scenario and report how many passed.

        Args:
            scenarios: The scenarios to run.

        Returns:
            Per-scenario results and the totals.
        """
        report = RegressionReport(total=len(scenarios))
        semaphore = asyncio.Semaphore(self._concurrency)

        async def _run_one(scenario: Scenario) -> ScenarioResult:
            async with semaphore:
                return await self._execute_scenario(scenario)

        tasks = [_run_one(s) for s in scenarios]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for scenario, r in zip(scenarios, results, strict=True):
            if isinstance(r, BaseException):
                report.errored += 1
                report.results.append(
                    ScenarioResult(
                        scenario_id=scenario.scenario_id,
                        passed=False,
                        execution_error=str(r),
                        status=PhaseStatus.FAILED,
                    )
                )
                continue
            sr: ScenarioResult = r
            report.results.append(sr)
            if sr.passed:
                report.passed += 1
            elif sr.execution_error:
                report.errored += 1
            else:
                report.failed += 1

        report.completed_at = datetime.now(UTC)
        report.pass_rate = report.passed / report.total if report.total > 0 else 0.0
        return report

    async def _execute_scenario(self, scenario: Scenario) -> ScenarioResult:
        import time

        task = AgentTask(
            input_data=scenario.input_data,
            metadata={"scenario_id": scenario.scenario_id},
        )

        start = time.monotonic()
        try:
            result: AgentResult = await self._run_fn(task)
        except Exception as exc:
            return ScenarioResult(
                scenario_id=scenario.scenario_id,
                passed=False,
                execution_error=f"Execution failed: {exc}",
                status=PhaseStatus.FAILED,
                duration_seconds=time.monotonic() - start,
            )

        elapsed = time.monotonic() - start
        sr = ScenarioResult(
            scenario_id=scenario.scenario_id,
            actual_confidence=result.overall_confidence,
            actual_output=result.output,
            status=result.status,
            duration_seconds=elapsed,
        )

        sr.confidence_in_range = scenario.min_confidence <= result.overall_confidence <= scenario.max_confidence

        sr.output_match = self._compare_output(scenario, result)

        sr.passed = sr.output_match and sr.confidence_in_range and result.status == PhaseStatus.COMPLETED

        if not sr.confidence_in_range:
            sr.check_failures.append(
                f"Confidence {result.overall_confidence:.3f} outside "
                f"[{scenario.min_confidence}, {scenario.max_confidence}]"
            )
        if not sr.output_match:
            sr.check_failures.append("Output does not match expected")

        return sr

    @staticmethod
    def _compare_output(scenario: Scenario, result: AgentResult) -> bool:
        flat = result.flat_output

        if scenario.expected_verdict is not None:
            actual_verdict = flat.get("verdict", "")
            if str(actual_verdict).lower() != scenario.expected_verdict.lower():
                return False

        return all(flat.get(key) == expected for key, expected in scenario.expected_output.items())
