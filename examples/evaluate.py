"""Evaluate the example agents with charter's own RegressionRunner.

This is how you measure a contract agent's quality with charter: write gold
``Scenario`` objects, run them through ``RegressionRunner``, and read the pass
rate. It also computes calibration -- whether the agent's numeric confidence
tracks whether it was right -- with ``brier_score`` and
``expected_calibration_error``.

    uv run python examples/evaluate.py

The example handlers are deterministic, so accuracy here is 1.0 by construction;
the point is the machinery. Calibration is only meaningful once outcomes vary,
which happens with a real model (run the examples with ``--bedrock``); the
metrics below are computed the same way either path.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from charter.models import AgentResult, AgentTask
from charter.regression import RegressionReport, RegressionRunner, Scenario

EXAMPLES = Path(__file__).resolve().parent


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"examples.{name}.run", EXAMPLES / name / "run.py")
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load example {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Calibration metrics (reusable for model runs)
# ---------------------------------------------------------------------------


def brier_score(predictions: list[tuple[float, bool]]) -> float:
    """Mean squared error between a predicted probability and the outcome.

    ``predictions`` pairs each run's confidence (0-1) with whether it was
    correct. Lower is better; 0 is perfect.
    """
    if not predictions:
        return 0.0
    return sum((p - (1.0 if correct else 0.0)) ** 2 for p, correct in predictions) / len(predictions)


def expected_calibration_error(predictions: list[tuple[float, bool]], *, bins: int = 10) -> float:
    """Gap between confidence and accuracy, averaged over probability bins.

    0 means that among runs it called ``p`` confident, a fraction ``p`` were
    actually correct. Lower is better.
    """
    if not predictions:
        return 0.0
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for prob, correct in predictions:
        idx = min(bins - 1, max(0, int(prob * bins)))
        buckets[idx].append((prob, correct))
    total = len(predictions)
    error = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        accuracy = sum(1 for _, c in bucket if c) / len(bucket)
        error += (len(bucket) / total) * abs(avg_conf - accuracy)
    return error


# ---------------------------------------------------------------------------
# Scenario suites (gold labels), one per runnable example
# ---------------------------------------------------------------------------


def alert_triage_suite(llm: Any = None, max_cost: float = 0.50) -> tuple[Any, list[Scenario]]:
    mod = _load("alert_triage")

    async def run_fn(task: AgentTask) -> AgentResult:
        return await mod.run(
            task.input_data["alert_id"], approve=task.input_data.get("approve"), llm=llm, max_cost=max_cost
        )

    scenarios = [
        Scenario(
            scenario_id="intrusion",
            input_data={"alert_id": "ALR-1001", "approve": True},
            expected_verdict="True Positive",
            min_confidence=0.83,
            max_confidence=0.95,
        ),
        Scenario(
            scenario_id="benign-change",
            input_data={"alert_id": "ALR-1002", "approve": False},
            expected_verdict="Benign True Positive",
            min_confidence=0.80,
            max_confidence=0.90,
        ),
    ]
    return run_fn, scenarios


def account_takeover_suite(llm: Any = None, max_cost: float = 0.50) -> tuple[Any, list[Scenario]]:
    mod = _load("account_takeover")

    async def run_fn(task: AgentTask) -> AgentResult:
        return await mod.run(
            task.input_data["login"], approve=task.input_data.get("approve"), llm=llm, max_cost=max_cost
        )

    scenarios = [
        Scenario(
            scenario_id="takeover",
            input_data={"login": "alice@example.com", "approve": True},
            expected_verdict="Account Takeover",
            min_confidence=0.85,
            max_confidence=0.95,
        ),
        Scenario(
            scenario_id="travel",
            input_data={"login": "carol@example.com", "approve": False},
            expected_verdict="Benign",
            min_confidence=0.75,
            max_confidence=0.85,
        ),
    ]
    return run_fn, scenarios


def rule_review_suite(llm: Any = None, max_cost: float = 0.50) -> tuple[Any, list[Scenario]]:
    mod = _load("detection_rule_review")

    async def run_fn(task: AgentTask) -> AgentResult:
        return await mod.run(mod._load_rule(task.input_data["rule_name"]), llm=llm, max_cost=max_cost)

    scenarios = [
        Scenario(
            scenario_id="encoded-powershell",
            input_data={"rule_name": "encoded_powershell"},
            expected_output={"recommendation": "promote", "fp_risk": "Low"},
            min_confidence=0.85,
            max_confidence=0.95,
        ),
        Scenario(
            scenario_id="broad-powershell",
            input_data={"rule_name": "broad_powershell"},
            expected_output={"recommendation": "reject", "fp_risk": "High"},
            min_confidence=0.85,
            max_confidence=0.95,
        ),
        Scenario(
            scenario_id="okta-mfa-reset",
            input_data={"rule_name": "okta_mfa_reset"},
            expected_output={"recommendation": "promote"},
            min_confidence=0.85,
            max_confidence=0.95,
        ),
    ]
    return run_fn, scenarios


SUITES = {
    "alert_triage": alert_triage_suite,
    "account_takeover": account_takeover_suite,
    "detection_rule_review": rule_review_suite,
}


async def evaluate(
    name: str, llm: Any = None, max_cost: float = 0.50
) -> tuple[RegressionReport, list[tuple[float, bool]]]:
    """Run one example's scenario suite; return the report and calibration pairs.

    Calibration pairs are (confidence, got-the-verdict-right), so they measure
    whether the agent's confidence tracks correctness. In model mode the tuned
    confidence bands widen to [0, 1]: those bands were fitted to the
    deterministic handlers, so keeping them would score a sensible model answer
    as a miss purely on confidence.
    """
    run_fn, scenarios = SUITES[name](llm, max_cost)
    if llm is not None:
        scenarios = [s.model_copy(update={"min_confidence": 0.0, "max_confidence": 1.0}) for s in scenarios]
    report = await RegressionRunner(run_fn).run(scenarios)
    predictions = [(r.actual_confidence, r.output_match) for r in report.results]
    return report, predictions


async def evaluate_all(
    llm: Any = None, max_cost: float = 0.50
) -> dict[str, tuple[RegressionReport, list[tuple[float, bool]]]]:
    return {name: await evaluate(name, llm, max_cost) for name in SUITES}


def _actual_summary(output: dict[str, Any]) -> dict[str, Any]:
    """The decision fields a reader compares against the gold, flattened one level."""
    flat: dict[str, Any] = dict(output)
    for value in output.values():
        if isinstance(value, dict):
            flat.update(value)
    keys = ("verdict", "recommendation", "fp_risk", "quality_score", "containment")
    return {k: flat[k] for k in keys if k in flat}


def _format(results: dict[str, tuple[RegressionReport, list[tuple[float, bool]]]]) -> str:
    # pass_rate is strict (correct verdict AND confidence in band AND COMPLETED);
    # accuracy is lenient (correct verdict, whatever the status or confidence).
    lines = ["example                pass_rate  accuracy  scenarios  brier   ece"]
    all_pairs: list[tuple[float, bool]] = []
    details: list[str] = []
    for name, (report, pairs) in results.items():
        all_pairs.extend(pairs)
        accuracy = sum(1 for _, correct in pairs if correct) / len(pairs) if pairs else 0.0
        lines.append(
            f"{name:22s} {report.pass_rate:>8.0%}  {accuracy:>7.0%}  {report.passed}/{report.total:<8d}  "
            f"{brier_score(pairs):.3f}  {expected_calibration_error(pairs):.3f}"
        )
        for r in report.results:
            if r.passed:
                continue
            why = r.execution_error or "; ".join(r.check_failures) or "verdict did not match"
            got = _actual_summary(r.actual_output)
            suffix = f" | got {got}" if got else ""
            details.append(f"    {name}/{r.scenario_id}: {r.status.value}: {why}{suffix}")
    acc_all = sum(1 for _, c in all_pairs if c) / len(all_pairs) if all_pairs else 0.0
    passed_all = sum(r.passed for r, _ in results.values())
    total_all = sum(r.total for r, _ in results.values())
    lines.append(
        f"{'ALL':22s} {'':>8s}  {acc_all:>7.0%}  {passed_all}/{total_all:<8d}  "
        f"{brier_score(all_pairs):.3f}  {expected_calibration_error(all_pairs):.3f}"
    )
    if details:
        lines.append("\nmisses (scenario: status: why):")
        lines.extend(details)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate the charter example agents with RegressionRunner.")
    parser.add_argument(
        "--bedrock",
        action="store_true",
        help="drive the decisive phase with a real Bedrock model (needs AWS credentials); default is the deterministic handlers",
    )
    parser.add_argument("--max-cost", type=float, default=0.50, help="per-run budget in USD for --bedrock")
    args = parser.parse_args(argv)

    llm = None
    if args.bedrock:
        from charter.llm.bedrock import BedrockLLM

        llm = BedrockLLM()
        print("mode: bedrock (model in the loop) -- gold scenarios may not all pass; read brier/ece for calibration\n")
    else:
        print("mode: deterministic handlers -- accuracy is 1.0 by construction; see --bedrock for a real model\n")

    results = asyncio.run(evaluate_all(llm, args.max_cost))
    print(_format(results))
    # In deterministic mode a miss is a regression (exit 1). In bedrock mode this
    # is a report, so a model that disagrees with the gold label is not an error.
    if args.bedrock:
        return 0
    return 0 if all(report.pass_rate == 1.0 for report, _ in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
