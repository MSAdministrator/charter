"""Detection rule review with a parallel backtest and ATT&CK mapping.

Runs ``contracts/detection_rule_review.json`` against the mock telemetry in
``mock_server.py`` over MCP stdio.  No model, network or credentials needed::

    uv run python examples/detection_rule_review/run.py encoded_powershell   # real Sigma rule: promote
    uv run python examples/detection_rule_review/run.py scheduled_task       # real Sigma rule: revise
    uv run python examples/detection_rule_review/run.py broad_powershell     # a deliberately broad rule: reject
    uv run python examples/detection_rule_review/run.py okta_mfa_reset       # a real Okta identity rule
    uv run python examples/detection_rule_review/run.py path/to/rule.json    # your own Sigma rule as JSON

The named sample rules are the real SigmaHQ rules vendored under
``examples/data/sigma/`` (plus one ``broad_powershell`` authored to show a
rejection). They are backtested against the real Atomic Red Team / Caldera
command lines in ``examples/data/endpoint_telemetry.json``.

What the framework does here, as opposed to the handlers:

- ``backtest`` and ``map_attack`` share ``parallel_group`` 1 and both depend on
  ``parse``, so the executor runs them concurrently in one wave.
- A low-confidence assessment triggers the contract's ``request_review``
  policy: the run completes but ``needs_review`` is set.
- The final output is checked against the contract's boundaries; the
  ``keyword:promote_as_is`` rule fails the run if the recommendation ever says
  to promote a noisy rule unchanged.

Pass ``--bedrock`` to have a model perform the ``assess`` phase through the
executor's tool loop, with spend recorded and budgeted automatically.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from charter import AgentContract, AgentResult, AgentTask, BaseAgent, EvaluationEngine, WorkflowExecutor
from charter.llm.provider import ToolLLMProvider
from charter.models import PhaseResult
from charter.providers.mcp_client import MCPStdioClient
from charter.tools import ToolCall, ToolRegistry

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _model_json import extract_json

HERE = Path(__file__).resolve().parent
CONTRACT_PATH = HERE.parents[1] / "contracts" / "detection_rule_review.json"
SIGMA_DIR = HERE.parent / "data" / "sigma"
SERVER = HERE / "mock_server.py"

#: Friendly names for the real vendored SigmaHQ rules.
VENDORED_RULES: dict[str, str] = {
    "encoded_powershell": "proc_creation_win_powershell_encode.json",
    "psexec": "proc_creation_win_sysinternals_psexec_execution.json",
    "dcsync": "win_security_account_backdoor_dcsync_rights.json",
    "scheduled_task": "proc_creation_win_schtasks_creation.json",
    "procdump_lsass": "proc_creation_win_sysinternals_procdump_lsass.json",
    "okta_mfa_reset": "okta_mfa_reset_or_deactivated.json",
}

#: A deliberately broad rule, authored (not from SigmaHQ) to show a rejection:
#: it matches PowerShell by image alone, so it fires on routine administration.
SYNTHETIC_RULES: dict[str, dict[str, Any]] = {
    "broad_powershell": {
        "title": "PowerShell execution (broad)",
        "status": "experimental",
        "logsource": {"product": "windows", "category": "process_creation"},
        "detection": {"selection": {"Image|endswith": "\\powershell.exe"}, "condition": "selection"},
        "level": "low",
        "tags": ["attack.execution", "attack.t1059.001"],
    },
}


class RuleReviewAgent(BaseAgent):
    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError("WorkflowExecutor drives the phases")


async def _call(registry: ToolRegistry, name: str, **arguments: Any) -> Any:
    result = await registry.dispatch(ToolCall(id=f"{name}-{time.monotonic_ns()}", name=name, input=arguments))
    if result.is_error:
        raise RuntimeError(f"{name}: {result.content}")
    return json.loads(result.content) if isinstance(result.content, str) else result.content


def _build_handlers(agent: RuleReviewAgent, registry: ToolRegistry) -> dict[str, Any]:
    async def parse(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        return {"parsed": await _call(registry, "parse_rule", rule=task.input_data["rule"])}

    async def backtest(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        rule = task.input_data["rule"]
        results, catalog = await asyncio.gather(
            _call(registry, "backtest_rule", rule=rule, days=30),
            _call(registry, "check_fp_catalog", rule=rule),
        )
        return {"backtest": results, "fp_catalog": catalog}

    async def map_attack(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        ids = prior["parse"]["parsed"]["technique_ids"]
        resolved: list[dict[str, Any]] = []
        unresolved: list[str] = []
        for technique_id in ids:
            try:
                resolved.append(await _call(registry, "lookup_attack_technique", technique_id=technique_id))
            except RuntimeError:
                unresolved.append(technique_id)
        return {"techniques": resolved, "unresolved": unresolved}

    async def assess(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        backtest_result = prior["backtest"]["backtest"]
        catalog = prior["backtest"]["fp_catalog"]
        coverage = prior["map_attack"]

        findings: list[str] = []
        score = 1.0
        hits = backtest_result["hits"]
        benign = backtest_result["benign_hits"]
        confidence = 0.9

        # The backtest's benign hits are the real false-positive signal: the rule
        # fired on telemetry the corpus marks as routine, not malicious.
        if hits == 0:
            fp_risk = "Medium"
            confidence = 0.5
            findings.append(
                "no backtest hits in the telemetry window; false-positive risk could not be estimated from data"
            )
        elif benign >= 2 or benign / hits > 0.5:
            fp_risk = "High"
            score -= 0.5
            samples = ", ".join((s["detail"] or "")[:48] for s in backtest_result["benign_samples"])
            findings.append(f"{benign} of {hits} backtest hits are benign ({samples})")
        elif benign == 1:
            fp_risk = "Medium"
            score -= 0.2
            confidence = 0.6
            findings.append(
                f"1 of {hits} backtest hits is benign: {(backtest_result['benign_samples'][0]['detail'] or '')[:64]}"
            )
        else:
            fp_risk = "Low"

        for finding in catalog["findings"]:
            score -= 0.2
            findings.append(finding["note"])
        if not coverage["techniques"]:
            score -= 0.2
            findings.append("no ATT&CK technique tag resolved")
        for technique_id in coverage["unresolved"]:
            score -= 0.1
            confidence -= 0.3
            findings.append(f"technique {technique_id} did not resolve to the curated ATT&CK set")
        score = round(max(0.0, min(1.0, score)), 2)

        thought = f"score {score}, fp_risk {fp_risk}, findings: {'; '.join(findings) or 'none'}"
        await _call(registry, "think", thoughts=thought)
        agent.record_decision(
            phase,
            decision=f"quality {score}, fp_risk {fp_risk}",
            rationale=thought,
            confidence=round(confidence, 2),
            tools_used=["backtest_rule", "check_fp_catalog", "lookup_attack_technique", "think"],
        )
        return {
            "quality_score": score,
            "fp_risk": fp_risk,
            "attack_techniques": [
                {"id": t["id"], "name": t["name"], "tactic": (t.get("tactics") or [""])[0]}
                for t in coverage["techniques"]
            ],
            "findings": findings,
        }

    async def recommend(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        assessment = prior["assess"]
        catalog = prior["backtest"]["fp_catalog"]
        backtest_result = prior["backtest"]["backtest"]
        title = prior["parse"]["parsed"]["title"]
        edits: list[str] = []
        for finding in catalog["findings"]:
            edits.append(
                f"add a CommandLine condition or a filter to selection '{finding['selection']}' (it matches {finding['image']} by name only)"
            )
        if assessment["fp_risk"] != "Low" and not catalog["findings"] and backtest_result["benign_hits"]:
            samples = ", ".join((s["detail"] or "")[:48] for s in backtest_result["benign_samples"])
            edits.append(f"add a filter for the benign source(s) the backtest flagged: {samples}")
        if assessment["quality_score"] >= 0.8 and assessment["fp_risk"] == "Low":
            recommendation = "promote"
            summary = (
                f"'{title}': promote. Score {assessment['quality_score']}, {assessment['fp_risk']} false-positive risk."
            )
        elif assessment["quality_score"] < 0.4 or assessment["fp_risk"] == "High":
            recommendation = "reject"
            summary = (
                f"'{title}': reject as written ({'; '.join(assessment['findings'])}). "
                f"To revive it: {'; '.join(edits) or 'narrow the selection'}."
            )
        else:
            recommendation = "revise"
            detail = "; ".join(edits) if edits else "Address: " + "; ".join(assessment["findings"])
            summary = f"'{title}': revise before promotion. {detail}"
        return {"recommendation": recommendation, "summary": summary, "suggested_edits": edits}

    return {"parse": parse, "backtest": backtest, "map_attack": map_attack, "assess": assess, "recommend": recommend}


def _model_assess(agent: RuleReviewAgent, contract: AgentContract) -> Any:
    """An ``assess`` handler that lets a model weigh the evidence through the tool loop."""

    async def assess(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        system = (
            f"You are {contract.identity.name}, a {contract.identity.role}.\n{contract.problem.statement}\n"
            "Principles:\n- " + "\n- ".join(contract.identity.guiding_principles) + "\n"
            "Respond with ONLY a JSON object with keys: quality_score (0-1), fp_risk, "
            "attack_techniques (list of {id,name,tactic}), findings (list of str), confidence_score (0-1), rationale.\n"
            f"fp_risk must be EXACTLY one of: {' | '.join(contract.metadata.get('fp_risk_levels', []))}.\n"
            "quality_score is 0-1; reserve >= 0.8 for a specific, low-noise rule you would promote as written, "
            "and < 0.4 for a rule that fires on routine activity."
        )
        evidence = {k: v for k, v in prior.items() if not k.startswith("_")}
        loop = await prior["_tools"](system, "Evidence so far:\n" + json.dumps(evidence, default=str), max_iterations=6)
        assessment = extract_json(loop.text) or {
            "quality_score": 0.0,
            "fp_risk": "Medium",
            "attack_techniques": [],
            "findings": ["the model's output could not be parsed as JSON"],
            "confidence_score": 0.3,
            "rationale": "Unparseable model output; defaulting to a low-confidence, non-promoting assessment.",
        }
        agent.record_decision(
            phase,
            decision=f"quality {assessment.get('quality_score')}, fp_risk {assessment.get('fp_risk')}",
            rationale=str(assessment.get("rationale", "")),
            confidence=float(assessment.get("confidence_score", 0.0)),
            tools_used=[c.name for c in loop.tool_calls],
        )
        return {k: assessment.get(k) for k in ("quality_score", "fp_risk", "attack_techniques", "findings")}

    return assess


async def run(rule: dict[str, Any], *, llm: ToolLLMProvider | None = None, max_cost: float = 0.50) -> AgentResult:
    """Review one rule against the mock telemetry and return the result."""
    contract = AgentContract.model_validate(json.loads(CONTRACT_PATH.read_text()))
    agent = RuleReviewAgent(contract)
    registry = ToolRegistry(contract=contract, require_schema=True)
    executor = WorkflowExecutor(agent, max_cost=max_cost, llm=llm, tools=registry if llm else None)

    async with MCPStdioClient([sys.executable, str(SERVER)], timeout=30) as mcp:
        registry.register_all(mcp.handlers_for(contract.tool_names()))
        missing = registry.validate_against(contract)
        if missing:
            raise RuntimeError(f"mock server does not implement: {missing}")

        handlers = _build_handlers(agent, registry)
        if llm is not None:
            handlers["assess"] = _model_assess(agent, contract)
        for name, handler in handlers.items():
            executor.register_handler(name, handler)

        return await executor.run(AgentTask(input_data={"rule": rule}))


def _report(result: AgentResult, contract: AgentContract) -> dict[str, Any]:
    evaluation = EvaluationEngine().evaluate(result, contract)
    return {
        "status": result.status.value,
        "needs_review": result.needs_review,
        "error": result.error,
        "output": {k: v for k, v in result.flat_output.items() if k not in contract.phase_names()},
        "phases": [{"name": p.phase_name, "status": p.status.value, "confidence": p.confidence} for p in result.phases],
        "decisions": [{"phase": d.phase, "decision": d.decision, "confidence": d.confidence} for d in result.decisions],
        "escalations": [e.message for e in result.escalations],
        "boundary_violations": result.boundary_violations,
        "unverified_boundaries": result.unverified_boundaries,
        "total_cost_usd": result.total_cost,
        "evaluation_passed": evaluation.passed,
    }


def _load_rule(spec: str) -> dict[str, Any]:
    if spec in VENDORED_RULES:
        return json.loads((SIGMA_DIR / VENDORED_RULES[spec]).read_text())
    if spec in SYNTHETIC_RULES:
        return SYNTHETIC_RULES[spec]
    path = Path(spec)
    if not path.is_file():
        names = ", ".join([*VENDORED_RULES, *SYNTHETIC_RULES])
        raise SystemExit(f"{spec!r} is neither a sample rule ({names}) nor a file")
    rule = json.loads(path.read_text())
    if not isinstance(rule, dict):
        raise SystemExit(f"{spec}: a rule must be a JSON object")
    return rule


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review a detection rule with charter.")
    parser.add_argument(
        "rule", nargs="?", default="encoded_powershell", help="a sample rule name or a path to a JSON rule"
    )
    parser.add_argument("--bedrock", action="store_true", help="let a Bedrock model perform the assess phase")
    parser.add_argument("--max-cost", type=float, default=0.50, help="run budget in USD")
    args = parser.parse_args(argv)

    llm: ToolLLMProvider | None = None
    if args.bedrock:
        from charter.llm.bedrock import BedrockLLM

        llm = BedrockLLM()

    result = asyncio.run(run(_load_rule(args.rule), llm=llm, max_cost=args.max_cost))
    contract = AgentContract.model_validate(json.loads(CONTRACT_PATH.read_text()))
    print(json.dumps(_report(result, contract), indent=2, default=str))
    return 0 if result.status.value == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
