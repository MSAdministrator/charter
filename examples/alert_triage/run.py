"""Alert triage with approval-gated containment.

Runs ``contracts/alert_triage.json`` against the mock SOC in ``mock_server.py``
over MCP stdio.  No model, network or credentials are needed::

    uv run python examples/alert_triage/run.py ALR-1001 --approve   # isolates the host
    uv run python examples/alert_triage/run.py ALR-1001 --deny      # halts for a human
    uv run python examples/alert_triage/run.py ALR-1002             # benign: no containment
    uv run python examples/alert_triage/run.py ALR-1003             # critical asset: halts

Without ``--approve`` or ``--deny`` the operator is prompted on a terminal; in a
pipe the call is denied, because an approval gate must fail closed.

What the framework does here, as opposed to the handlers:

- ``ToolRegistry(require_approval_for=["isolate_host"])`` means ``isolate_host``
  cannot run without the approval callback returning exactly ``True``.
- The time the operator spends at the prompt is not charged to the phase
  timeout (``suspend_deadline`` / ``resume_deadline``).
- A denied or deferred containment is recorded with low confidence, and the
  contract's ``halt`` escalation policy stops the run as ``ESCALATED``.
- The agent chooses the phase order (autonomous mode) and skips ``contain``
  when its own decision says nothing needs containing.
- The final output is checked against the contract's boundaries.

Pass ``--bedrock`` to have a model make the ``decide`` phase's call through the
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
from charter.contracts import PhaseSpec, ToolSpec
from charter.llm.provider import ToolLLMProvider
from charter.models import PhaseResult
from charter.providers.mcp_client import MCPStdioClient
from charter.tools import ToolCall, ToolRegistry

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _model_json import extract_json

HERE = Path(__file__).resolve().parent
CONTRACT_PATH = HERE.parents[1] / "contracts" / "alert_triage.json"
SERVER = HERE / "mock_server.py"

GATED_TOOL = "isolate_host"
CONTAIN_PHASE = "contain"

#: Techniques decisive enough that a single corroborating event is a true positive.
DECISIVE_TECHNIQUES = {"T1003.006", "T1003.001"}  # DCSync, LSASS dumping


class AlertTriageAgent(BaseAgent):
    """Chooses the phase order; everything else is the executor's job."""

    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError("WorkflowExecutor drives the phases")

    def select_next_phase(
        self, available: dict[str, PhaseSpec], executed: set[str], completed: dict[str, Any]
    ) -> PhaseSpec | None:
        decision = completed.get("decide")
        for name, spec in available.items():
            if name in executed:
                continue
            if name == CONTAIN_PHASE and not (decision and decision.get("containment_warranted")):
                continue  # the agent's own decision says there is nothing to contain
            if all(dep in completed for dep in spec.depends_on):
                return spec
        return None


async def _call(registry: ToolRegistry, name: str, **arguments: Any) -> Any:
    """Dispatch one tool through the registry and return its content; raise on error."""
    result = await registry.dispatch(ToolCall(id=f"{name}-{time.monotonic_ns()}", name=name, input=arguments))
    if result.is_error:
        raise RuntimeError(f"{name}: {result.content}")
    return json.loads(result.content) if isinstance(result.content, str) else result.content


def _build_handlers(agent: AlertTriageAgent, registry: ToolRegistry) -> dict[str, Any]:
    async def triage(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        alert = await _call(registry, "get_alert", alert_id=task.input_data["alert_id"])
        return {"alert": alert, "host": alert["host"], "user": alert["user"]}

    async def investigate(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        host, user = prior["triage"]["host"], prior["triage"]["user"]
        events, asset, activity = await asyncio.gather(
            _call(registry, "search_events", host=host, window_minutes=30),
            _call(registry, "get_asset", host=host),
            _call(registry, "get_user_activity", user=user, hours=24),
        )
        return {"events": events, "asset": asset, "user_activity": activity}

    async def decide(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        alert = prior["triage"]["alert"]
        events = prior["investigate"]["events"]["events"]
        asset = prior["investigate"]["asset"]
        activity = prior["investigate"]["user_activity"]

        # Corroboration is malicious telemetry carrying an ATT&CK technique, the
        # real events behind the alert rather than the alert on its own.
        corroborating = [e for e in events if e["malicious"] and e["technique"]]
        decisive = [e for e in corroborating if e["technique"] in DECISIVE_TECHNIQUES]
        unusual_host = alert["host"] not in activity.get("usual_hosts", [])
        change_ticket = next(iter(activity.get("change_tickets", [])), None)
        critical = asset["criticality"] == "critical"

        if change_ticket and not corroborating:
            verdict, severity, score = "Benign True Positive", "Low", 0.85
            warranted, containment = False, "not_required"
            reasoning = (
                f"{alert['rule']} matched activity by {alert['user']} on {alert['host']} that is covered by "
                f"{change_ticket}; the account's logons follow its schedule and no malicious events were found."
            )
        elif decisive or len(corroborating) >= 2:
            verdict, severity, score = "True Positive", "Critical" if critical else "High", 0.88
            cited = "; ".join(f"{e['time']} {e['technique']}: {e['detail']}" for e in corroborating[:4])
            reasoning = (
                f"{alert['rule']} on {alert['host']} is corroborated by {len(corroborating)} malicious event(s) "
                f"({cited})" + (f"; {alert['user']} does not normally use this host" if unusual_host else "") + "."
            )
            if critical:
                # The contract forbids isolating critical assets through this
                # workflow. Defer, score it low, and let the halt policy escalate.
                warranted, containment, score = False, "deferred", 0.6
                reasoning += (
                    f" {alert['host']} is a {asset['role']} with criticality {asset['criticality']}; "
                    "containment must go through the change process."
                )
            else:
                warranted, containment = True, "pending_approval"
        else:
            verdict, severity, score = "Needs Investigation", "Medium", 0.45
            warranted, containment = False, "not_required"
            reasoning = f"{alert['rule']} on {alert['host']} has {len(corroborating)} corroborating event(s); not enough to decide."

        await _call(registry, "think", thoughts=f"{verdict}: {reasoning}")
        agent.record_decision(
            phase,
            decision=verdict,
            rationale=reasoning,
            confidence=score,
            tools_used=["search_events", "get_asset", "get_user_activity", "think"],
        )
        return {
            "verdict": verdict,
            "severity": severity,
            "confidence": _level(score),
            "containment": containment,
            "containment_warranted": warranted,
            "reasoning": reasoning,
            "one_liner": f"{verdict} ({severity}): {alert['rule']} on {alert['host']}; containment {containment}.",
        }

    async def contain(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        decision = prior["decide"]
        host = prior["triage"]["host"]
        reason = decision["one_liner"]
        result = await registry.dispatch(
            ToolCall(id="isolate-1", name=GATED_TOOL, input={"host": host, "reason": reason})
        )
        if result.is_error:
            # A denial is the operator's decision. Score it low so the halt
            # policy stops the run and hands the case over.
            agent.record_decision(
                phase,
                decision="containment denied",
                rationale=str(result.content),
                confidence=0.4,
                tools_used=[GATED_TOOL],
            )
            return {
                "containment": "denied",
                "reasoning": f"{decision['reasoning']} Containment was requested and denied: {result.content}",
                "one_liner": decision["one_liner"].replace("containment pending_approval", "containment denied"),
            }
        content = json.loads(result.content) if isinstance(result.content, str) else result.content
        agent.record_decision(
            phase,
            decision="host isolated",
            rationale=f"Operator approved isolation of {host}; ticket {content.get('ticket')}",
            confidence=0.9,
            tools_used=[GATED_TOOL],
        )
        return {
            "containment": "isolated",
            "isolation_ticket": content.get("ticket"),
            "reasoning": f"{decision['reasoning']} Operator approved isolation; ticket {content.get('ticket')}.",
            "one_liner": decision["one_liner"].replace("containment pending_approval", "containment isolated"),
        }

    return {"triage": triage, "investigate": investigate, "decide": decide, CONTAIN_PHASE: contain}


def _model_decide(agent: AlertTriageAgent, contract: AgentContract) -> Any:
    """A ``decide`` handler that lets a model weigh the evidence through the tool loop."""

    async def decide(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        system = (
            f"You are {contract.identity.name}, a {contract.identity.role}.\n{contract.problem.statement}\n"
            "Principles:\n- " + "\n- ".join(contract.identity.guiding_principles) + "\n"
            "Rules you must follow:\n- " + "\n- ".join(r.rule for r in contract.boundaries.must_not) + "\n"
            "Respond with ONLY a JSON object with keys: verdict, severity, confidence, "
            "confidence_score (0-1), containment_warranted (bool), containment, reasoning, one_liner.\n"
            f"verdict must be EXACTLY one of: {' | '.join(contract.metadata.get('verdicts', []))}.\n"
            "confidence must be EXACTLY one of: High | Medium | Low. "
            "containment must be EXACTLY one of: pending_approval | not_required | deferred."
        )
        evidence = {k: v for k, v in prior.items() if not k.startswith("_")}
        loop = await prior["_tools"](system, "Evidence so far:\n" + json.dumps(evidence, default=str), max_iterations=6)
        decision = extract_json(loop.text) or {
            "verdict": "Needs Investigation",
            "severity": "Medium",
            "confidence": "Low",
            "confidence_score": 0.3,
            "containment_warranted": False,
            "containment": "not_required",
            "reasoning": "The model's output could not be parsed as JSON; defaulting to a safe, low-confidence verdict.",
            "one_liner": "Needs Investigation (Low): model output was not valid JSON.",
        }
        agent.record_decision(
            phase,
            decision=str(decision.get("verdict")),
            rationale=str(decision.get("reasoning", "")),
            confidence=float(decision.get("confidence_score", 0.0)),
            tools_used=[c.name for c in loop.tool_calls],
        )
        return {
            k: decision.get(k)
            for k in (
                "verdict",
                "severity",
                "confidence",
                "containment",
                "containment_warranted",
                "reasoning",
                "one_liner",
            )
        }

    return decide


def _level(score: float) -> str:
    return "High" if score >= 0.75 else "Medium" if score >= 0.55 else "Low"


def _approval(decision: bool | None, state: dict[str, Any]) -> Any:
    """The approval gate: a flag, a terminal prompt, or a fail-closed denial."""

    async def approve(call: ToolCall, spec: ToolSpec) -> bool:
        if decision is not None:
            print(
                f"[approval] {call.name}{json.dumps(call.input)} -> {'approved' if decision else 'denied'} by flag",
                file=sys.stderr,
            )
            return decision
        if not sys.stdin.isatty():
            print(
                f"[approval] {call.name} needs approval; no --approve/--deny and no terminal, so denying.",
                file=sys.stderr,
            )
            return False
        executor: WorkflowExecutor = state["executor"]
        executor.suspend_deadline(CONTAIN_PHASE)  # the operator's thinking time is not the agent's
        started = time.monotonic()
        try:
            answer = await asyncio.to_thread(input, f"Approve {call.name}{json.dumps(call.input)}? [y/N] ")
        finally:
            executor.resume_deadline(CONTAIN_PHASE, time.monotonic() - started)
        return answer.strip().lower() in {"y", "yes"}

    return approve


async def run(
    alert_id: str,
    *,
    approve: bool | None,
    llm: ToolLLMProvider | None = None,
    max_cost: float = 0.50,
) -> AgentResult:
    """Triage one alert against the mock SOC and return the result."""
    contract = AgentContract.model_validate(json.loads(CONTRACT_PATH.read_text()))
    agent = AlertTriageAgent(contract)
    state: dict[str, Any] = {}
    registry = ToolRegistry(
        contract=contract,
        approval_callback=_approval(approve, state),
        require_approval_for=[GATED_TOOL],
        require_schema=True,
    )
    executor = WorkflowExecutor(agent, max_cost=max_cost, llm=llm, tools=registry if llm else None)
    state["executor"] = executor

    async with MCPStdioClient([sys.executable, str(SERVER)], timeout=30) as mcp:
        registry.register_all(mcp.handlers_for(contract.tool_names()))
        missing = registry.validate_against(contract)
        if missing:
            raise RuntimeError(f"mock server does not implement: {missing}")

        handlers = _build_handlers(agent, registry)
        if llm is not None:
            handlers["decide"] = _model_decide(agent, contract)
        for name, handler in handlers.items():
            executor.register_handler(name, handler)

        return await executor.run(AgentTask(input_data={"alert_id": alert_id}))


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Triage a mock SIEM alert with charter.")
    parser.add_argument(
        "alert_id",
        nargs="?",
        default="ALR-1001",
        help="ALR-1001 (intrusion), ALR-1002 (benign), ALR-1003 (critical asset)",
    )
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument("--approve", action="store_true", help="approve isolation without prompting")
    gate.add_argument("--deny", action="store_true", help="deny isolation without prompting")
    parser.add_argument("--bedrock", action="store_true", help="let a Bedrock model make the decide phase's call")
    parser.add_argument("--max-cost", type=float, default=0.50, help="run budget in USD")
    args = parser.parse_args(argv)

    llm: ToolLLMProvider | None = None
    if args.bedrock:
        from charter.llm.bedrock import BedrockLLM

        llm = BedrockLLM()

    approve = True if args.approve else False if args.deny else None
    result = asyncio.run(run(args.alert_id, approve=approve, llm=llm, max_cost=args.max_cost))
    contract = AgentContract.model_validate(json.loads(CONTRACT_PATH.read_text()))
    print(json.dumps(_report(result, contract), indent=2, default=str))
    return 0 if result.status.value in {"completed", "escalated"} else 1


if __name__ == "__main__":
    sys.exit(main())
