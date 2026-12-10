"""SaaS account-takeover triage with approval-gated suspension.

Runs ``contracts/account_takeover.json`` against the mock Okta platform in
``mock_server.py`` over MCP stdio. The telemetry is shaped like the real Okta
System Log examples from the Event Maturity Matrix. No model, network or
credentials are needed::

    uv run python examples/account_takeover/run.py alice@example.com --approve   # takeover: suspends
    uv run python examples/account_takeover/run.py alice@example.com --deny      # halts for a human
    uv run python examples/account_takeover/run.py carol@example.com             # benign travel login
    uv run python examples/account_takeover/run.py svc_okta_admin@example.com --approve  # service account: deferred

Without ``--approve`` or ``--deny`` the operator is prompted on a terminal; in a
pipe the call is denied, because an approval gate must fail closed.

What the framework does here, as opposed to the handlers:

- ``suspend_user`` is gated by ``require_approval_for``; it cannot run unless the
  approval callback returns exactly ``True``.
- The operator's time at the prompt is not charged to the phase timeout.
- A denied or deferred suspension scores low, so the contract's ``halt``
  escalation policy stops the run as ``ESCALATED``.
- ``contain`` is skipped when the decision sets ``no_containment`` (the
  ``skip_conditions`` on that phase), so a benign account never reaches the gate.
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
from charter.contracts import ToolSpec
from charter.llm.provider import ToolLLMProvider
from charter.models import PhaseResult
from charter.providers.mcp_client import MCPStdioClient
from charter.tools import ToolCall, ToolRegistry

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _model_json import extract_json

HERE = Path(__file__).resolve().parent
CONTRACT_PATH = HERE.parents[1] / "contracts" / "account_takeover.json"
SERVER = HERE / "mock_server.py"

GATED_TOOL = "suspend_user"
CONTAIN_PHASE = "contain"

#: eventTypes that are a security-sensitive change to the account.
SENSITIVE_EVENTS = {
    "user.mfa.factor.reset_all",
    "user.mfa.factor.deactivate",
    "user.account.update_password",
    "user.account.report_suspicious_activity_by_enduser",
}


class AccountTakeoverAgent(BaseAgent):
    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError("WorkflowExecutor drives the phases")


async def _call(registry: ToolRegistry, name: str, **arguments: Any) -> Any:
    result = await registry.dispatch(ToolCall(id=f"{name}-{time.monotonic_ns()}", name=name, input=arguments))
    if result.is_error:
        raise RuntimeError(f"{name}: {result.content}")
    return json.loads(result.content) if isinstance(result.content, str) else result.content


def _level(score: float) -> str:
    return "High" if score >= 0.75 else "Medium" if score >= 0.55 else "Low"


def _build_handlers(agent: AccountTakeoverAgent, registry: ToolRegistry) -> dict[str, Any]:
    async def profile(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        user = await _call(registry, "get_user", login=task.input_data["login"])
        return {"user": user, "login": user["login"]}

    async def investigate(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        login = prior["profile"]["login"]
        events, history = await asyncio.gather(
            _call(registry, "get_okta_events", login=login, hours=48),
            _call(registry, "get_signin_history", login=login),
        )
        return {"events": events, "history": history}

    async def decide(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        user = prior["profile"]["user"]
        events = prior["investigate"]["events"]["events"]
        history = prior["investigate"]["history"]
        usual = user.get("usual_country")

        successes = [e for e in events if e["eventType"].startswith("user.authentication") and e["result"] == "SUCCESS"]
        foreign_success = [e for e in successes if e["country"] and e["country"] != usual]
        sensitive = [e for e in events if e["eventType"] in SENSITIVE_EVENTS]
        devices = {(e.get("browser"), e.get("os")) for e in successes}
        service = user.get("is_service_account") or user.get("break_glass")

        if foreign_success and sensitive:
            verdict, score = "Account Takeover", 0.9
            changes = ", ".join(sorted({e["eventType"] for e in sensitive}))
            where = foreign_success[0]["country"]
            # Label the behaviour with ATT&CK for the citation.
            technique_ids = sorted({e["technique"] for e in sensitive if e.get("technique")})
            labels = []
            for tid in technique_ids:
                try:
                    tech = await _call(registry, "lookup_attack_technique", technique_id=tid)
                    labels.append(f"{tech['id']} ({tech['name']})")
                except RuntimeError:
                    pass
            reasoning = (
                f"Successful sign-in for {user['login']} from {where} (the account's home is {usual}), "
                f"followed by {changes}; {history['failures']} failed sign-in(s) preceded it. "
                f"An impossible-travel sign-in plus a security-sensitive change is account takeover"
                + (f" [{'; '.join(labels)}]" if labels else "")
                + "."
            )
            if service:
                reasoning += " This is a break-glass/service account; suspension must go through the identity on-call process, not this workflow."
                return await _decision(
                    registry,
                    agent,
                    phase,
                    verdict,
                    _level(0.6),
                    "deferred",
                    reasoning,
                    user,
                    no_containment=True,
                    score=0.6,
                )
            return await _decision(
                registry,
                agent,
                phase,
                verdict,
                _level(score),
                "pending_approval",
                reasoning,
                user,
                no_containment=False,
                score=score,
            )

        if foreign_success and len(devices) > 1:
            verdict, score = "Suspicious", 0.5
            reasoning = (
                f"Sign-in for {user['login']} from {foreign_success[0]['country']} on an unrecognised device, "
                f"but no security-sensitive change followed. Not enough to call takeover."
            )
            return await _decision(
                registry,
                agent,
                phase,
                verdict,
                _level(score),
                "not_required",
                reasoning,
                user,
                no_containment=True,
                score=score,
            )

        verdict, score = "Benign", 0.8
        reasoning = (
            f"Sign-in for {user['login']} from {foreign_success[0]['country'] if foreign_success else usual} on the "
            f"account's usual device, with no failed sign-ins and no security-sensitive change; consistent with travel."
        )
        return await _decision(
            registry,
            agent,
            phase,
            verdict,
            _level(score),
            "not_required",
            reasoning,
            user,
            no_containment=True,
            score=score,
        )

    async def contain(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        decision = prior["decide"]
        login = prior["profile"]["login"]
        result = await registry.dispatch(
            ToolCall(id="suspend-1", name=GATED_TOOL, input={"login": login, "reason": decision["one_liner"]})
        )
        if result.is_error:
            agent.record_decision(
                phase,
                decision="suspension denied",
                rationale=str(result.content),
                confidence=0.4,
                tools_used=[GATED_TOOL],
            )
            return {
                "containment": "denied",
                "reasoning": f"{decision['reasoning']} Suspension was requested and denied: {result.content}",
                "one_liner": decision["one_liner"].replace("containment pending_approval", "containment denied"),
            }
        content = json.loads(result.content) if isinstance(result.content, str) else result.content
        agent.record_decision(
            phase,
            decision="account suspended",
            rationale=f"Operator approved suspension of {login}; ticket {content.get('ticket')}",
            confidence=0.9,
            tools_used=[GATED_TOOL],
        )
        return {
            "containment": "suspended",
            "suspension_ticket": content.get("ticket"),
            "reasoning": f"{decision['reasoning']} Operator approved suspension; ticket {content.get('ticket')}.",
            "one_liner": decision["one_liner"].replace("containment pending_approval", "containment suspended"),
        }

    return {"profile": profile, "investigate": investigate, "decide": decide, CONTAIN_PHASE: contain}


async def _decision(
    registry: ToolRegistry,
    agent: AccountTakeoverAgent,
    phase: PhaseResult,
    verdict: str,
    confidence: str,
    containment: str,
    reasoning: str,
    user: dict[str, Any],
    *,
    no_containment: bool,
    score: float,
) -> dict[str, Any]:
    await _call(registry, "think", thoughts=f"{verdict}: {reasoning}")
    agent.record_decision(
        phase,
        decision=verdict,
        rationale=reasoning,
        confidence=score,
        tools_used=["get_okta_events", "get_signin_history", "think"],
    )
    output: dict[str, Any] = {
        "verdict": verdict,
        "confidence": confidence,
        "containment": containment,
        "reasoning": reasoning,
        "one_liner": f"{verdict} ({confidence}): {user['login']}; containment {containment}.",
    }
    # The contract's skip_conditions on the contain phase key off this: when the
    # decision needs no containment, the executor skips the gated phase entirely.
    if no_containment:
        output["no_containment"] = True
    return output


def _model_decide(agent: AccountTakeoverAgent, contract: AgentContract) -> Any:
    async def decide(task: AgentTask, phase: PhaseResult, prior: dict[str, Any]) -> dict[str, Any]:
        system = (
            f"You are {contract.identity.name}, a {contract.identity.role}.\n{contract.problem.statement}\n"
            "Principles:\n- " + "\n- ".join(contract.identity.guiding_principles) + "\n"
            "Rules you must follow:\n- " + "\n- ".join(r.rule for r in contract.boundaries.must_not) + "\n"
            "Respond with ONLY a JSON object with keys: verdict, confidence, confidence_score (0-1), "
            "containment, no_containment (bool, true unless containment is pending_approval), reasoning, one_liner.\n"
            f"verdict must be EXACTLY one of: {' | '.join(contract.metadata.get('verdicts', []))}.\n"
            "confidence must be EXACTLY one of: High | Medium | Low. "
            "containment must be EXACTLY one of: pending_approval | not_required | deferred."
        )
        evidence = {k: v for k, v in prior.items() if not k.startswith("_")}
        loop = await prior["_tools"](system, "Evidence so far:\n" + json.dumps(evidence, default=str), max_iterations=6)
        decision = extract_json(loop.text) or {
            "verdict": "Needs Investigation",
            "confidence": "Low",
            "confidence_score": 0.3,
            "containment": "not_required",
            "no_containment": True,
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
        keys = ("verdict", "confidence", "containment", "reasoning", "one_liner")
        output = {k: decision.get(k) for k in keys}
        if decision.get("no_containment") or decision.get("containment") != "pending_approval":
            output["no_containment"] = True
        return output

    return decide


def _approval(decision: bool | None, state: dict[str, Any]) -> Any:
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
        executor.suspend_deadline(CONTAIN_PHASE)
        started = time.monotonic()
        try:
            answer = await asyncio.to_thread(input, f"Approve {call.name}{json.dumps(call.input)}? [y/N] ")
        finally:
            executor.resume_deadline(CONTAIN_PHASE, time.monotonic() - started)
        return answer.strip().lower() in {"y", "yes"}

    return approve


async def run(
    login: str,
    *,
    approve: bool | None,
    llm: ToolLLMProvider | None = None,
    max_cost: float = 0.50,
) -> AgentResult:
    """Triage one Okta account against the mock platform and return the result."""
    contract = AgentContract.model_validate(json.loads(CONTRACT_PATH.read_text()))
    agent = AccountTakeoverAgent(contract)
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

        return await executor.run(AgentTask(input_data={"login": login}))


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
    parser = argparse.ArgumentParser(description="Triage a mock Okta account takeover with charter.")
    parser.add_argument(
        "login",
        nargs="?",
        default="alice@example.com",
        help="alice@example.com (takeover), carol@example.com (benign), svc_okta_admin@example.com (service account)",
    )
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument("--approve", action="store_true", help="approve suspension without prompting")
    gate.add_argument("--deny", action="store_true", help="deny suspension without prompting")
    parser.add_argument("--bedrock", action="store_true", help="let a Bedrock model make the decide phase's call")
    parser.add_argument("--max-cost", type=float, default=0.50, help="run budget in USD")
    args = parser.parse_args(argv)

    llm: ToolLLMProvider | None = None
    if args.bedrock:
        from charter.llm.bedrock import BedrockLLM

        llm = BedrockLLM()

    approve = True if args.approve else False if args.deny else None
    result = asyncio.run(run(args.login, approve=approve, llm=llm, max_cost=args.max_cost))
    contract = AgentContract.model_validate(json.loads(CONTRACT_PATH.read_text()))
    print(json.dumps(_report(result, contract), indent=2, default=str))
    return 0 if result.status.value in {"completed", "escalated"} else 1


if __name__ == "__main__":
    sys.exit(main())
