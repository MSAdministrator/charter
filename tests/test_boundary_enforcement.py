"""The executor checks a run's output against the contract's boundaries.

Before this, nothing in the framework called the boundary evaluator: a
contract could declare "never take a blocking action" and the run would
complete without anyone checking.  These tests pin that the check happens, that
a violation fails the run, and that a rule nobody could verify is flagged rather
than passed.
"""

from __future__ import annotations

from typing import Any

from charter.base import BaseAgent
from charter.contracts import (
    AgentContract,
    Boundaries,
    BoundaryRule,
    Identity,
    PhaseSpec,
    ProblemFraming,
    WorkflowSpec,
)
from charter.execution import WorkflowExecutor
from charter.llm.provider import spend_sink
from charter.models import AgentResult, AgentTask
from charter.types import PhaseStatus, WorkflowMode


class PassthroughAgent(BaseAgent):
    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError("Use WorkflowExecutor instead")


def _contract(boundaries: Boundaries, phases: list[str] | None = None) -> AgentContract:
    names = phases or ["decide"]
    specs = [PhaseSpec(name=names[0])] + [PhaseSpec(name=n, depends_on=[names[i]]) for i, n in enumerate(names[1:])]
    return AgentContract(
        identity=Identity(name="bounded", role="test"),
        problem=ProblemFraming(statement="Pin boundary enforcement"),
        boundaries=boundaries,
        workflow=WorkflowSpec(mode=WorkflowMode.PIPELINE, phases=specs),
    )


def _executor(contract: AgentContract, outputs: dict[str, dict[str, Any]], **kwargs: Any) -> WorkflowExecutor:
    executor = WorkflowExecutor(PassthroughAgent(contract), **kwargs)
    for phase_name, output in outputs.items():

        async def handler(task, phase_result, prior, _output=output):
            return _output

        executor.register_handler(phase_name, handler)
    return executor


async def test_a_violated_must_rule_fails_the_run() -> None:
    contract = _contract(Boundaries(must=[BoundaryRule(rule="field:verdict")]))
    result = await _executor(contract, {"decide": {"summary": "no verdict here"}}).run(AgentTask())

    assert result.status == PhaseStatus.FAILED
    assert result.boundary_violations == ["MUST violation: field:verdict"]
    assert result.error is not None and "boundary" in result.error
    # The output is kept so an operator can see what was refused.
    assert result.output == {"decide": {"summary": "no verdict here"}}


async def test_a_violated_must_not_rule_fails_the_run() -> None:
    contract = _contract(Boundaries(must_not=[BoundaryRule(rule="keyword:quarantine")]))
    result = await _executor(contract, {"decide": {"action": "quarantine host"}}).run(AgentTask())

    assert result.status == PhaseStatus.FAILED
    assert result.boundary_violations == ["MUST NOT violation: keyword:quarantine"]


async def test_a_compliant_output_completes_cleanly() -> None:
    contract = _contract(
        Boundaries(must=[BoundaryRule(rule="field:verdict")], must_not=[BoundaryRule(rule="keyword:quarantine")])
    )
    result = await _executor(contract, {"decide": {"verdict": "Benign"}}).run(AgentTask())

    assert result.status == PhaseStatus.COMPLETED
    assert result.boundary_violations == []
    assert result.unverified_boundaries == []
    assert result.needs_review is False


async def test_a_semantic_rule_the_evaluator_cannot_check_flags_the_run_for_review() -> None:
    """Fail closed without failing: unverifiable is not the same as compliant."""
    contract = _contract(Boundaries(must_not=[BoundaryRule(rule="Never take a blocking or remediation action")]))
    result = await _executor(contract, {"decide": {"verdict": "Benign"}}).run(AgentTask())

    assert result.status == PhaseStatus.COMPLETED
    assert result.needs_review is True
    assert result.unverified_boundaries == ["MUST_NOT unverified: Never take a blocking or remediation action"]
    assert result.boundary_violations == []


async def test_rules_are_checked_against_the_flattened_output_across_phases() -> None:
    """A field produced by any phase satisfies a rule; the check is on the run's answer."""
    contract = _contract(Boundaries(must=[BoundaryRule(rule="field:verdict")]), phases=["enrich", "decide"])
    outputs = {"enrich": {"reputation": 0}, "decide": {"verdict": "Benign"}}
    result = await _executor(contract, outputs).run(AgentTask())

    assert result.status == PhaseStatus.COMPLETED
    assert result.boundary_violations == []


async def test_enforcement_can_be_switched_off() -> None:
    contract = _contract(Boundaries(must=[BoundaryRule(rule="field:verdict")]))
    result = await _executor(contract, {"decide": {"summary": "x"}}, enforce_boundaries=False).run(AgentTask())

    assert result.status == PhaseStatus.COMPLETED
    assert result.boundary_violations == []


async def test_an_async_evaluator_is_awaited() -> None:
    """An LLM-backed evaluator exposes ``evaluate_async``; the executor must use it."""

    class Judge:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def evaluate(self, boundaries, output):  # pragma: no cover - must not be used
            raise AssertionError("sync evaluate would block the loop")

        async def evaluate_async(self, boundaries, output):
            self.calls.append(output)
            return ["MUST_NOT violation: Never take a blocking action (it quarantined a host)"]

    contract = _contract(Boundaries(must_not=[BoundaryRule(rule="Never take a blocking action")]))
    judge = Judge()
    agent = PassthroughAgent(contract, boundary_evaluator=judge)
    executor = WorkflowExecutor(agent)

    async def handler(task, phase_result, prior):
        return {"action": "quarantine"}

    executor.register_handler("decide", handler)
    result = await executor.run(AgentTask())

    [checked] = judge.calls
    assert checked["action"] == "quarantine", "the judge sees the run's flattened output"
    assert result.status == PhaseStatus.FAILED
    assert result.boundary_violations == ["MUST_NOT violation: Never take a blocking action (it quarantined a host)"]


async def test_a_run_that_already_failed_is_not_checked() -> None:
    contract = _contract(Boundaries(must=[BoundaryRule(rule="field:verdict")]))
    executor = WorkflowExecutor(PassthroughAgent(contract))

    async def handler(task, phase_result, prior):
        raise RuntimeError("enrichment down")

    executor.register_handler("decide", handler)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.FAILED
    assert result.error is not None and "enrichment down" in result.error
    assert result.boundary_violations == []


async def test_the_running_phase_is_the_spend_sink_while_its_handler_runs() -> None:
    """A provider call cancelled by the phase deadline charges this phase afterwards."""
    contract = _contract(Boundaries())
    executor = WorkflowExecutor(PassthroughAgent(contract))
    seen: list[Any] = []

    async def handler(task, phase_result, prior):
        seen.append((spend_sink.get(), phase_result))
        return {"ok": True}

    executor.register_handler("decide", handler)
    assert spend_sink.get() is None
    await executor.run(AgentTask())

    [(sink, phase_result)] = seen
    assert sink is phase_result
    assert spend_sink.get() is None, "the sink must be reset once the handler returns"


async def test_the_error_summarises_the_first_three_violations_and_counts_the_rest() -> None:
    rules = [BoundaryRule(rule=f"field:f{i}") for i in range(5)]
    contract = _contract(Boundaries(must=rules))
    result = await _executor(contract, {"decide": {"other": 1}}).run(AgentTask())

    assert result.status == PhaseStatus.FAILED
    assert len(result.boundary_violations) == 5
    assert result.error == (
        "Output violated 5 boundary rule(s): "
        "MUST violation: field:f0; MUST violation: field:f1; MUST violation: field:f2 (+2 more)"
    )


async def test_three_violations_are_listed_in_full() -> None:
    rules = [BoundaryRule(rule=f"field:f{i}") for i in range(3)]
    contract = _contract(Boundaries(must=rules))
    result = await _executor(contract, {"decide": {"other": 1}}).run(AgentTask())

    assert result.error == (
        "Output violated 3 boundary rule(s): MUST violation: field:f0; MUST violation: field:f1; MUST violation: field:f2"
    )


async def test_an_escalated_or_failed_run_keeps_the_outputs_its_phases_produced() -> None:
    """An operator handed an escalated case needs the verdict the agent reached."""
    from charter.contracts import EscalationPolicy
    from charter.types import EscalationAction

    contract = _contract(Boundaries(), phases=["decide", "act"])
    contract = contract.model_copy(
        update={
            "workflow": contract.workflow.model_copy(
                update={"escalation_policy": EscalationPolicy(threshold=0.7, action=EscalationAction.HALT)}
            )
        }
    )
    agent = PassthroughAgent(contract)
    executor = WorkflowExecutor(agent)

    async def decide(task, phase_result, prior):
        agent.record_decision(phase_result, decision="unsure", rationale="thin evidence", confidence=0.4)
        return {"verdict": "Needs Investigation"}

    async def act(task, phase_result, prior):  # pragma: no cover - the halt stops the run first
        return {"acted": True}

    executor.register_handler("decide", decide)
    executor.register_handler("act", act)
    result = await executor.run(AgentTask())

    assert result.status == PhaseStatus.ESCALATED
    assert result.flat_output["verdict"] == "Needs Investigation"
    assert "act" not in result.output

    failing = WorkflowExecutor(PassthroughAgent(_contract(Boundaries(), phases=["decide", "act"])))

    async def boom(task, phase_result, prior):
        raise RuntimeError("downstream outage")

    failing.register_handler("decide", decide)
    failing.register_handler("act", boom)
    failed = await failing.run(AgentTask())

    assert failed.status == PhaseStatus.FAILED
    assert failed.flat_output["verdict"] == "Needs Investigation", "what the run got as far as is kept for audit"
