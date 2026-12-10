"""The shipped examples run end to end against their mock MCP servers.

Each example is loaded from ``examples/`` by path and driven through its
``run()`` coroutine, so the test exercises the real contract, the real executor
and a real subprocess speaking MCP -- the same path a reader of the README
walks.  No model, network or credentials.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from charter.types import PhaseStatus

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(name: str) -> ModuleType:
    path = EXAMPLES / name / "run.py"
    spec = importlib.util.spec_from_file_location(f"examples.{name}.run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def alert_triage() -> ModuleType:
    return _load("alert_triage")


@pytest.fixture(scope="module")
def rule_review() -> ModuleType:
    return _load("detection_rule_review")


# ---------------------------------------------------------------------------
# Alert triage: autonomous order, approval gate, halt on denial
# ---------------------------------------------------------------------------


async def test_an_approved_containment_isolates_the_host(alert_triage) -> None:
    result = await alert_triage.run("ALR-1001", approve=True)

    assert result.status == PhaseStatus.COMPLETED, result.error
    out = result.flat_output
    assert out["verdict"] == "True Positive"
    assert out["containment"] == "isolated"
    assert out["isolation_ticket"].startswith("ISO-")
    assert [p.phase_name for p in result.phases] == ["triage", "investigate", "decide", "contain"]
    assert result.boundary_violations == []
    # The contract's semantic rules cannot be judged by the rule-based evaluator,
    # so the run is flagged for review rather than silently passed.
    assert result.needs_review is True
    assert any("without an approved containment decision" in r for r in result.unverified_boundaries)


async def test_a_denied_containment_halts_the_run_for_a_human(alert_triage) -> None:
    result = await alert_triage.run("ALR-1001", approve=False)

    assert result.status == PhaseStatus.ESCALATED
    assert result.flat_output["containment"] == "denied"
    assert result.flat_output["verdict"] == "True Positive"
    [escalation] = result.escalations
    assert escalation.phase == "contain"
    assert "halted for human review" in escalation.message
    assert result.phases[-1].decisions[-1].decision == "containment denied"


async def test_no_approval_source_denies_rather_than_isolates(alert_triage, monkeypatch) -> None:
    """With no flag and no terminal the gate fails closed."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    result = await alert_triage.run("ALR-1001", approve=None)

    assert result.status == PhaseStatus.ESCALATED
    assert result.flat_output["containment"] == "denied"


async def test_a_benign_alert_never_reaches_the_contain_phase(alert_triage) -> None:
    result = await alert_triage.run("ALR-1002", approve=True)

    assert result.status == PhaseStatus.COMPLETED, result.error
    assert result.flat_output["verdict"] == "Benign True Positive"
    assert result.flat_output["containment"] == "not_required"
    assert [p.phase_name for p in result.phases] == ["triage", "investigate", "decide"]


async def test_a_critical_asset_is_deferred_and_escalated(alert_triage) -> None:
    result = await alert_triage.run("ALR-1003", approve=True)

    assert result.status == PhaseStatus.ESCALATED
    assert result.flat_output["verdict"] == "True Positive"
    assert result.flat_output["containment"] == "deferred"
    assert "contain" not in [p.phase_name for p in result.phases], "the agent must not even ask to isolate a DC"


async def test_an_unknown_alert_fails_the_run_cleanly(alert_triage) -> None:
    result = await alert_triage.run("ALR-9999", approve=True)

    assert result.status == PhaseStatus.FAILED
    assert result.error is not None and "no alert with id" in result.error


# ---------------------------------------------------------------------------
# Detection rule review: parallel wave, request_review on low confidence
# ---------------------------------------------------------------------------


async def test_a_real_sigma_rule_is_promoted_after_a_parallel_backtest_and_mapping(rule_review) -> None:
    result = await rule_review.run(rule_review._load_rule("encoded_powershell"))

    assert result.status == PhaseStatus.COMPLETED, result.error
    out = result.flat_output
    assert out["recommendation"] == "promote"
    assert out["fp_risk"] == "Low"
    assert out["quality_score"] >= 0.8
    # The real SigmaHQ rule tags T1059.001; it must resolve against the curated set.
    assert "T1059.001" in {t["id"] for t in out["attack_techniques"]}
    assert result.needs_review is True, "semantic must_not rules are unverified by the rule-based evaluator"
    assert result.boundary_violations == []

    by_name = {p.phase_name: p for p in result.phases}
    assert by_name["backtest"].status == by_name["map_attack"].status == PhaseStatus.COMPLETED
    # Both phases of the parallel wave started before either finished.
    assert by_name["backtest"].started_at is not None and by_name["map_attack"].started_at is not None
    assert by_name["map_attack"].started_at < by_name["backtest"].completed_at  # type: ignore[operator]


async def test_a_broad_rule_that_fires_on_benign_telemetry_is_rejected(rule_review) -> None:
    result = await rule_review.run(rule_review._load_rule("broad_powershell"))

    assert result.status == PhaseStatus.COMPLETED, result.error
    out = result.flat_output
    assert out["recommendation"] == "reject"
    assert out["fp_risk"] == "High"
    # The backtest, not a guess, is what flags it: it matched benign ART/Caldera telemetry.
    assert any("benign" in f for f in out["findings"])
    assert result.needs_review is True


async def test_an_okta_identity_rule_backtests_against_the_okta_telemetry(rule_review) -> None:
    result = await rule_review.run(rule_review._load_rule("okta_mfa_reset"))

    assert result.status == PhaseStatus.COMPLETED, result.error
    out = result.flat_output
    assert "T1556.006" in {t["id"] for t in out["attack_techniques"]}


async def test_an_unparseable_rule_fails_at_parse(rule_review) -> None:
    result = await rule_review.run({"title": "broken", "detection": {"condition": "selection"}})

    assert result.status == PhaseStatus.FAILED
    assert result.error is not None and "parse" in result.error
    assert [p.phase_name for p in result.phases] == ["parse"]


# ---------------------------------------------------------------------------
# Account takeover: SaaS identity, skip_conditions, service-account guard
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def account_takeover() -> ModuleType:
    return _load("account_takeover")


async def test_an_approved_takeover_suspends_the_account(account_takeover) -> None:
    result = await account_takeover.run("alice@example.com", approve=True)

    assert result.status == PhaseStatus.COMPLETED, result.error
    out = result.flat_output
    assert out["verdict"] == "Account Takeover"
    assert out["containment"] == "suspended"
    assert out["suspension_ticket"].startswith("SUS-")
    # The decision cites the real ATT&CK techniques behind the Okta events.
    assert "T1621" in out["reasoning"] or "T1556.006" in out["reasoning"]
    assert [p.phase_name for p in result.phases] == ["profile", "investigate", "decide", "contain"]
    assert result.needs_review is True


async def test_a_denied_takeover_halts_for_a_human(account_takeover) -> None:
    result = await account_takeover.run("alice@example.com", approve=False)

    assert result.status == PhaseStatus.ESCALATED
    assert result.flat_output["containment"] == "denied"
    [escalation] = result.escalations
    assert escalation.phase == "contain"


async def test_a_benign_login_skips_the_suspend_phase(account_takeover) -> None:
    result = await account_takeover.run("carol@example.com", approve=True)

    assert result.status == PhaseStatus.COMPLETED, result.error
    assert result.flat_output["verdict"] == "Benign"
    assert result.flat_output["containment"] == "not_required"
    statuses = {p.phase_name: p.status for p in result.phases}
    # skip_conditions on the contain phase fire: it is recorded as skipped, not run.
    assert statuses["contain"] == PhaseStatus.SKIPPED


async def test_a_service_account_is_never_suspended_through_this_workflow(account_takeover) -> None:
    result = await account_takeover.run("svc_okta_admin@example.com", approve=True)

    assert result.status == PhaseStatus.ESCALATED
    assert result.flat_output["verdict"] == "Account Takeover"
    assert result.flat_output["containment"] == "deferred"
    assert "contain" not in [p.phase_name for p in result.phases], (
        "the agent must not even ask to suspend a service account"
    )


async def test_an_unknown_account_fails_cleanly(account_takeover) -> None:
    result = await account_takeover.run("nobody@example.com", approve=True)

    assert result.status == PhaseStatus.FAILED
    assert result.error is not None and "no Okta user" in result.error
