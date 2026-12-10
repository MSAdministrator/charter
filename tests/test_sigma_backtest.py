"""Unit tests for the example's small Sigma evaluator.

The evaluator lives under ``examples/`` because it supports the rule-review
example; it is tested here because its correctness is what makes that example's
backtest meaningful. Covers the condition grammar, the field modifiers, and the
real vendored rules against the real telemetry.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data"


def _load() -> ModuleType:
    path = ROOT / "examples" / "detection_rule_review" / "sigma_backtest.py"
    spec = importlib.util.spec_from_file_location("sigma_backtest", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sb = _load()


def _d(condition: str, **selections: object) -> dict[str, object]:
    return {"condition": condition, **selections}


def test_single_selection_matches_a_field():
    det = _d("selection", selection={"Image|endswith": "\\powershell.exe"})
    assert sb.matches(det, {"Image": "C:\\Windows\\powershell.exe"})
    assert not sb.matches(det, {"Image": "C:\\Windows\\cmd.exe"})


def test_a_map_is_an_and_of_its_fields():
    det = _d("selection", selection={"Image|endswith": "\\powershell.exe", "CommandLine|contains": "-enc"})
    assert sb.matches(det, {"Image": "x\\powershell.exe", "CommandLine": "powershell -enc AAAA"})
    assert not sb.matches(det, {"Image": "x\\powershell.exe", "CommandLine": "powershell -File a.ps1"})


def test_a_list_of_maps_is_an_or():
    det = _d("selection", selection=[{"Image|endswith": "\\psexec.exe"}, {"OriginalFileName": "psexec.c"}])
    assert sb.matches(det, {"OriginalFileName": "psexec.c"})
    assert sb.matches(det, {"Image": "C:\\t\\PsExec.exe"})
    assert not sb.matches(det, {"Image": "C:\\t\\other.exe"})


def test_a_list_value_is_an_or():
    det = _d("selection", selection={"CommandLine|contains": [" -enc ", " -ec "]})
    assert sb.matches(det, {"CommandLine": "p -ec AAAA"})
    assert not sb.matches(det, {"CommandLine": "p -Encoding utf8"})


def test_and_not_one_of_a_glob():
    det = _d(
        "selection and not 1 of filter_*",
        selection={"CommandLine|contains": " -enc "},
        filter_azure={"ParentImage|endswith": "\\gc_worker.exe"},
    )
    assert sb.matches(det, {"CommandLine": "p -enc A", "ParentImage": "C:\\x\\cmd.exe"})
    assert not sb.matches(det, {"CommandLine": "p -enc A", "ParentImage": "C:\\x\\gc_worker.exe"})


def test_all_of_a_glob_is_an_and():
    det = _d(
        "all of selection_*",
        selection_flags={"CommandLine|contains": " -ma "},
        selection_process={"CommandLine|contains": " ls"},
    )
    assert sb.matches(det, {"CommandLine": "procdump -ma lsass.exe"})
    assert not sb.matches(det, {"CommandLine": "procdump -ma other.exe"})


def test_windash_matches_slash_variant():
    det = _d("selection", selection={"CommandLine|contains|windash": " -ma "})
    assert sb.matches(det, {"CommandLine": "procdump -ma lsass"})
    assert sb.matches(det, {"CommandLine": "procdump /ma lsass"})


def test_matching_is_case_insensitive():
    det = _d("selection", selection={"eventType": "user.mfa.factor.reset_all"})
    assert sb.matches(det, {"eventType": "USER.MFA.FACTOR.RESET_ALL"})


def test_or_and_precedence():
    det = _d("a or b and c", a={"x": "1"}, b={"y": "1"}, c={"z": "1"})
    # 'and' binds tighter: a or (b and c)
    assert sb.matches(det, {"x": "1"})
    assert sb.matches(det, {"y": "1", "z": "1"})
    assert not sb.matches(det, {"y": "1"})


def test_an_unknown_selection_is_an_error_not_a_silent_miss():
    det = _d("selection and filter", selection={"x": "1"})
    with pytest.raises(sb.SigmaError, match="filter"):
        sb.matches(det, {"x": "1"})


def test_a_condition_referencing_no_selections_raises():
    with pytest.raises(sb.SigmaError):
        sb.matches({"condition": ""}, {})


@pytest.mark.parametrize(
    ("rule_file", "hit_field", "expected_hits"),
    [
        ("proc_creation_win_powershell_encode.json", "CommandLine", 1),
        ("proc_creation_win_sysinternals_psexec_execution.json", "OriginalFileName", 1),
        ("win_security_account_backdoor_dcsync_rights.json", "AttributeValue", 1),
    ],
)
def test_vendored_rules_hit_exactly_the_intended_endpoint_events(rule_file, hit_field, expected_hits):
    rule = json.loads((DATA / "sigma" / rule_file).read_text())
    corpus = json.loads((DATA / "endpoint_telemetry.json").read_text())["events"]
    rule_ls = rule["logsource"]
    hits = 0
    for event in corpus:
        ev_ls = event["logsource"]
        if any(rule_ls.get(k) != ev_ls.get(k) for k in ("category", "service", "product") if k in rule_ls):
            continue
        if sb.matches(rule["detection"], event["fields"]):
            hits += 1
    assert hits == expected_hits


def test_vendored_okta_rule_hits_the_okta_telemetry():
    rule = json.loads((DATA / "sigma" / "okta_mfa_reset_or_deactivated.json").read_text())
    corpus = json.loads((DATA / "okta_telemetry.json").read_text())["events"]
    hits = [e for e in corpus if sb.matches(rule["detection"], e)]
    assert len(hits) == 2  # alice reset_all and the service-account deactivate
