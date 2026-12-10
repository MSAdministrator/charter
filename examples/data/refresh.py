"""Regenerate the vendored example data from pinned upstream commits.

Developer tool, not part of the test suite or the runtime path. It re-fetches
the curated ATT&CK technique subset, the SigmaHQ rules and the Event Maturity
Matrix Okta events from the commits recorded in ATTRIBUTION.md, so the vendored
files can be refreshed deliberately rather than drifting. Needs network access
and ``pyyaml`` (a dev dependency).

    uv run python examples/data/refresh.py

The two ``*_telemetry.json`` files are hand-authored scenarios and are left
alone; see ATTRIBUTION.md.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent

# Pinned upstream commits (see ATTRIBUTION.md). Bump deliberately.
CTI_SHA = "e79c7c53d13c08cc21ba3ad77d4f8f49bf64ff07"
SIGMA_SHA = "06c6890432a01ba6112b448642308ac0e52696d9"
EMM_SHA = "5e6e31384754526cb43f0eef16ae6a60f15da437"

# The techniques the three examples reference.
TECHNIQUE_IDS = {
    "T1003.001",
    "T1003.006",
    "T1021.002",
    "T1027",
    "T1053.005",
    "T1059.001",
    "T1078",
    "T1087.002",
    "T1098.005",
    "T1110.003",
    "T1556.006",
    "T1569.002",
    "T1570",
    "T1621",
}

# SigmaHQ rule paths (repo-relative), converted YAML->JSON verbatim.
SIGMA_RULES = [
    "rules/windows/process_creation/proc_creation_win_powershell_encode.yml",
    "rules/windows/process_creation/proc_creation_win_sysinternals_psexec_execution.yml",
    "rules/windows/builtin/security/win_security_account_backdoor_dcsync_rights.yml",
    "rules/windows/process_creation/proc_creation_win_schtasks_creation.yml",
    "rules/windows/process_creation/proc_creation_win_sysinternals_procdump_lsass.yml",
    "rules/identity/okta/okta_mfa_reset_or_deactivated.yml",
    "rules/identity/okta/okta_user_account_locked_out.yml",
]

# Event Maturity Matrix Okta event examples (repo-relative).
OKTA_EVENTS = [
    "authentication_mfa_verification_flagged",
    "authentication_account_login_authentication_failure",
    "authentication_account_login_authentication_success",
    "authorization_remove_enrollment",
    "authorization_update_user_password",
]


def _get(url: str) -> bytes:
    # URLs are constant https raw.githubusercontent.com endpoints pinned by SHA.
    with urllib.request.urlopen(url) as resp:  # noqa: S310
        return resp.read()


def refresh_attack() -> None:
    url = f"https://raw.githubusercontent.com/mitre/cti/{CTI_SHA}/enterprise-attack/enterprise-attack.json"
    bundle = json.loads(_get(url))
    out: dict[str, Any] = {}
    for obj in bundle["objects"]:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        ext = next((r for r in obj.get("external_references", []) if r.get("source_name") == "mitre-attack"), None)
        if not ext or ext.get("external_id") not in TECHNIQUE_IDS:
            continue
        tid = ext["external_id"]
        out[tid] = {
            "id": tid,
            "name": obj["name"],
            "tactics": [
                p["phase_name"] for p in obj.get("kill_chain_phases", []) if p.get("kill_chain_name") == "mitre-attack"
            ],
            "url": ext.get("url", ""),
            "platforms": obj.get("x_mitre_platforms", []),
            "data_sources": obj.get("x_mitre_data_sources", []),
            "detection": (obj.get("x_mitre_detection", "") or "")[:600],
            "description": (obj.get("description", "") or "").split("\n")[0][:400],
        }
    payload = {
        "_source": "MITRE ATT&CK Enterprise via mitre/cti (STIX 2.0); MITRE ATT&CK Terms of Use",
        "techniques": {k: out[k] for k in sorted(out)},
    }
    (HERE / "attack_techniques.json").write_text(json.dumps(payload, indent=2) + "\n")
    missing = TECHNIQUE_IDS - set(out)
    print(f"attack_techniques.json: {len(out)} techniques" + (f"  MISSING {sorted(missing)}" if missing else ""))


def refresh_sigma() -> None:
    dst = HERE / "sigma"
    dst.mkdir(exist_ok=True)
    for path in SIGMA_RULES:
        rule = yaml.safe_load(_get(f"https://raw.githubusercontent.com/SigmaHQ/sigma/{SIGMA_SHA}/{path}"))
        rule.pop("regression_tests_path", None)
        name = Path(path).stem + ".json"
        (dst / name).write_text(json.dumps(rule, indent=2, sort_keys=False, default=str) + "\n")
        print(f"sigma/{name}: {rule.get('detection', {}).get('condition')}")


def refresh_okta_events() -> None:
    dst = HERE / "okta_events"
    dst.mkdir(exist_ok=True)
    base = (
        f"https://raw.githubusercontent.com/AppOmni-Labs/event-maturity-matrix/{EMM_SHA}/products/okta/event_examples"
    )
    for name in OKTA_EVENTS:
        data = json.loads(_get(f"{base}/{name}.json"))
        (dst / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
        print(f"okta_events/{name}.json")


if __name__ == "__main__":
    refresh_attack()
    refresh_sigma()
    refresh_okta_events()
    print("done; review `git diff examples/data` before committing")
