"""Mock rule parser, telemetry backtester, ATT&CK table and FP linter.

Serves the detection rule review example over MCP stdio using real data from
``examples/data/``: real SigmaHQ rules, a real ATT&CK technique subset, and
endpoint telemetry whose command lines come from Atomic Red Team and Caldera.
``backtest_rule`` evaluates a rule against that telemetry with the small Sigma
engine in ``sigma_backtest.py``, so hits and misses are the rule's real
behaviour, not a guess.

Run by ``run.py``; not meant to be started by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _mcp_stdio import ToolError, serve
from sigma_backtest import SigmaError, matches

DATA = Path(__file__).resolve().parents[1] / "data"
TELEMETRY = json.loads((DATA / "endpoint_telemetry.json").read_text())["events"]
OKTA_TELEMETRY = json.loads((DATA / "okta_telemetry.json").read_text())["events"]
TECHNIQUES = json.loads((DATA / "attack_techniques.json").read_text())["techniques"]

#: Backtest window, in days, used only to report a hits-per-day figure.
BACKTEST_DAYS = 30

#: Process images that fire constantly in a real estate; matching them by Image
#: alone, with no CommandLine or filter guard, is the classic false-positive source.
NOISY_IMAGES = {
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "wscript.exe",
    "cscript.exe",
    "schtasks.exe",
    "reg.exe",
    "rundll32.exe",
    "regsvr32.exe",
    "mshta.exe",
}


def _detection(rule: dict[str, Any]) -> dict[str, Any]:
    detection = rule.get("detection")
    if not isinstance(detection, dict):
        raise ToolError("rule has no detection block")
    if not isinstance(detection.get("condition"), str) or not detection["condition"].strip():
        raise ToolError("detection has no condition")
    if not any(k != "condition" for k in detection):
        raise ToolError("detection has no selections")
    return detection


def _technique_ids(rule: dict[str, Any]) -> list[str]:
    ids = []
    for tag in rule.get("tags", []):
        if isinstance(tag, str) and tag.lower().startswith("attack.t"):
            ids.append(tag.split(".", 1)[1].upper())
    return ids


def _corpus_for(rule: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    product = rule.get("logsource", {}).get("product")
    if product == "okta":
        return OKTA_TELEMETRY, "okta"
    return TELEMETRY, "endpoint"


def _logsource_ok(rule_ls: dict[str, Any], event_ls: dict[str, Any]) -> bool:
    return all(rule_ls.get(k) == event_ls.get(k) for k in ("category", "service", "product") if k in rule_ls)


def _event_fields(event: dict[str, Any], kind: str) -> dict[str, Any]:
    return event["fields"] if kind == "endpoint" else event


def _event_logsource(event: dict[str, Any], kind: str) -> dict[str, Any]:
    return event.get("logsource") if kind == "endpoint" else {"product": "okta", "service": "okta"}


def parse_rule(args: dict[str, Any]) -> dict[str, Any]:
    rule = args["rule"]
    if not isinstance(rule, dict):
        raise ToolError("rule must be an object")
    title = rule.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ToolError("rule has no title")
    detection = _detection(rule)
    selections = {k: v for k, v in detection.items() if k != "condition"}
    fields: set[str] = set()
    for body in selections.values():
        for item in body if isinstance(body, list) else [body]:
            if isinstance(item, dict):
                fields.update(key.split("|", 1)[0] for key in item)
    return {
        "title": title,
        "id": rule.get("id", ""),
        "level": rule.get("level", ""),
        "logsource": rule.get("logsource", {}),
        "condition": detection["condition"],
        "selection_names": sorted(selections),
        "fields_used": sorted(fields),
        "technique_ids": _technique_ids(rule),
        "has_filter": any(name.startswith("filter") for name in selections),
    }


def backtest_rule(args: dict[str, Any]) -> dict[str, Any]:
    rule = args["rule"]
    if not isinstance(rule, dict):
        raise ToolError("rule must be an object")
    _detection(rule)
    corpus, kind = _corpus_for(rule)
    rule_ls = rule.get("logsource", {})
    scanned = [e for e in corpus if _logsource_ok(rule_ls, _event_logsource(e, kind))]
    hits = []
    try:
        for event in scanned:
            if matches(rule["detection"], _event_fields(event, kind)):
                hits.append(event)
    except SigmaError as exc:
        raise ToolError(f"cannot backtest: {exc}") from exc
    malicious = [e for e in hits if e.get("malicious")]
    benign = [e for e in hits if not e.get("malicious")]
    return {
        "days": BACKTEST_DAYS,
        "events_scanned": len(scanned),
        "hits": len(hits),
        "hits_per_day": round(len(hits) / BACKTEST_DAYS, 2),
        "malicious_hits": len(malicious),
        "benign_hits": len(benign),
        "benign_samples": [
            {
                "id": e.get("id") or e.get("uuid"),
                "detail": _event_fields(e, kind).get("CommandLine") or e.get("displayMessage"),
                "source": e.get("source_ref", ""),
            }
            for e in benign[:3]
        ],
    }


def lookup_attack_technique(args: dict[str, Any]) -> dict[str, Any]:
    technique_id = str(args["technique_id"]).upper()
    technique = TECHNIQUES.get(technique_id)
    if technique is None:
        raise ToolError(f"technique {technique_id} not in the curated ATT&CK set")
    return technique


def check_fp_catalog(args: dict[str, Any]) -> dict[str, Any]:
    rule = args["rule"]
    if not isinstance(rule, dict):
        raise ToolError("rule must be an object")
    detection = _detection(rule)
    selections = {k: v for k, v in detection.items() if k != "condition"}
    has_filter = any(name.startswith("filter") for name in selections)
    findings = []
    for name, body in selections.items():
        if name.startswith("filter"):
            continue
        for item in body if isinstance(body, list) else [body]:
            if not isinstance(item, dict):
                continue
            image_keys = [k for k in item if k.split("|", 1)[0] in ("Image", "OriginalFileName")]
            has_cmdline = any(k.split("|", 1)[0] == "CommandLine" for k in item)
            for key in image_keys:
                values = item[key] if isinstance(item[key], list) else [item[key]]
                for value in values:
                    image = str(value).lower().rsplit("\\", 1)[-1]
                    if image in NOISY_IMAGES and not has_cmdline and not has_filter:
                        findings.append(
                            {
                                "selection": name,
                                "image": image,
                                "note": f"matches {image} by name only, with no CommandLine or filter guard",
                            }
                        )
    return {"findings": findings, "has_filter": has_filter, "known_noisy": bool(findings)}


def think(args: dict[str, Any]) -> dict[str, Any]:
    return {"recorded": True, "thoughts": args["thoughts"]}


def _schema(properties: dict[str, dict[str, str]], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


TOOLS = {
    "parse_rule": (_schema({"rule": {"type": "object"}}, ["rule"]), parse_rule),
    "backtest_rule": (_schema({"rule": {"type": "object"}, "days": {"type": "integer"}}, ["rule"]), backtest_rule),
    "lookup_attack_technique": (
        _schema({"technique_id": {"type": "string"}}, ["technique_id"]),
        lookup_attack_technique,
    ),
    "check_fp_catalog": (_schema({"rule": {"type": "object"}}, ["rule"]), check_fp_catalog),
    "think": (_schema({"thoughts": {"type": "string"}}, ["thoughts"]), think),
}

DESCRIPTIONS = {
    "parse_rule": "Validate and normalise a Sigma rule; return its selections, condition, fields and technique tags (mock).",
    "backtest_rule": "Run the rule against endpoint telemetry (real ART/Caldera command lines) and report hits (mock).",
    "lookup_attack_technique": "Resolve an ATT&CK technique id from the curated MITRE ATT&CK subset (mock).",
    "check_fp_catalog": "Lint the rule's selections for broad image-only matches on noisy binaries (mock).",
    "think": "Scratchpad.",
}

if __name__ == "__main__":
    serve("charter-mock-detections", TOOLS, DESCRIPTIONS)
