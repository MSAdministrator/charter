"""Mock SIEM, asset inventory and endpoint platform for the alert triage example.

Serves three alerts over MCP stdio, each tied to a real ATT&CK technique and
backed by the shared endpoint telemetry in ``examples/data/`` (command lines
from Atomic Red Team and Caldera). ``isolate_host`` records the request and
returns a ticket; nothing is actually isolated.

Run by ``run.py``; not meant to be started by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _mcp_stdio import ToolError, serve

DATA = Path(__file__).resolve().parents[1] / "data"
TELEMETRY = json.loads((DATA / "endpoint_telemetry.json").read_text())["events"]
TECHNIQUES = json.loads((DATA / "attack_techniques.json").read_text())["techniques"]

#: Alerts a SIEM would raise, each pointing at the telemetry event that tripped it.
ALERTS: dict[str, dict[str, Any]] = {
    "ALR-1001": {
        "alert_id": "ALR-1001",
        "rule": "PsExec service execution (remote admin tool)",
        "severity": "high",
        "host": "WS-0421",
        "user": "CORP\\jdoe",
        "technique": "T1021.002",
        "trigger_event": "EP-0003",
    },
    "ALR-1002": {
        "alert_id": "ALR-1002",
        "rule": "Scheduled task created",
        "severity": "medium",
        "host": "SRV-DB-01",
        "user": "CORP\\svc_backup",
        "technique": "T1053.005",
        "trigger_event": "EP-0009",
    },
    "ALR-1003": {
        "alert_id": "ALR-1003",
        "rule": "Directory replication request (possible DCSync)",
        "severity": "critical",
        "host": "DC-01",
        "user": "CORP\\jdoe",
        "technique": "T1003.006",
        "trigger_event": "EP-0008",
    },
}

ASSETS: dict[str, dict[str, Any]] = {
    "WS-0421": {"host": "WS-0421", "owner": "Finance", "role": "workstation", "criticality": "standard"},
    "SRV-DB-01": {"host": "SRV-DB-01", "owner": "Platform", "role": "database server", "criticality": "high"},
    "DC-01": {"host": "DC-01", "owner": "Identity", "role": "domain controller", "criticality": "critical"},
}

USERS: dict[str, dict[str, Any]] = {
    "CORP\\jdoe": {"user": "CORP\\jdoe", "department": "Finance", "usual_hosts": ["WS-0117"], "change_tickets": []},
    "CORP\\svc_backup": {
        "user": "CORP\\svc_backup",
        "department": "Platform (service account)",
        "usual_hosts": ["SRV-DB-01"],
        "change_tickets": ["CHG-4471: nightly export scheduled task"],
    },
}

_ISOLATIONS: list[dict[str, Any]] = []


def _summarise(event: dict[str, Any]) -> dict[str, Any]:
    """Shape a telemetry event for the model: the fields a triager reads."""
    fields = event["fields"]
    detail = fields.get("CommandLine") or event.get("source_ref", "")
    return {
        "id": event["id"],
        "time": event["time"],
        "technique": event.get("technique"),
        "malicious": event.get("malicious", False),
        "source": event.get("source_ref", ""),
        "detail": detail,
    }


def get_alert(args: dict[str, Any]) -> dict[str, Any]:
    alert = ALERTS.get(str(args["alert_id"]))
    if alert is None:
        raise ToolError(f"no alert with id {args['alert_id']!r}")
    trigger = next((e for e in TELEMETRY if e["id"] == alert["trigger_event"]), None)
    technique = TECHNIQUES.get(alert["technique"], {})
    return {
        **{k: v for k, v in alert.items() if k != "trigger_event"},
        "technique_name": technique.get("name", ""),
        "technique_url": technique.get("url", ""),
        "matched": _summarise(trigger) if trigger else None,
    }


def search_events(args: dict[str, Any]) -> dict[str, Any]:
    host = str(args["host"])
    events = [_summarise(e) for e in TELEMETRY if e["host"] == host]
    return {"host": host, "window_minutes": args.get("window_minutes", 30), "count": len(events), "events": events}


def get_asset(args: dict[str, Any]) -> dict[str, Any]:
    asset = ASSETS.get(str(args["host"]))
    if asset is None:
        raise ToolError(f"host {args['host']!r} is not in the inventory")
    return asset


def get_user_activity(args: dict[str, Any]) -> dict[str, Any]:
    user = str(args["user"])
    profile = USERS.get(user)
    if profile is None:
        raise ToolError(f"unknown user {user!r}")
    logons = [
        {
            "time": e["time"],
            "host": e["host"],
            "result": "failure" if e["fields"].get("EventID") == 4625 else "success",
            "source_ip": e["fields"].get("IpAddress", ""),
        }
        for e in TELEMETRY
        if e["user"] == user and e["fields"].get("EventID") in (4624, 4625)
    ]
    return {**profile, "hours": args.get("hours", 24), "recent_logons": logons}


def isolate_host(args: dict[str, Any]) -> dict[str, Any]:
    ticket = f"ISO-{len(_ISOLATIONS) + 1:04d}"
    _ISOLATIONS.append({"host": args["host"], "reason": args["reason"], "ticket": ticket})
    return {"status": "isolated", "host": args["host"], "ticket": ticket, "mock": True}


def think(args: dict[str, Any]) -> dict[str, Any]:
    return {"recorded": True, "thoughts": args["thoughts"]}


def _schema(properties: dict[str, dict[str, str]], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


TOOLS = {
    "get_alert": (_schema({"alert_id": {"type": "string"}}, ["alert_id"]), get_alert),
    "search_events": (
        _schema({"host": {"type": "string"}, "window_minutes": {"type": "integer"}}, ["host"]),
        search_events,
    ),
    "get_asset": (_schema({"host": {"type": "string"}}, ["host"]), get_asset),
    "get_user_activity": (
        _schema({"user": {"type": "string"}, "hours": {"type": "integer"}}, ["user"]),
        get_user_activity,
    ),
    "isolate_host": (
        _schema({"host": {"type": "string"}, "reason": {"type": "string"}}, ["host", "reason"]),
        isolate_host,
    ),
    "think": (_schema({"thoughts": {"type": "string"}}, ["thoughts"]), think),
}

DESCRIPTIONS = {
    "get_alert": "Fetch a SIEM alert by id, with its ATT&CK technique and the event that tripped it (mock).",
    "search_events": "Telemetry on a host around the alert, from Atomic Red Team / Caldera command lines (mock).",
    "get_asset": "Asset inventory record (mock).",
    "get_user_activity": "Recent authentication activity for a user (mock).",
    "isolate_host": "Request host isolation; records the request only (mock).",
    "think": "Scratchpad.",
}

if __name__ == "__main__":
    serve("charter-mock-soc", TOOLS, DESCRIPTIONS)
