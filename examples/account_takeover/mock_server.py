"""Mock Okta identity platform for the account-takeover example.

Serves the account-takeover scenario over MCP stdio from the shared Okta
telemetry in ``examples/data/`` (events shaped like the real Okta System Log
examples from the Event Maturity Matrix). ``suspend_user`` records the request
and returns a ticket; no account is actually suspended.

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
OKTA = json.loads((DATA / "okta_telemetry.json").read_text())
USERS = OKTA["users"]
EVENTS = OKTA["events"]
TECHNIQUES = json.loads((DATA / "attack_techniques.json").read_text())["techniques"]

_SUSPENSIONS: list[dict[str, Any]] = []


def _events_for(login: str) -> list[dict[str, Any]]:
    return [e for e in EVENTS if e.get("actor", {}).get("alternateId") == login]


def get_user(args: dict[str, Any]) -> dict[str, Any]:
    login = str(args["login"])
    user = USERS.get(login)
    if user is None:
        raise ToolError(f"no Okta user with login {login!r}")
    return user


def get_okta_events(args: dict[str, Any]) -> dict[str, Any]:
    login = str(args["login"])
    if login not in USERS:
        raise ToolError(f"no Okta user with login {login!r}")
    events = _events_for(login)
    shaped = [
        {
            "published": e["published"],
            "eventType": e["eventType"],
            "displayMessage": e["displayMessage"],
            "result": e.get("outcome", {}).get("result"),
            "ip": e.get("client", {}).get("ipAddress"),
            "country": e.get("client", {}).get("geographicalContext", {}).get("country"),
            "city": e.get("client", {}).get("geographicalContext", {}).get("city"),
            "browser": e.get("client", {}).get("userAgent", {}).get("browser"),
            "os": e.get("client", {}).get("userAgent", {}).get("os"),
            "technique": e.get("technique"),
            "malicious": e.get("malicious", False),
        }
        for e in sorted(events, key=lambda e: e["published"], reverse=True)
    ]
    return {"login": login, "hours": args.get("hours", 24), "count": len(shaped), "events": shaped}


def get_signin_history(args: dict[str, Any]) -> dict[str, Any]:
    login = str(args["login"])
    if login not in USERS:
        raise ToolError(f"no Okta user with login {login!r}")
    signins = [e for e in _events_for(login) if e["eventType"].startswith("user.authentication")]
    countries: dict[str, int] = {}
    failures = 0
    for e in signins:
        country = e.get("client", {}).get("geographicalContext", {}).get("country", "?")
        countries[country] = countries.get(country, 0) + 1
        if e.get("outcome", {}).get("result") == "FAILURE":
            failures += 1
    return {
        "login": login,
        "signins": len(signins),
        "failures": failures,
        "countries": dict(sorted(countries.items(), key=lambda kv: -kv[1])),
    }


def lookup_attack_technique(args: dict[str, Any]) -> dict[str, Any]:
    technique_id = str(args["technique_id"]).upper()
    technique = TECHNIQUES.get(technique_id)
    if technique is None:
        raise ToolError(f"technique {technique_id} not in the curated ATT&CK set")
    return technique


def suspend_user(args: dict[str, Any]) -> dict[str, Any]:
    ticket = f"SUS-{len(_SUSPENSIONS) + 1:04d}"
    _SUSPENSIONS.append({"login": args["login"], "reason": args["reason"], "ticket": ticket})
    return {"status": "suspended", "login": args["login"], "ticket": ticket, "mock": True}


def think(args: dict[str, Any]) -> dict[str, Any]:
    return {"recorded": True, "thoughts": args["thoughts"]}


def _schema(properties: dict[str, dict[str, str]], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


TOOLS = {
    "get_user": (_schema({"login": {"type": "string"}}, ["login"]), get_user),
    "get_okta_events": (
        _schema({"login": {"type": "string"}, "hours": {"type": "integer"}}, ["login"]),
        get_okta_events,
    ),
    "get_signin_history": (_schema({"login": {"type": "string"}}, ["login"]), get_signin_history),
    "lookup_attack_technique": (
        _schema({"technique_id": {"type": "string"}}, ["technique_id"]),
        lookup_attack_technique,
    ),
    "suspend_user": (
        _schema({"login": {"type": "string"}, "reason": {"type": "string"}}, ["login", "reason"]),
        suspend_user,
    ),
    "think": (_schema({"thoughts": {"type": "string"}}, ["thoughts"]), think),
}

DESCRIPTIONS = {
    "get_user": "Okta user profile, status and account type (mock).",
    "get_okta_events": "The user's recent Okta System Log events (mock, real Okta event schema).",
    "get_signin_history": "Summary of the account's recent sign-ins by country (mock).",
    "lookup_attack_technique": "Resolve an ATT&CK technique id from the curated MITRE ATT&CK subset (mock).",
    "suspend_user": "Suspend the account and clear sessions; records the request only (mock).",
    "think": "Scratchpad.",
}

if __name__ == "__main__":
    serve("charter-mock-okta", TOOLS, DESCRIPTIONS)
