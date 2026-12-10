"""
Schema conformance and provider-readiness of the shipped contracts.

``test_tool_schemas.py`` checks the *content* of tool schemas -- that they are
well-formed, and which remain unspecified. This file checks two things that are
invisible to that: whether a contract still round-trips through the current
``AgentContract`` model without losing anything, and whether its tools survive
translation into a provider's tool format.

Both matter because a contract is hand-edited JSON that nothing type-checks.
Pydantic ignores unknown keys, so a field renamed in the model leaves the JSON
loading "successfully" while that data silently stops being read -- the failure
mode a plain ``validate`` command cannot detect.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from charter.contracts import AgentContract
from charter.llm.bedrock import BedrockLLM

CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "contracts"
SHIPPED_CONTRACTS = ["ioc_triage.json", "alert_triage.json", "detection_rule_review.json", "account_takeover.json"]

#: Bedrock's constraint on tool names. Other providers are at least as strict,
#: so a name that fails here is unusable everywhere.
TOOL_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _raw(filename: str) -> dict[str, Any]:
    return json.loads((CONTRACTS_DIR / filename).read_text())


def _unknown_keys(data: dict[str, Any], model: type[BaseModel], path: str = "") -> list[str]:
    """Keys present in the JSON that the model does not define.

    Recurses through nested models, since an obsolete key three levels down is
    just as silently dropped as one at the top.
    """
    found: list[str] = []
    fields = model.model_fields

    for key, value in data.items():
        here = f"{path}.{key}" if path else key
        if key not in fields:
            found.append(here)
            continue

        annotation = fields[key].annotation
        args = getattr(annotation, "__args__", ())
        nested = next(
            (c for c in (annotation, *args) if isinstance(c, type) and issubclass(c, BaseModel)),
            None,
        )

        if isinstance(value, dict) and nested is not None:
            found.extend(_unknown_keys(value, nested, here))
        elif isinstance(value, list) and nested is not None:
            for index, item in enumerate(value):
                if isinstance(item, dict):
                    found.extend(_unknown_keys(item, nested, f"{here}[{index}]"))

    return found


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_contract_has_no_obsolete_fields(filename: str) -> None:
    """Every key in the JSON is still a field the model reads.

    A key the model no longer defines is not an error to pydantic -- it is
    ignored. So a contract can keep carrying configuration that stopped taking
    effect, and `charter validate` will still call it valid.
    """
    unknown = _unknown_keys(_raw(filename), AgentContract)

    assert not unknown, (
        f"{filename} contains keys the current schema does not define, which are silently dropped on load: {unknown}"
    )


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_contract_values_survive_a_round_trip(filename: str) -> None:
    """Loading and re-serializing changes no value the JSON specifies.

    Catches a type coercion quietly rewriting data -- an enum accepting a string
    it then normalizes differently, say, so the file and the loaded object no
    longer agree.
    """
    raw = _raw(filename)
    dumped = AgentContract.model_validate(raw).model_dump(mode="json")

    drift: list[str] = []

    def compare(before: Any, after: Any, path: str = "") -> None:
        if isinstance(before, dict) and isinstance(after, dict):
            for key, value in before.items():
                if key in after:
                    compare(value, after[key], f"{path}.{key}" if path else key)
        elif isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
            for index, (x, y) in enumerate(zip(before, after, strict=True)):
                compare(x, y, f"{path}[{index}]")
        elif before != after:
            drift.append(f"{path}: {before!r} became {after!r}")

    compare(raw, dumped)

    assert not drift, f"{filename} values changed on round-trip: {drift}"


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_phases_only_require_declared_tools(filename: str) -> None:
    """A phase cannot require a tool the contract never declares.

    Such a phase can never satisfy its own requirement: the name resolves to no
    ``ToolSpec``, so it is never offered to the model and never bindable.
    """
    contract = AgentContract.model_validate(_raw(filename))
    declared = set(contract.tool_names())

    dangling = [
        f"{phase.name} -> {tool}"
        for phase in contract.workflow.phases
        for tool in phase.required_tools
        if tool not in declared
    ]

    assert not dangling, f"{filename} phases require undeclared tools: {dangling}"


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_tool_names_are_valid_for_providers(filename: str) -> None:
    """Tool names must satisfy the provider naming constraint.

    A name with a space or a dot is rejected by the API at call time, which
    surfaces as an opaque validation error rather than a contract problem.
    """
    contract = AgentContract.model_validate(_raw(filename))

    invalid = [t.name for t in contract.tools if not TOOL_NAME_PATTERN.match(t.name)]

    assert not invalid, f"{filename} declares tool names no provider will accept: {invalid}"


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_tool_names_are_unique(filename: str) -> None:
    """Duplicate names make ``get_tool`` ambiguous and dispatch unpredictable."""
    names = [t.name for t in AgentContract.model_validate(_raw(filename)).tools]

    duplicates = sorted({n for n in names if names.count(n) > 1})

    assert not duplicates, f"{filename} declares duplicate tools: {duplicates}"


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_every_tool_translates_to_a_valid_bedrock_tool_config(filename: str) -> None:
    """Each declared tool converts into a well-formed Converse ``toolSpec``.

    This is the shape a live Bedrock call was verified to accept. Running the
    real contracts through it catches a contract whose tools would be rejected
    at the API boundary -- something no amount of loading the JSON reveals.
    """
    contract = AgentContract.model_validate(_raw(filename))
    config = BedrockLLM._tool_config(contract.tools)

    assert len(config["tools"]) == len(contract.tools)

    problems: list[str] = []
    for entry in config["tools"]:
        spec = entry["toolSpec"]
        name = spec.get("name") or "<unnamed>"

        if not spec.get("name"):
            problems.append("a tool translated with no name")
        if not spec.get("description"):
            problems.append(f"{name}: empty description gives the model no guidance")

        schema = spec.get("inputSchema", {}).get("json")
        if schema is None:
            problems.append(f"{name}: schema is not nested under inputSchema.json")
            continue
        if schema.get("type") != "object":
            problems.append(f"{name}: schema type is {schema.get('type')!r}, not 'object'")
        for required in schema.get("required", []):
            if required not in schema.get("properties", {}):
                problems.append(f"{name}: requires '{required}' but never defines it")

    assert not problems, f"{filename} tools fail Bedrock translation: {problems}"


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_declared_schemas_are_offered_and_unspecified_ones_can_be_withheld(filename: str) -> None:
    """``require_schema=True`` withholds exactly the tools with no schema.

    The two states must stay in agreement: a tool reporting a declared schema
    has to be offered, and one falling back to the permissive schema has to be
    the one withheld. If those diverge, a deployment opting out of guesswork
    either loses a working tool or keeps an under-specified one.
    """
    from charter.tools import ToolRegistry

    contract = AgentContract.model_validate(_raw(filename))

    async def noop(payload: dict[str, Any]) -> str:
        return "ok"

    strict = ToolRegistry(contract=contract, require_schema=True)
    permissive = ToolRegistry(contract=contract)
    for tool in contract.tools:
        strict.register(tool.name, noop)
        permissive.register(tool.name, noop)

    with_schema = {t.name for t in contract.tools if t.has_declared_schema()}

    assert {t.name for t in permissive.specs_for()} == set(contract.tool_names())
    assert {t.name for t in strict.specs_for()} == with_schema
    assert set(strict.unspecified_tools()) == set(contract.tool_names()) - with_schema
