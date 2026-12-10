"""
Validation of the tool schemas on the shipped contracts.

Schemas are transcribed from where the tools are implemented, which makes them
hand-editable data that nothing else type-checks. These tests are that check: they catch the mistakes
hand-editing actually produces, and they pin which tools remain unspecified so
that filling one in -- or losing one -- has to be deliberate.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from charter.contracts import AgentContract, ToolSpec

CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "contracts"
SHIPPED_CONTRACTS = ["ioc_triage.json", "alert_triage.json", "detection_rule_review.json", "account_takeover.json"]

#: Tools with no schema source anywhere on disk, deliberately left unspecified.
#: Inventing parameters for a security tool would look authoritative while
#: misinforming the model, so these keep the permissive fallback until a real
#: source turns up. Shrinking this set is the goal; changing it must be a
#: conscious edit, which is why it is asserted exactly.
UNSPECIFIED: dict[str, set[str]] = {
    # Its parameters depend on the deploying organization's telemetry, so the
    # example contract declares the tool and leaves the schema to the integrator.
    "ioc_triage.json": {"lookup_internal_sightings"},
    "alert_triage.json": set(),
    "detection_rule_review.json": set(),
    "account_takeover.json": set(),
}


def _load(filename: str) -> AgentContract:
    return AgentContract.model_validate(json.loads((CONTRACTS_DIR / filename).read_text()))


def _specified(contract: AgentContract) -> list[ToolSpec]:
    return [t for t in contract.tools if t.input_schema is not None]


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_declared_schemas_are_structurally_valid(filename: str) -> None:
    """A declared schema must be a usable JSON Schema object.

    ``required`` naming a property that does not exist is the classic
    hand-edit error: the model is told a parameter is mandatory and given no
    definition for it.
    """
    contract = _load(filename)

    for tool in _specified(contract):
        schema = tool.input_schema
        assert schema is not None

        assert schema.get("type") == "object", f"{filename}:{tool.name} schema type is {schema.get('type')!r}"

        properties = schema.get("properties")
        assert isinstance(properties, dict), f"{filename}:{tool.name} properties is not an object"

        required = schema.get("required", [])
        assert isinstance(required, list), f"{filename}:{tool.name} required is not a list"

        dangling = [key for key in required if key not in properties]
        assert not dangling, f"{filename}:{tool.name} requires undefined properties: {dangling}"

        for prop_name, prop in properties.items():
            assert isinstance(prop, dict), f"{filename}:{tool.name}.{prop_name} is not a schema object"
            assert "type" in prop, f"{filename}:{tool.name}.{prop_name} has no declared type"


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_unspecified_tools_match_the_recorded_set(filename: str) -> None:
    """Pin exactly which tools still lack a schema.

    Two regressions this catches: a filled schema silently reverting to empty,
    and a newly declared tool shipping with no schema and nobody noticing.
    """
    contract = _load(filename)
    actual = {t.name for t in contract.tools if t.input_schema is None}

    assert actual == UNSPECIFIED[filename], (
        f"{filename} unspecified-tool set changed.\n"
        f"  newly missing a schema: {sorted(actual - UNSPECIFIED[filename])}\n"
        f"  newly specified (update UNSPECIFIED): {sorted(UNSPECIFIED[filename] - actual)}"
    )


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_unspecified_tools_still_resolve_to_a_callable_schema(filename: str) -> None:
    """A tool without a real schema must remain callable, not broken.

    The permissive fallback is what keeps these usable. It also means nothing
    constrains their arguments -- which is exactly the case where handler-side
    input validation is load-bearing.
    """
    contract = _load(filename)

    for tool in contract.tools:
        if tool.input_schema is not None:
            continue
        resolved = tool.resolved_schema()
        assert resolved == {"type": "object", "properties": {}}, f"{filename}:{tool.name} -> {resolved}"


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_input_schema_and_schema_ref_do_not_disagree(filename: str) -> None:
    """When both schema fields are set they must describe the same thing.

    ``schema_ref`` is the legacy string form. Two sources of truth that
    disagree would make ``resolved_schema()``'s preference order a silent
    behavior change.
    """
    contract = _load(filename)

    for tool in contract.tools:
        if tool.input_schema is None or not tool.schema_ref:
            continue
        try:
            from_ref = json.loads(tool.schema_ref)
        except json.JSONDecodeError:
            continue
        assert from_ref == tool.input_schema, f"{filename}:{tool.name} has conflicting input_schema and schema_ref"


@pytest.mark.parametrize("filename", SHIPPED_CONTRACTS)
def test_specified_schemas_survive_a_serialization_round_trip(filename: str) -> None:
    """Schemas must survive model_dump -> model_validate.

    Contracts are meant to be JSON artifacts under version control, so a
    schema that cannot round-trip is not actually shippable.
    """
    contract = _load(filename)
    restored = AgentContract.model_validate(contract.model_dump(mode="json"))

    for original in _specified(contract):
        echoed = restored.get_tool(original.name)
        assert echoed is not None
        assert echoed.input_schema == original.input_schema


def test_every_specified_tool_declares_at_least_one_property() -> None:
    """A filled schema with no properties is indistinguishable from the fallback.

    If a tool genuinely takes no arguments, leaving ``input_schema`` unset says
    so more honestly than an empty object that looks deliberately authored.
    """
    for filename in SHIPPED_CONTRACTS:
        for tool in _specified(_load(filename)):
            schema = tool.input_schema
            assert schema is not None
            assert schema.get("properties"), (
                f"{filename}:{tool.name} declares an empty schema; leave input_schema unset instead"
            )
