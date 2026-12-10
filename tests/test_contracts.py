"""Tests for charter.contracts -- declarative agent specifications."""

import pytest
from pydantic import ValidationError

from charter.contracts import (
    AgentContract,
    Boundaries,
    BoundaryRule,
    EscalationPolicy,
    Identity,
    OutputField,
    OutputSpec,
    PhaseSpec,
    ProblemFraming,
    ToolSpec,
    WorkflowSpec,
)
from charter.types import ToolTrustLevel


def test_identity_creation():
    identity = Identity(name="triage", role="security-analyst", description="Triages indicators")
    assert identity.name == "triage"
    assert identity.version == "1.0.0"


def test_agent_id_format(sample_contract):
    assert sample_contract.agent_id == "test-agent@0.1.0"


def test_tool_names(sample_contract):
    assert sample_contract.tool_names() == ["header_analysis", "url_scan"]


def test_get_tool_found(sample_contract):
    tool = sample_contract.get_tool("header_analysis")
    assert tool is not None
    assert tool.trust_level == ToolTrustLevel.HIGH


def test_get_tool_not_found(sample_contract):
    assert sample_contract.get_tool("nonexistent") is None


def test_phase_names(sample_contract):
    assert sample_contract.phase_names() == ["observe", "orient", "decide", "act"]


def test_required_tools_for_phase(sample_contract):
    assert sample_contract.required_tools_for_phase("observe") == ["header_analysis"]
    assert sample_contract.required_tools_for_phase("orient") == []
    assert sample_contract.required_tools_for_phase("nonexistent") == []


def test_contract_serialization(sample_contract):
    data = sample_contract.model_dump()
    restored = AgentContract.model_validate(data)
    assert restored.agent_id == sample_contract.agent_id
    assert len(restored.tools) == len(sample_contract.tools)
    assert len(restored.workflow.phases) == len(sample_contract.workflow.phases)


def test_minimal_contract():
    contract = AgentContract(
        identity=Identity(name="minimal", role="test"),
        problem=ProblemFraming(statement="Do something"),
    )
    assert contract.agent_id == "minimal@1.0.0"
    assert contract.tool_names() == []
    assert contract.phase_names() == []


def test_boundary_rules():
    boundaries = Boundaries(
        must=[BoundaryRule(rule="provide rationale", rationale="Audit trail")],
        must_not=[BoundaryRule(rule="access external URLs")],
    )
    assert len(boundaries.must) == 1
    assert boundaries.must[0].rationale == "Audit trail"


def test_output_spec_fields():
    spec = OutputSpec(
        fields=[
            OutputField(name="verdict", type="str"),
            OutputField(name="score", type="float", required=False),
        ]
    )
    required = [f for f in spec.fields if f.required]
    assert len(required) == 1
    assert required[0].name == "verdict"


# ---------------------------------------------------------------------------
# Strict validation: a contract is a control surface, so it is checked hard
# ---------------------------------------------------------------------------


def _minimal(**overrides) -> dict:
    data = {"identity": {"name": "strict", "role": "test"}, "problem": {"statement": "Be strict"}}
    data.update(overrides)
    return data


def test_a_misspelt_key_is_an_error_not_a_dropped_guardrail():
    """``must_nott`` used to validate and silently leave ``must_not`` empty."""
    raw = _minimal(boundaries={"must_nott": [{"rule": "Never act"}]})
    with pytest.raises(ValidationError, match="must_nott"):
        AgentContract.model_validate(raw)


def test_unknown_keys_are_rejected_at_every_level():
    raw = _minimal(tools=[{"name": "t", "timeout_secs": 5}])
    with pytest.raises(ValidationError, match="timeout_secs"):
        AgentContract.model_validate(raw)


def test_contracts_are_frozen():
    contract = AgentContract.model_validate(_minimal())
    with pytest.raises(ValidationError):
        contract.identity.name = "renamed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("model", "field", "value"),
    [
        (ToolSpec, "timeout_seconds", 0),
        (ToolSpec, "timeout_seconds", -5),
        (ToolSpec, "retry_limit", -1),
        (PhaseSpec, "timeout_seconds", 0),
        (PhaseSpec, "retry_limit", -1),
        (EscalationPolicy, "threshold", 1.5),
        (EscalationPolicy, "threshold", -0.1),
        (WorkflowSpec, "max_iterations", 0),
    ],
)
def test_numeric_limits_must_be_in_range(model, field, value):
    kwargs = {"name": "x"} if "name" in model.model_fields else {}
    kwargs[field] = value
    with pytest.raises(ValidationError, match=field):
        model(**kwargs)


@pytest.mark.parametrize("model", [Identity, ToolSpec, PhaseSpec, OutputField])
def test_names_cannot_be_empty(model):
    kwargs = {"name": "", "role": "r"} if model is Identity else {"name": ""}
    with pytest.raises(ValidationError, match="name"):
        model(**kwargs)


def test_duplicate_phase_names_are_rejected():
    with pytest.raises(ValidationError, match="duplicate phase names: a"):
        WorkflowSpec(phases=[PhaseSpec(name="a"), PhaseSpec(name="a")])


def test_a_phase_cannot_depend_on_itself():
    with pytest.raises(ValidationError, match="depends on itself"):
        WorkflowSpec(phases=[PhaseSpec(name="a", depends_on=["a"])])


def test_a_dependency_must_name_a_declared_phase():
    with pytest.raises(ValidationError, match="undefined phase 'ghost'"):
        WorkflowSpec(phases=[PhaseSpec(name="a", depends_on=["ghost"])])


def test_a_dependency_cycle_is_rejected():
    with pytest.raises(ValidationError, match="cycle"):
        WorkflowSpec(
            phases=[
                PhaseSpec(name="a", depends_on=["c"]),
                PhaseSpec(name="b", depends_on=["a"]),
                PhaseSpec(name="c", depends_on=["b"]),
            ]
        )


def test_skip_conditions_must_name_a_declared_phase_and_key():
    with pytest.raises(ValidationError, match="undefined phase 'ghost'"):
        WorkflowSpec(phases=[PhaseSpec(name="a", skip_conditions=["ghost.done"])])
    with pytest.raises(ValidationError, match=r"not '<phase>\.<key>'"):
        WorkflowSpec(phases=[PhaseSpec(name="a"), PhaseSpec(name="b", skip_conditions=["a"])])


def test_duplicate_tool_names_are_rejected():
    with pytest.raises(ValidationError, match="duplicate tool names: t"):
        AgentContract.model_validate(_minimal(tools=[{"name": "t"}, {"name": "t"}]))


def test_a_phase_may_only_require_declared_tools():
    raw = _minimal(tools=[{"name": "lookup"}], workflow={"phases": [{"name": "p", "required_tools": ["lookupp"]}]})
    with pytest.raises(ValidationError, match="undeclared tool 'lookupp'"):
        AgentContract.model_validate(raw)


def test_schema_version_defaults_to_one_and_rejects_unknown_versions():
    assert AgentContract.model_validate(_minimal()).schema_version == 1
    assert AgentContract.model_validate(_minimal(schema_version=1)).schema_version == 1
    with pytest.raises(ValidationError, match="unsupported schema_version 2"):
        AgentContract.model_validate(_minimal(schema_version=2))


def test_a_valid_dag_with_a_diamond_is_accepted():
    spec = WorkflowSpec(
        phases=[
            PhaseSpec(name="a"),
            PhaseSpec(name="b", depends_on=["a"]),
            PhaseSpec(name="c", depends_on=["a"]),
            PhaseSpec(name="d", depends_on=["b", "c"], skip_conditions=["b.skip"]),
        ]
    )
    assert [p.name for p in spec.phases] == ["a", "b", "c", "d"]


# ---------------------------------------------------------------------------
# prompt_description is the text the model actually sees for a tool
# ---------------------------------------------------------------------------


def test_prompt_description_folds_every_guidance_field_in_order():
    spec = ToolSpec(
        name="lookup",
        description="Look up reputation.",
        when_to_use=["after classifying", "for domains"],
        when_not_to_use=["for private IPs"],
        response_guidance="Zero detections is not proof of benign.",
    )
    assert spec.prompt_description() == (
        "Look up reputation.\n"
        "Use when: after classifying; for domains\n"
        "Do not use when: for private IPs\n"
        "Interpreting results: Zero detections is not proof of benign."
    )


def test_prompt_description_omits_empty_fields_without_blank_lines():
    assert ToolSpec(name="bare").prompt_description() == ""
    assert ToolSpec(name="d", description="Just a description.").prompt_description() == "Just a description."
    assert ToolSpec(name="u", when_to_use=["always"]).prompt_description() == "Use when: always"
    assert ToolSpec(name="n", when_not_to_use=["never"]).prompt_description() == "Do not use when: never"
    assert ToolSpec(name="g", response_guidance="read it").prompt_description() == "Interpreting results: read it"


def test_validation_messages_list_every_offender():
    """The message is what an author reads in `charter validate`; it must name everything wrong."""
    with pytest.raises(ValidationError, match="duplicate phase names: a, b"):
        WorkflowSpec(phases=[PhaseSpec(name="a"), PhaseSpec(name="b"), PhaseSpec(name="a"), PhaseSpec(name="b")])
    with pytest.raises(ValidationError, match="dependency cycle among phases: a, b, c"):
        WorkflowSpec(
            phases=[
                PhaseSpec(name="a", depends_on=["c"]),
                PhaseSpec(name="b", depends_on=["a"]),
                PhaseSpec(name="c", depends_on=["b"]),
            ]
        )
    with pytest.raises(ValidationError, match="duplicate tool names: t, u"):
        AgentContract.model_validate(_minimal(tools=[{"name": "t"}, {"name": "u"}, {"name": "t"}, {"name": "u"}]))
    with pytest.raises(ValidationError, match=r"unsupported schema_version 9; this release supports 1 \["):
        AgentContract.model_validate(_minimal(schema_version=9))
    with pytest.raises(
        ValidationError, match="phase 'p' requires undeclared tool 'x'; phase 'p' requires undeclared tool 'y'"
    ):
        AgentContract.model_validate(_minimal(workflow={"phases": [{"name": "p", "required_tools": ["x", "y"]}]}))


def test_prompt_description_joins_several_items_with_semicolons():
    spec = ToolSpec(name="t", when_not_to_use=["for IPs", "for hashes"], when_to_use=["a", "b"])
    assert spec.prompt_description() == "Use when: a; b\nDo not use when: for IPs; for hashes"
