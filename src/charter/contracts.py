"""Declarative agent specifications (contracts).

A contract is the static, version-controlled description of what an agent
is, what it can do, and how it should behave.  Contracts are pure data --
they carry no runtime logic and can be serialized to/from JSON or YAML.

Contracts are validated strictly.  Every control a contract declares -- a
boundary, a timeout, a budget -- only protects the run if it is actually read,
so a misspelt key is an error rather than a silently ignored field, numeric
limits must be in range, and cross-references between phases and tools must
resolve.  Contract models are frozen: a contract describes an agent, and
mutating it mid-run would make the audit trail describe a different one.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .types import ConfidenceLevel, EscalationAction, EvaluationLevel, ToolTrustLevel, WorkflowMode

#: Contract schema versions this release can load.
SUPPORTED_SCHEMA_VERSIONS: frozenset[int] = frozenset({1})


class ContractModel(BaseModel):
    """Base for every contract model: unknown keys are errors and values are frozen."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Identity(ContractModel):
    """Who the agent is -- a scoped persona that constrains behaviour."""

    name: str = Field(min_length=1)
    role: str = Field(min_length=1)
    description: str = ""
    guiding_principles: list[str] = Field(default_factory=list)
    version: str = Field(default="1.0.0", min_length=1)


class ProblemFraming(ContractModel):
    """The problem this agent exists to solve, used as a persistent anchor."""

    statement: str = Field(min_length=1)
    scope: str = ""
    success_criteria: list[str] = Field(default_factory=list)
    failure_modes: list[str] = Field(default_factory=list)


class ToolExample(ContractModel):
    """Concrete example of when and how to use (or not use) a tool."""

    scenario: str
    action: str
    rationale: str = ""


class ToolSpec(ContractModel):
    """Declarative description of a tool an agent may invoke."""

    name: str = Field(min_length=1)
    description: str = ""
    trust_level: ToolTrustLevel = ToolTrustLevel.MODERATE
    when_to_use: list[str] = Field(default_factory=list)
    when_not_to_use: list[str] = Field(default_factory=list)
    response_guidance: str = ""
    examples: list[ToolExample] = Field(default_factory=list)
    input_schema: dict[str, Any] | None = None
    schema_ref: str = ""
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    #: Opt-in.  A timeout cancels only the caller's side, so the tool may still
    #: complete; retrying repeats it and any side effect it had.  Raise only for
    #: tools that are safe to run twice.
    retry_limit: int = Field(default=0, ge=0)

    def resolved_schema(self) -> dict[str, Any]:
        """Return this tool's JSON Schema for the model.

        Prefers the structured ``input_schema``, falls back to parsing the
        legacy ``schema_ref`` string, and finally yields a permissive
        object schema so a tool with no declared parameters is still callable.
        """
        if self.input_schema is not None:
            return self.input_schema

        if self.schema_ref:
            import json

            try:
                parsed = json.loads(self.schema_ref)
            except (json.JSONDecodeError, TypeError):
                pass
            else:
                if isinstance(parsed, dict):
                    return parsed

        return {"type": "object", "properties": {}}

    def has_declared_schema(self) -> bool:
        """True when this tool's parameters are actually described.

        False means ``resolved_schema()`` is returning the permissive fallback,
        so the model has no parameter guidance and nothing constrains the shape
        of the input a handler receives.
        """
        schema = self.resolved_schema()
        return bool(schema.get("properties"))

    def prompt_description(self) -> str:
        """Description enriched with the contract's usage guidance.

        A contract carries when-to-use / when-not-to-use guidance that would
        otherwise never reach the model.  Folding it into the tool description
        is what makes those fields load-bearing.
        """
        parts = [self.description] if self.description else []
        if self.when_to_use:
            parts.append("Use when: " + "; ".join(self.when_to_use))
        if self.when_not_to_use:
            parts.append("Do not use when: " + "; ".join(self.when_not_to_use))
        if self.response_guidance:
            parts.append("Interpreting results: " + self.response_guidance)
        return "\n".join(parts)


class BoundaryRule(ContractModel):
    """A single boundary constraint with optional context references."""

    rule: str = Field(min_length=1)
    rationale: str = ""
    context_refs: list[str] = Field(default_factory=list)


class Boundaries(ContractModel):
    """Operating boundaries -- the guardrails that define what the agent must and must not do."""

    must: list[BoundaryRule] = Field(default_factory=list)
    must_not: list[BoundaryRule] = Field(default_factory=list)
    escalation_triggers: list[str] = Field(default_factory=list)


class EscalationPolicy(ContractModel):
    """What to do when confidence drops below a threshold."""

    threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel = ConfidenceLevel.LOW
    action: EscalationAction = EscalationAction.REQUEST_REVIEW
    message_template: str = ""


class PhaseSpec(ContractModel):
    """Specification for a single phase within a workflow."""

    name: str = Field(min_length=1)
    description: str = ""
    required_tools: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    retry_limit: int = Field(default=0, ge=0)
    depends_on: list[str] = Field(default_factory=list)
    parallel_group: int | None = None
    skip_conditions: list[str] = Field(default_factory=list)


class WorkflowSpec(ContractModel):
    """The decision-making workflow the agent follows."""

    mode: WorkflowMode = WorkflowMode.PIPELINE
    methodology: str = ""
    phases: list[PhaseSpec] = Field(default_factory=list)
    max_iterations: int = Field(default=10, ge=1)
    escalation_policy: EscalationPolicy = Field(default_factory=EscalationPolicy)

    @model_validator(mode="after")
    def _phases_form_a_dag(self) -> WorkflowSpec:
        """Phase names are unique and every reference resolves without a cycle."""
        problems = phase_graph_problems(self.phases)
        if problems:
            raise ValueError("; ".join(problems))
        return self


def _duplicates(names: list[str]) -> list[str]:
    """Names that appear more than once, sorted."""
    return sorted({n for n in names if names.count(n) > 1})


def phase_graph_problems(phases: list[PhaseSpec]) -> list[str]:
    """Why a list of phases is not a schedulable workflow; empty when it is.

    Checks that names are unique, that ``depends_on`` and ``skip_conditions``
    reference declared phases, that no phase depends on itself, and that the
    dependencies contain no cycle.  The executor computes the same schedule at
    run time; checking here means ``charter validate`` and the run agree on
    what a valid contract is.
    """
    names = [p.name for p in phases]
    duplicates = _duplicates(names)
    if duplicates:
        return [f"duplicate phase names: {', '.join(duplicates)}"]

    declared = set(names)
    problems: list[str] = []
    for spec in phases:
        for dep in spec.depends_on:
            if dep == spec.name:
                problems.append(f"phase '{spec.name}' depends on itself")
            elif dep not in declared:
                problems.append(f"phase '{spec.name}' depends on undefined phase '{dep}'")
        for condition in spec.skip_conditions:
            phase_name, _, key = condition.partition(".")
            if not key:
                problems.append(f"phase '{spec.name}' skip condition {condition!r} is not '<phase>.<key>'")
            elif phase_name not in declared:
                problems.append(f"phase '{spec.name}' skip condition names undefined phase '{phase_name}'")
    if problems:
        return problems

    remaining = {p.name: set(p.depends_on) for p in phases}
    while remaining:
        ready = [name for name, deps in remaining.items() if not deps]
        if not ready:
            return [f"dependency cycle among phases: {', '.join(sorted(remaining))}"]
        for name in ready:
            del remaining[name]
        for deps in remaining.values():
            deps.difference_update(ready)
    return []


def contract_reference_problems(schema_version: int, tools: list[ToolSpec], phases: list[PhaseSpec]) -> list[str]:
    """Why a contract's cross-references do not resolve; empty when they do."""
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        supported = ", ".join(str(v) for v in sorted(SUPPORTED_SCHEMA_VERSIONS))
        return [f"unsupported schema_version {schema_version}; this release supports {supported}"]

    names = [t.name for t in tools]
    duplicates = _duplicates(names)
    if duplicates:
        return [f"duplicate tool names: {', '.join(duplicates)}"]

    declared = set(names)
    return [
        f"phase '{phase.name}' requires undeclared tool '{tool}'"
        for phase in phases
        for tool in phase.required_tools
        if tool not in declared
    ]


class OutputField(ContractModel):
    """A single field in the expected output schema."""

    name: str = Field(min_length=1)
    type: str = "str"
    required: bool = True
    description: str = ""


class OutputSpec(ContractModel):
    """What the agent is expected to produce."""

    description: str = ""
    fields: list[OutputField] = Field(default_factory=list)
    json_schema: dict[str, Any] | None = None


class DocumentRef(ContractModel):
    """Reference to a knowledge document the agent should consult."""

    name: str = Field(min_length=1)
    source: str = ""
    description: str = ""
    priority: int = 0


class AgentContract(ContractModel):
    """Complete declarative specification for an agent.

    This is the single source of truth for what the agent is, what it can do,
    and how it should behave.  Everything here is static and version-controlled;
    runtime state lives in AgentTask / AgentResult.
    """

    #: Version of the contract schema itself, distinct from the agent's
    #: ``identity.version``.  Lets a future release load old contracts knowingly.
    schema_version: int = 1
    identity: Identity
    problem: ProblemFraming
    boundaries: Boundaries = Field(default_factory=Boundaries)
    tools: list[ToolSpec] = Field(default_factory=list)
    workflow: WorkflowSpec = Field(default_factory=WorkflowSpec)
    output: OutputSpec = Field(default_factory=OutputSpec)
    documentation: list[DocumentRef] = Field(default_factory=list)
    evaluation_level: EvaluationLevel = EvaluationLevel.FULL
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _references_resolve(self) -> AgentContract:
        """Tool names are unique, phases require only declared tools, and the schema version is supported."""
        problems = contract_reference_problems(self.schema_version, self.tools, self.workflow.phases)
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def agent_id(self) -> str:
        """The agent's ``name@version`` identifier."""
        return f"{self.identity.name}@{self.identity.version}"

    def tool_names(self) -> list[str]:
        """Names of the declared tools, in declaration order."""
        return [t.name for t in self.tools]

    def get_tool(self, name: str) -> ToolSpec | None:
        """The declared tool with this name, or ``None``."""
        return next((t for t in self.tools if t.name == name), None)

    def phase_names(self) -> list[str]:
        """Names of the workflow's phases, in declaration order."""
        return [p.name for p in self.workflow.phases]

    def required_tools_for_phase(self, phase_name: str) -> list[str]:
        """Tools the named phase requires; empty for an unknown phase."""
        phase = next((p for p in self.workflow.phases if p.name == phase_name), None)
        return phase.required_tools if phase else []
