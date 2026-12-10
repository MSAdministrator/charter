"""Shared fixtures for charter tests."""

from __future__ import annotations

import pytest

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
from charter.models import AgentTask, ConfidenceFactors
from charter.types import ConfidenceLevel, EscalationAction, ToolTrustLevel, WorkflowMode


@pytest.fixture
def sample_identity() -> Identity:
    return Identity(
        name="test-agent",
        role="unit-test",
        description="Agent used in unit tests",
        guiding_principles=["Be deterministic", "Always validate"],
        version="0.1.0",
    )


@pytest.fixture
def sample_problem() -> ProblemFraming:
    return ProblemFraming(
        statement="Classify inbound messages as malicious or benign",
        scope="Email messages with metadata",
        success_criteria=["Accuracy >= 95%", "Latency < 2s"],
        failure_modes=["False negative on credential harvesting"],
    )


@pytest.fixture
def sample_contract(sample_identity, sample_problem) -> AgentContract:
    return AgentContract(
        identity=sample_identity,
        problem=sample_problem,
        boundaries=Boundaries(
            must=[BoundaryRule(rule="Provide rationale for every verdict")],
            must_not=[BoundaryRule(rule="Access external URLs directly")],
            escalation_triggers=["confidence < 0.4"],
        ),
        tools=[
            ToolSpec(
                name="header_analysis",
                description="Analyze email headers",
                trust_level=ToolTrustLevel.HIGH,
                when_to_use=["Always run first"],
                timeout_seconds=10.0,
            ),
            ToolSpec(
                name="url_scan",
                description="Scan URLs in message body",
                trust_level=ToolTrustLevel.MODERATE,
            ),
        ],
        workflow=WorkflowSpec(
            mode=WorkflowMode.PIPELINE,
            methodology="OODA loop",
            phases=[
                PhaseSpec(name="observe", description="Gather signals", required_tools=["header_analysis"]),
                PhaseSpec(name="orient", description="Correlate signals", depends_on=["observe"]),
                PhaseSpec(name="decide", description="Make verdict", depends_on=["orient"]),
                PhaseSpec(name="act", description="Emit result", depends_on=["decide"]),
            ],
            max_iterations=4,
            escalation_policy=EscalationPolicy(
                threshold=0.5,
                confidence_level=ConfidenceLevel.LOW,
                action=EscalationAction.REQUEST_REVIEW,
            ),
        ),
        output=OutputSpec(
            description="Verdict with rationale",
            fields=[
                OutputField(name="verdict", type="str", required=True),
                OutputField(name="confidence", type="float", required=True),
                OutputField(name="rationale", type="str", required=True),
            ],
        ),
    )


@pytest.fixture
def sample_task() -> AgentTask:
    return AgentTask(
        agent_id="test-agent@0.1.0",
        input_data={"message_id": "msg-001", "subject": "Urgent: verify your account"},
        context={"tenant_id": "t-123"},
    )


@pytest.fixture
def high_confidence_factors() -> ConfidenceFactors:
    return ConfidenceFactors(
        signal_strength=0.95,
        corroboration=0.90,
        data_completeness=0.85,
        historical_accuracy=0.92,
        boundary_compliance=1.0,
    )


@pytest.fixture
def low_confidence_factors() -> ConfidenceFactors:
    return ConfidenceFactors(
        signal_strength=0.3,
        corroboration=0.2,
        data_completeness=0.4,
        historical_accuracy=0.1,
        boundary_compliance=0.5,
    )
