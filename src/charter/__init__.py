"""Contract-driven, budgeted and auditable LLM agents.

An agent is declared as an ``AgentContract``: its identity, the problem it
solves, the boundaries it must respect, its tools, its workflow phases and its
output.  ``WorkflowExecutor`` runs the contract under per-phase timeouts, a
run-wide cost budget, input guardrails and an escalation policy, and records
every decision for audit.  ``EvaluationEngine`` checks the result against the
contract.

Examples:
    Load a contract and run it::

        import json

        from charter import AgentContract, AgentTask, BaseAgent, WorkflowExecutor

        contract = AgentContract.model_validate(json.load(open("contracts/ioc_triage.json")))


        class Triage(BaseAgent):
            async def execute(self, task):
                raise NotImplementedError  # WorkflowExecutor drives the phases


        executor = WorkflowExecutor(Triage(contract), max_cost=0.50)
        executor.register_handler("classify", classify)  # one handler per phase
        result = await executor.run(AgentTask(input_data={"indicator": "example.com"}))

    CLI usage::

        $ charter validate contracts/ioc_triage.json
        $ charter exports
"""

from importlib.metadata import PackageNotFoundError, version

from .agentic import ToolLoopResult, run_tool_loop
from .base import BaseAgent
from .boundaries import (
    BoundaryEvaluator,
    LLMBoundaryEvaluator,
    RuleBasedBoundaryEvaluator,
    is_unverified,
    split_findings,
)
from .confidence import calculate_weighted_confidence, check_human_review_threshold, get_confidence_level
from .context import (
    ContextBundle,
    ContextEngine,
    DynamicContextProvider,
    KnowledgeDocument,
    LearnedContextProvider,
    StaticContextProvider,
)
from .contracts import (
    AgentContract,
    Boundaries,
    BoundaryRule,
    DocumentRef,
    EscalationPolicy,
    Identity,
    OutputField,
    OutputSpec,
    PhaseSpec,
    ProblemFraming,
    ToolExample,
    ToolSpec,
    WorkflowSpec,
)
from .errors import (
    BoundaryViolationError,
    CharterError,
    ContextError,
    EvaluationError,
    InputGuardrailError,
    LLMError,
    LLMParseError,
    LLMValidationError,
    NonRetryableToolError,
)
from .evaluation import DecisionLogger, EvaluationCheck, EvaluationEngine, EvaluationResult, log_decisions
from .execution import WorkflowExecutor
from .guardrails import (
    ContentLengthGuardrail,
    GuardrailPipeline,
    InputGuardrail,
    PIIDetectionGuardrail,
    PromptInjectionGuardrail,
)
from .models import (
    AgentResult,
    AgentTask,
    ConfidenceFactors,
    DecisionRecord,
    EscalationRecord,
    PhaseResult,
)
from .regression import RegressionReport, RegressionRunner, Scenario, ScenarioResult
from .tools import ToolCall, ToolHandler, ToolRegistry, ToolResult
from .types import ConfidenceLevel, EscalationAction, EvaluationLevel, PhaseStatus, ToolTrustLevel, WorkflowMode

try:
    __version__ = version("charter")
except PackageNotFoundError:
    __version__ = "0+unknown"

__description__ = "A composable, provider-agnostic agent framework for LLM-driven security automation"

__all__ = [
    "AgentContract",
    "AgentResult",
    "AgentTask",
    "BaseAgent",
    "Boundaries",
    "BoundaryEvaluator",
    "BoundaryRule",
    "BoundaryViolationError",
    "CharterError",
    "ConfidenceFactors",
    "ConfidenceLevel",
    "ContentLengthGuardrail",
    "ContextBundle",
    "ContextEngine",
    "ContextError",
    "DecisionLogger",
    "DecisionRecord",
    "DocumentRef",
    "DynamicContextProvider",
    "EscalationAction",
    "EscalationPolicy",
    "EscalationRecord",
    "EvaluationCheck",
    "EvaluationEngine",
    "EvaluationError",
    "EvaluationLevel",
    "EvaluationResult",
    "GuardrailPipeline",
    "Identity",
    "InputGuardrail",
    "InputGuardrailError",
    "KnowledgeDocument",
    "LLMBoundaryEvaluator",
    "LLMError",
    "LLMParseError",
    "LLMValidationError",
    "LearnedContextProvider",
    "NonRetryableToolError",
    "OutputField",
    "OutputSpec",
    "PIIDetectionGuardrail",
    "PhaseResult",
    "PhaseSpec",
    "PhaseStatus",
    "ProblemFraming",
    "PromptInjectionGuardrail",
    "RegressionReport",
    "RegressionRunner",
    "RuleBasedBoundaryEvaluator",
    "Scenario",
    "ScenarioResult",
    "StaticContextProvider",
    "ToolCall",
    "ToolExample",
    "ToolHandler",
    "ToolLoopResult",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "ToolTrustLevel",
    "WorkflowExecutor",
    "WorkflowMode",
    "WorkflowSpec",
    "__description__",
    "__version__",
    "calculate_weighted_confidence",
    "check_human_review_threshold",
    "get_confidence_level",
    "is_unverified",
    "log_decisions",
    "run_tool_loop",
    "split_findings",
]
