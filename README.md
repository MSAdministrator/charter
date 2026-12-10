# charter

Contract-driven, budgeted and auditable LLM agents for security automation.

An agent is declared as a **contract**: who it is, the problem it solves, the
boundaries it must respect, the tools it may call, the phases it works through
and the output it must produce. charter runs that contract under hard limits
(per-phase timeouts, a run-wide cost budget, input guardrails, approval gates
and an escalation policy), records every decision for audit, and checks the
result against the contract.

It separates three things that most agent code tangles together:

- **What an agent is**: an `AgentContract`, plain JSON under version control.
- **How it runs**: `WorkflowExecutor`, `ToolRegistry` and `run_tool_loop`.
- **How it's judged**: `EvaluationEngine`, `RegressionRunner` and the decision audit trail.

## Features

- **Declarative contracts.** Identity, boundaries (`must` / `must_not` rules),
  tools with JSON Schemas and trust levels, phased workflows, escalation
  policy and typed output, validated by Pydantic.
- **Controls that fail closed.**
  - The cost budget is shared across concurrently running phases and halts a
    tool loop mid-flight.
  - Tools with no declared spec are treated as untrusted.
  - A tool the model was not offered cannot be called.
  - An approval callback must return exactly `True`.
  - Unreadable boundary-check answers count as violations.
  - A run's output is checked against the contract's boundaries. A violation
    fails the run; a rule no evaluator could judge flags it for review.
  - Contracts validate strictly: a misspelt key is an error, not a dropped
    guardrail, and every phase and tool reference must resolve.
  - An MCP server gets a minimal environment, not this process's credentials.
- **Pipeline and autonomous workflows.** Phases run in dependency order with
  parallel groups, or in an order the agent chooses within `max_iterations`.
- **Escalation that acts.** A low-confidence phase either halts the run
  (`HALT` → `ESCALATED`) or flags it for review (`needs_review`).
- **Model-driven tool use.** A provider-agnostic tool loop, an AWS Bedrock
  provider, and an MCP stdio client that binds a server's tools to a contract.
- **Human-in-the-loop timing.** Time spent waiting on an approval is not
  charged to the phase's timeout, including when approvals overlap.
- **Audit and learning.** Every decision is a `DecisionRecord` with rationale,
  confidence factors and trace ID. Human corrections flow back as lessons
  through a SQLite + FTS5 store.
- **Evaluation.** Structural checks against the contract, pluggable
  heuristics, and scenario-based regression runs.

## Requirements

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/) for development
- `boto3`, only for the Bedrock provider (the `bedrock` extra)

The core depends only on `pydantic`.

## Installation

charter is not published to PyPI yet. Install it from a checkout:

```bash
uv pip install -e ".[bedrock]"   # or without [bedrock] for the core only
```

## Quickstart

This runs the example contract with stub handlers. It needs no LLM and no
network.

```python
import asyncio
import json
from pathlib import Path

from charter import AgentContract, AgentResult, AgentTask, BaseAgent, EvaluationEngine, WorkflowExecutor

contract = AgentContract.model_validate(json.loads(Path("contracts/ioc_triage.json").read_text()))


class Triage(BaseAgent):
    async def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError("WorkflowExecutor drives the phases")


agent = Triage(contract)
executor = WorkflowExecutor(agent, max_cost=0.50)


async def classify(task, phase, prior):
    return {"indicator_type": "domain"}


async def enrich(task, phase, prior):
    return {"reputation": {"detections": 0, "first_seen": "2009-01-01"}}


async def adjudicate(task, phase, prior):
    agent.record_decision(phase, decision="benign", rationale="Long-established, no detections", confidence=0.9)
    return {}


async def decide(task, phase, prior):
    return {
        "verdict": "Benign",
        "confidence": "High",
        "reasoning": "No detections from any source; registered in 2009.",
        "one_liner": "Benign: established domain with no detections.",
    }


for name, handler in [("classify", classify), ("enrich", enrich), ("adjudicate", adjudicate), ("decide", decide)]:
    executor.register_handler(name, handler)

result = asyncio.run(executor.run(AgentTask(input_data={"indicator": "example.com"})))
evaluation = EvaluationEngine().evaluate(result, contract)

print(result.status, result.flat_output["verdict"], result.overall_confidence, evaluation.passed)
# completed Benign 0.9 True
```

### With a model and real tools

Give the executor a provider and a tool registry. Each handler can then run a
model-driven tool loop through `prior["_tools"]`, with spend recorded and
budgeted automatically:

```python
from charter import ToolRegistry, WorkflowExecutor
from charter.llm import BedrockLLM
from charter.providers import MCPStdioClient

async with MCPStdioClient(["your-mcp-server"], env={"API_TOKEN": token}) as mcp:
    registry = ToolRegistry(contract=contract, require_schema=True)
    registry.register_all(mcp.handlers_for(contract.tool_names()))

    executor = WorkflowExecutor(
        agent,
        llm=BedrockLLM(region="us-east-1"),
        tools=registry,
        max_cost=0.50,
        require_mediated_llm=True,  # a phase that hides its LLM spend fails
    )

    async def enrich(task, phase, prior):
        loop = await prior["_tools"](SYSTEM_PROMPT, f"Enrich {task.input_data['indicator']}")
        return {"summary": loop.text}
```

## Contracts

[`contracts/ioc_triage.json`](contracts/ioc_triage.json) is a complete example:
an indicator-of-compromise triage agent with six tools, four phases,
boundaries, an escalation policy and typed output. Validate any contract with
the CLI:

```bash
uv run charter validate contracts/ioc_triage.json
```

A few defaults worth knowing:

| Field | Default | Why |
|---|---|---|
| `ToolSpec.retry_limit` | `0` | A timeout cancels only the caller's side, so a retry can repeat a side effect. Opt in for tools that are safe to run twice. |
| `ToolSpec.trust_level` | `moderate` | A tool registered with no spec at all is treated as `untrusted`; one described only by an MCP server is `low`. |
| `WorkflowExecutor(enforce_boundaries=)` | `True` | The final output is checked against `must` / `must_not`. The default `RuleBasedBoundaryEvaluator` can only judge rules with structured hints (`field:`, `keyword:`, `threshold:`, `type:`, `min_count:`); a semantic rule is reported as unverified and sets `needs_review`. Use `LLMBoundaryEvaluator` to judge semantic rules. |
| `MCPStdioClient(inherit_env=)` | `False` | The server gets `PATH`, `HOME` and locale variables only. Pass what it needs with `env=`. |
| `AgentContract.schema_version` | `1` | Versions the contract schema, separately from the agent's own `identity.version`. |
| `EscalationPolicy.action` | `request_review` | `halt` stops the run as `ESCALATED`; every other action sets `needs_review`. |
| `PIIDetectionGuardrail(block=)` | `True` | Pass `block=False` for agents whose inputs legitimately carry PII, such as email. |

## Public API

| Module | Purpose | Key exports |
|---|---|---|
| `contracts` | Declarative agent specifications | `AgentContract`, `Identity`, `ProblemFraming`, `Boundaries`, `ToolSpec`, `PhaseSpec`, `WorkflowSpec`, `EscalationPolicy`, `OutputSpec` |
| `models` | Runtime data | `AgentTask`, `AgentResult`, `PhaseResult`, `DecisionRecord`, `ConfidenceFactors`, `EscalationRecord` |
| `types` | Shared enums | `PhaseStatus`, `WorkflowMode`, `ConfidenceLevel`, `ToolTrustLevel`, `EscalationAction`, `EvaluationLevel` |
| `base` | Abstract agent | `BaseAgent` |
| `execution` | Workflow executor | `WorkflowExecutor` |
| `tools` | Tool dispatch under contract limits | `ToolRegistry`, `ToolCall`, `ToolResult` |
| `agentic` | Model-driven tool loop | `run_tool_loop`, `ToolLoopResult` |
| `llm` | Provider protocols and AWS Bedrock | `LLMProvider`, `ToolLLMProvider`, `BedrockLLM`, `ModelPrice`, `invoke_validated` |
| `context` | Three-tier context engine | `ContextEngine`, `ContextBundle`, `KnowledgeDocument` |
| `confidence` | Weighted confidence scoring | `calculate_weighted_confidence`, `get_confidence_level` |
| `boundaries` | Output checks against `must` / `must_not` | `RuleBasedBoundaryEvaluator`, `LLMBoundaryEvaluator` |
| `guardrails` | Input checks before any model call | `GuardrailPipeline`, `PromptInjectionGuardrail`, `PIIDetectionGuardrail`, `ContentLengthGuardrail` |
| `evaluation` | Result checks against the contract | `EvaluationEngine`, `EvaluationResult` |
| `regression` | Scenario-based quality gating | `RegressionRunner`, `Scenario` |
| `errors` | Typed exceptions | `CharterError`, `LLMError`, `LLMParseError`, `NonRetryableToolError`, ... |
| `providers` | Integrations | `MCPStdioClient`, `MCPToolAdapter`, `SQLiteLearnedProvider` |

Everything above is exported from the top-level `charter` package, except
`llm` (import from `charter.llm`) and `providers` (from `charter.providers`),
which keeps provider code out of the core namespace. `charter exports` lists
the top-level exports.
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) explains how the pieces fit and
why each control works the way it does.

## Handling untrusted input

charter is built for agents that read attacker-controlled content, so it
treats three things as untrusted:

- **Model output.** A model can claim a technique it didn't use or a number no
  tool returned. Select reported values from tool results rather than
  accepting the model's restatement, and register evaluation heuristics that
  check its claims.
- **Tool inputs.** These are chosen by the model. `ToolRegistry` dispatches by
  name only (no dynamic import or evaluation) and passes inputs through
  unchanged, so validating them is the handler's job.
- **Tool results.** These flow into the next prompt, which makes any tool that
  reads attacker-controlled data an indirect prompt-injection vector. Results
  are size-bounded, not sanitized.

The built-in guardrails are lightweight pattern checks. They are defence in
depth, not a boundary: `PromptInjectionGuardrail` is a regex denylist and will
not stop a determined injection. Gate side-effecting tools with
`require_approval_for` or trust levels, and keep `max_cost` set.

Credentials belong in the environment: pass an MCP server exactly the
variables it needs through `env=`, and never put them in a contract or a
prompt. The server does not inherit this process's environment, so the AWS
credentials a run holds for Bedrock never reach a third-party tool server
unless you pass them.

## Examples

Four contracts ship under `contracts/`, and three come with a runnable example
under `examples/` that needs no model, network or credentials: each spawns a
small mock MCP server over stdio and drives the contract through the real
executor.

```bash
uv run python examples/alert_triage/run.py ALR-1001 --approve   # isolates the host
uv run python examples/alert_triage/run.py ALR-1003 --approve   # critical asset: deferred, halts
uv run python examples/detection_rule_review/run.py encoded_powershell   # real Sigma rule: promote
uv run python examples/detection_rule_review/run.py broad_powershell     # reject: fires on benign telemetry
uv run python examples/account_takeover/run.py alice@example.com --approve     # Okta takeover: suspends
uv run python examples/account_takeover/run.py carol@example.com               # benign travel login
```

| Contract | Mode | What it demonstrates |
|---|---|---|
| `ioc_triage.json` | autonomous | Enrichment tools with schemas, `think`, structured verdict output. |
| `alert_triage.json` | autonomous | `isolate_host` gated by `require_approval_for`; the operator's time at the prompt is not charged to the phase; a denial scores low and the `halt` policy stops the run as `ESCALATED`; the agent's own `select_next_phase` skips containment when nothing needs containing. |
| `detection_rule_review.json` | pipeline | `backtest` and `map_attack` share a `parallel_group` and run as one wave; a low-confidence assessment sets `needs_review`; `keyword:` and `field:` boundary hints are checked at the end of the run. |
| `account_takeover.json` | pipeline | A gated `suspend_user`; `skip_conditions` skip the suspend phase for a benign account; a break-glass/service account is deferred rather than suspended. |

The examples are grounded in real, public security data so they read like the
work they stand in for. The detection-rule-review example reviews real SigmaHQ
rules; the endpoint telemetry carries real Atomic Red Team and Caldera command
lines (so those rules genuinely match it); the account-takeover example uses the
Okta System Log schema from the AppOmni Event Maturity Matrix; and ATT&CK
technique lookups come from a curated MITRE ATT&CK subset. The vendored data and
its licences are documented in [`examples/data/ATTRIBUTION.md`](examples/data/ATTRIBUTION.md)
and regenerated by `examples/data/refresh.py`. A randomized alert feed generated by
[soc-faker](https://github.com/MSAdministrator/soc-faker) is also available via
`examples/data/generate_socfaker_feed.py` for variety and volume.

Each example takes `--bedrock` to let a model make the decisive phase's call
through the executor's tool loop, with spend recorded and budgeted. Each prints
the run as JSON: status, output, per-phase confidence, decisions, escalations,
boundary findings and cost. The mock servers are plain Python scripts built on
`examples/_mcp_stdio.py`, a small MCP stdio server you can copy to stub your own
tools.

## Evaluating agents

Charter is a controls framework, so its test suite is organised around whether
the controls hold, not just whether the code runs:

- **Control conformance** (`tests/test_control_conformance.py`): one adversarial
  case per control -- blown budget, an un-offered tool, a non-`True` approval, a
  boundary violation, injected input, a credential-leaking tool server -- each
  asserting the control fails closed. Green is a 100% fail-closed rate.
- **Properties** (`tests/test_properties.py`): invariants over generated inputs
  for the scheduler, the contract validator, the budget roll-up, the confidence
  clamp and the full-text query builder.
- **Scenario regression** (`examples/evaluate.py`): gold `Scenario` suites run
  through charter's own `RegressionRunner`, with `brier_score` and
  `expected_calibration_error` for calibration. Run `uv run python examples/evaluate.py`
  for the deterministic report, or `CHARTER_LIVE_BEDROCK=1 uv run python examples/evaluate.py --bedrock`
  to score a real model (needs AWS credentials; incurs a small Bedrock cost).
- **Model in the loop** (`tests/test_examples_bedrock_live.py`): runs each
  example with a real Bedrock model and asserts the controls still hold. Opt-in
  with `CHARTER_LIVE_BEDROCK=1`; skipped by default.
- **Mutation** (`make mutation-check`): a local mutation-score gate on the
  control modules, where a bug would hide.

## CLI

```bash
uv run charter validate contracts/ioc_triage.json   # validate a contract
uv run charter exports                              # list the public API
uv run charter --version
```

## Project layout

```
contracts/
  ioc_triage.json         # example contracts
  alert_triage.json
  detection_rule_review.json
  account_takeover.json
examples/
  _mcp_stdio.py           # minimal MCP stdio server for mocks
  data/                   # vendored real data: ATT&CK, Sigma rules, Okta events + ATTRIBUTION.md
  alert_triage/           # mock SOC + runner (approval gate, halt)
  detection_rule_review/  # Sigma backtester + runner (parallel wave, review)
  account_takeover/       # mock Okta + runner (skip_conditions, service-account guard)
docs/
  ARCHITECTURE.md         # design and rationale
src/charter/
  contracts.py            # AgentContract and its parts
  models.py               # runtime models
  types.py                # enums
  errors.py               # exception hierarchy
  base.py                 # BaseAgent
  execution.py            # WorkflowExecutor
  tools.py                # ToolRegistry
  agentic.py              # run_tool_loop
  context.py              # ContextEngine
  confidence.py           # confidence scoring
  boundaries.py           # boundary evaluation
  guardrails.py           # input guardrails
  evaluation.py           # result evaluation
  regression.py           # regression runner
  __main__.py             # CLI
  llm/
    provider.py           # provider protocols, invoke_validated
    bedrock.py            # AWS Bedrock provider and price table
  providers/
    mcp_client.py         # MCP stdio client
    mcp_adapter.py        # MCP tool descriptor <-> ToolSpec
    learned_store.py      # SQLite + FTS5 lesson store
tests/
```

## Development

```bash
make install     # uv sync
make check       # lockfile, pre-commit (gitleaks, ruff) and mypy
make test        # pytest
make coverage    # pytest with coverage
make lint        # ruff check
make format      # ruff format
make typecheck   # mypy (strict)
```

Install the hooks once with `uv run pre-commit install`. The live Bedrock tests
are skipped unless `CHARTER_LIVE_BEDROCK=1` is set.

## License

Not yet selected.
