# charter architecture

How charter is put together, and why each of its controls works the way it does.
For installation, a runnable quickstart and the project layout, see the
[README](../README.md).

## Why this exists

Security agents -- a triage analyst, a detection-rule writer, a reporting assistant -- have distinct purposes but shared needs: structured context, operating boundaries, confidence scoring, decision audit trails, and evaluation. charter extracts those shared concerns into a framework so each agent defines **what** it does (contract) while the framework handles **how** it runs (execution) and **how** it's judged (evaluation).

## The three layers

```
                    ┌──────────────────────────┐
                    │      Agent Contract       │  What the agent IS
                    │  identity, problem,       │  (static, version-controlled)
                    │  boundaries, tools,       │
                    │  workflow, output spec     │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │      Execution Layer      │  How it RUNS
                    │  workflow executor,       │  (async, phased, with context)
                    │  context engine,          │
                    │  LLM provider, guardrails │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │     Evaluation Layer      │  How it's JUDGED
                    │  structural checks,      │  (automated, pluggable)
                    │  heuristic checks,       │
                    │  regression scenarios     │
                    └──────────────────────────┘
```

## Contract: defining an agent

Every agent starts with an `AgentContract` -- a pure-data Pydantic model that captures the full specification. No runtime logic, serializable to JSON, diffable in version control.

Contracts validate strictly, because a control a contract declares only protects the run if it is actually read. Unknown keys are errors rather than silently dropped (a misspelt `must_not` is caught, not ignored), the models are frozen so a run cannot mutate the contract it is auditing, numeric limits have ranges, and phase and tool cross-references (`depends_on`, `skip_conditions`, `required_tools`) must resolve with no dependency cycle -- the same schedule the executor computes at run time, so `charter validate` and the run agree. An `AgentContract.schema_version` (default `1`) versions the schema itself, distinct from the agent's own `identity.version`.

| Component | What it defines | Why it matters |
|---|---|---|
| **Identity** | Name, role, guiding principles, version | Scopes the agent's persona and constrains behavior |
| **ProblemFraming** | Problem statement, scope, success criteria, failure modes | Persistent anchor -- prevents drift during execution |
| **Boundaries** | `must` rules, `must_not` rules, escalation triggers | Operating guardrails with rationale and context references |
| **Tools** | Name, trust level, when to use, when not to, examples, response guidance, input schema | Each tool is fully described so the LLM knows how to use it and interpret results. `ToolSpec.prompt_description()` folds the when-to-use guidance into what the model actually sees, and `resolved_schema()` yields the JSON Schema for its parameters |
| **WorkflowSpec** | Phases with dependencies, parallel groups, escalation policy | The decision-making methodology (e.g., OODA loop) |
| **OutputSpec** | Typed fields, required/optional | What the agent produces -- used for evaluation |

## Execution: running an agent

```
AgentTask (input_data, trace_id)
    │
    ▼
WorkflowExecutor
    │
    ├── builds context once (static + dynamic + learned)
    │
    ├── runs input guardrails (fail-closed) before any handler sees the task
    │
    ├── runs phases in order (pipeline) or agent-directed (autonomous)
    │   each phase:
    │     → calls a registered async handler
    │     → handler invokes LLM, tools, or logic
    │     → records decisions with confidence factors
    │     → enforces timeout + retries
    │
    ├── merges phase outputs into AgentResult
    │
    └── checks the merged output against the contract's boundaries (fail-closed)
```

**Boundary enforcement.** When a run would otherwise complete, the executor
checks the merged output against the contract's `must` / `must_not` rules via
the agent's `BoundaryEvaluator`. A rule that is checked and violated fails the
run and is listed in `AgentResult.boundary_violations`. A rule no evaluator
could judge -- a semantic rule under the default rule-based evaluator -- is not
silently passed: it is recorded in `unverified_boundaries` and sets
`needs_review`, because a boundary nobody verified is not one that held. This is
on by default; `WorkflowExecutor(enforce_boundaries=False)` skips it.

**Scheduling.** Pipeline mode computes execution waves as a topological sort
over `depends_on`. `parallel_group` declares *concurrency*, not *sequence*:
two phases sharing a group run together only if neither depends on the other,
and a phase is never scheduled ahead of something it depends on. A dependency
cycle or a dependency naming an undeclared phase fails the run before any
phase executes, rather than stranding phases silently.

**Autonomous mode** delegates phase choice to `BaseAgent.select_next_phase`,
which receives the available phases, the set already executed, and all prior
outputs. Override it to branch on what earlier phases found. The default
implementation returns the first phase whose dependencies are satisfied,
reproducing contract order.

**Failure and skip semantics.** A failed or timed-out phase fails the run
whether it ran sequentially or inside a parallel group, and in either workflow
mode. `SKIPPED` carries two distinct meanings, and only one is benign: a
`skip_conditions` match is a normal outcome that cascades to dependents and
leaves the run `COMPLETED`, while a dependency that could not be satisfied for
any other reason fails the run.

Autonomous mode is held to the same standard, because "the agent produced no
verdict" must never read as success:

| Autonomous outcome | Result |
|---|---|
| A phase fails or times out | `FAILED` — the run stops at the failure |
| `max_iterations` exhausted with phases unexecuted | `FAILED`, naming what never ran |
| `select_next_phase` returns `None` | `COMPLETED` — a deliberate, agent-directed stop |

The last row is why the cap and the hook are tracked separately: ending early on
purpose is a feature, while being cut off mid-run is not.

**Human time is not agent time.** A phase timeout bounds how long the *agent* may
work. An approval prompt blocks inside the handler, so without accounting for it
the operator's deliberation is charged to the phase budget, and a job approved
after minutes of reading is cancelled by a 180-second deadline.

Suspend the deadline **before** the wait and restore it after:

```python
executor.suspend_deadline("search")      # before asking
try:
    approved = await ask_the_operator()
finally:
    executor.resume_deadline("search", seconds_waited)
```

Crediting the time *afterwards* does not work, and fails in a particularly nasty
way: if the operator took longer than the deadline it has already fired, and
`asyncio.Timeout.reschedule` on an expired timeout raises `RuntimeError`. Inside
an approval callback that reads as a **denial** — so the framework refused the
job the operator had just approved. `note_pause` is retained for the
after-the-fact case and is a silent no-op once expired, never an exception,
because an exception there costs an approval.

Suspensions nest. Approvals for concurrent tool calls overlap, so only the
first `suspend_deadline` records the real deadline and only the last
`resume_deadline` restores it, credited by the longer of the reported wait and
the time the deadline was actually held. Without that, a second suspension
saved the already-extended deadline as the one to restore, and the phase was
left with an hour on its clock.

Both only ever extend, only by time actually waited, and are no-ops for a phase
with no live deadline — so neither grants unbounded machine runtime. `max_cost`
remains the spend bound. Internally the executor uses `asyncio.timeout` rather
than `wait_for` precisely because the former can be rescheduled mid-flight.

An interactive gate must also not block the event loop: `dispatch_all` runs tool
calls concurrently, and a bare `input()` inside a coroutine freezes all of them
behind the human. Prompt via `asyncio.to_thread`.

**A timeout is not total loss.** A handler cancelled by its phase timeout
cannot return, so on its own a phase that spent real tokens would report
`output={}` — indistinguishable from one that did nothing. `run_tools` hands
the loop a result object the executor keeps a reference to, and on timeout the
phase output is reconstructed from it, marked `partial: True`:

```python
{"partial": True, "summary": "...", "tools_used": [...], "iterations": 1}
```

The tokens are billed whether or not the loop finishes, so discarding the work
would be pure loss. `partial` is what keeps salvaged output from being mistaken for a
completed phase. Callers can pass their own `ToolLoopResult` to `run_tool_loop`
via `result=` to get the same guarantee.

Note that a contract can declare a per-phase `timeout_seconds` and a
workflow-wide `max_iterations` that contradict each other. Each round-trip
re-sends the whole history, so it takes ~10s and grows; a phase declaring 15
iterations inside a 30s timeout can only ever afford three. Pass an explicit
`max_iterations` to `run_tools` sized to the phase timeout so the loop stops
cleanly rather than being cancelled mid-call.

Resist raising a timeout just because a phase hit its cap. More round-trips are
not automatically better output: a model given room to iterate against a check
that rewards fitting the one example in front of it (a sample, a test case, a
single indicator) will keep trading general signals for specific ones. Nothing in
the loop measures generalization, so the cap can be doing quality work, not just
cost work. Measure before raising it.

**Model-authored fields are unverified assertions.** A model can report that it
used a technique, avoided a pitfall, or produced a number, and structural
evaluation will pass, because presence and type are fine. Register heuristics
that check those claims against artifacts the run actually produced -- the
output a tool validated, the count a tool returned -- and select reported values
from those artifacts rather than accepting the model's restatement. Keep such
checks deliberately partial: a claim a heuristic cannot interpret should never be
reported as false, since a check that guesses gets ignored.

**A tool call is not a measurement.** Recording only `(name, input, ok)` proves a
tool *ran*, never that a reported value *came from* it. Parse values from a tool's
full result at capture time, never from a truncated excerpt, and treat "the
measuring tool never completed" as a failure of the phase whose purpose was the
measurement -- not as a pass with nothing to object to.

**Telemetry.** On the mediated path (`WorkflowExecutor(llm=, tools=)`) the
executor owns the LLM call and records token and cost usage itself, so
`max_cost` sees real spend and halts a tool loop mid-flight. The budget is
cumulative across a run, not per phase — a phase starts from what the run has
already spent, so N phases cannot each consume the full limit. That includes
phases running at the same time in one parallel wave: the executor tracks the
spend of every phase still in flight, so siblings see each other's costs
rather than each drawing on the full remainder. Each running phase can still
overshoot by one call, since a call's cost is unknowable until it returns.

One executor runs one task at a time. The budget, deadlines and in-flight state
are per run, so concurrent `run()` calls on the same executor are serialised;
build an executor per task to run tasks in parallel.

Costs come from `MODEL_PRICES` in `llm/bedrock.py`: Anthropic's first-party
list prices, with cache reads and writes priced at their own rates. Bedrock is
priced by AWS and can differ, so pass `BedrockLLM(prices=...)` with the rates
your account is actually billed; `max_cost` is only as accurate as that table.
An unknown model falls back to a default rate and logs a warning.

A handler doing its own invocation calls
`PhaseResult.record_llm_response(response)` to report usage. Spend it declines to
report stays invisible to the budget, which makes cost accounting advisory
rather than a control. `require_mediated_llm=True` closes that:

```python
executor = WorkflowExecutor(agent, llm=provider, tools=registry,
                            max_cost=0.50, require_mediated_llm=True)
```

Any phase that finishes having reported no spend at all then *fails*, with a
diagnostic pointing at `prior["_tools"]`. It demands visibility, not a specific
call path — a handler that invokes a provider directly and reports the usage
passes. It is opt-in because a legitimate pure-logic phase also reports nothing,
and it refuses to construct without an `llm=` to mediate rather than silently
enforcing nothing.

## Tools: from declaration to execution

A contract declares what a tool is; a `ToolRegistry` binds those names to async
callables and runs them.

```python
registry = ToolRegistry(
    contract=contract,
    approval_callback=ask_the_analyst,          # optional human gate
    require_approval_at={ToolTrustLevel.UNTRUSTED, ToolTrustLevel.LOW},
)
registry.register("lookup_reputation", lookup_reputation)

executor = WorkflowExecutor(agent, llm=provider, tools=registry)

async def adjudicate(task, phase_result, prior):
    loop = await prior["_tools"](system_prompt, f"Triage indicator {task.input_data['indicator']}")
    return {"verdict": loop.text}
```

`run_tool_loop` invokes the model, dispatches whatever tools it asks for,
feeds the results back, and repeats until it stops asking.
`ToolRegistry.validate_against(contract)` reports declared-but-unbound tools,
and only registered tools are offered to the model -- advertising an
unimplemented tool invites a call that can only fail.

**The offer is the authorisation.** The loop dispatches only tools it offered
the model; a call naming any other tool -- one withheld by `require_schema`,
or registered but never declared -- comes back as an error result without
running. The loop also passes the offered specs to `dispatch_all`, so a
registry built without a contract still applies their trust levels, timeouts
and retry limits. When `max_tool_calls` cuts a batch short, the calls it drops
are answered with error results in the history, because providers such as
Bedrock reject a turn whose tool results don't match the previous turn's
calls.

### Where tool schemas come from

A tool's `input_schema` is the JSON Schema for its parameters — what tells the
model which arguments to send. These are **taken from wherever the tool is
actually implemented**, never authored from the tool's prose description,
because a plausible-but-wrong schema is worse than none: it directs the model to
build calls that fail at the handler, or succeed with parameters nobody
intended.

**Preferred source: the MCP server itself.** An MCP server describes its own
tools — `tools/list` returns each name, description, and JSON Schema — so it is
authoritative by construction and cannot drift from the implementation.
`MCPStdioClient.list_tools()` reads that reply and `MCPToolAdapter` converts each
descriptor into a `ToolSpec`. Naming contract tools after the server's tools
keeps that a name-for-name match with no mapping table.

**Fallback source: the handler's own parameters.** For a tool implemented
locally, the implementation is the authoritative source. Where neither exists,
leave the schema unset: `resolved_schema()` then returns the permissive
fallback. `tests/test_tool_schemas.py` pins exactly which shipped tools are
unspecified, so filling one in — or silently losing one — has to be a deliberate
edit. It also checks the mistake hand-editing actually produces: a `required`
entry naming a property the schema never defines.

Two consequences of an unfilled schema:

- The model has no parameter guidance and will guess argument names.
- Nothing constrains the shape of the input a handler receives, which makes
  handler-side validation load-bearing for exactly those tools.

`ToolRegistry(require_schema=True)` withholds under-specified tools from the
model rather than letting it guess, and the tool loop refuses a call to any tool
it did not offer. Calling `registry.dispatch` directly bypasses the offer, so
gating execution itself is what trust levels and the approval callback are for.

**What the framework enforces**

| Declared on `ToolSpec` | Enforced by the registry |
|---|---|
| `timeout_seconds` | `asyncio.wait_for` per attempt, so a hung tool can't stall the agent |
| `retry_limit` | Retries a failing tool up to the limit. **Defaults to 0**: a timeout cancels only the caller's side, so a retry can repeat a side effect. A handler raising `NonRetryableToolError` (`MCPToolError` for an MCP `isError`) is never retried |
| `trust_level` | Gated against `require_approval_at`; **fails closed** when approval is required and no callback is configured, when the callback raises, and when it returns anything other than exactly `True`. A tool with no declared `ToolSpec` is treated as `UNTRUSTED` |

Approval can also be required by exact name via `require_approval_for={"create_ticket"}`.
That exists because a trust level says how much to believe a tool's *output*, not
whether it mutates state — a read-only enrichment and a job-creating write can
share one. Either way approval is evaluated **before** the tool's
`timeout_seconds` and outside its retry loop, which is what makes an interactive
gate viable: gating by wrapping the handler instead puts the prompt inside the
timeout, so the operator gets the tool's timeout to answer and the retry then
re-prompts for the same decision.

Every failure -- unknown tool, denied approval, timeout, handler exception --
returns a `ToolResult` with `is_error=True` rather than raising, so the model
can correct itself and one broken tool can't abort a run.

**Trust boundaries.** Tool dispatch is a name lookup against explicitly
registered callables: no dynamic import, attribute lookup, or evaluation, so an
LLM-chosen name can only ever select something the application registered.
Beyond that:

- **Tool inputs are untrusted** -- produced by a model that may be acting on
  attacker-controlled content. The registry passes them through unmodified;
  validating them is the handler's job.
- **Tool results are untrusted** -- they flow into the next prompt, which makes
  a tool that reads attacker-controlled data an indirect prompt-injection
  vector. Results are truncated (`max_result_chars`, default 100k) to bound
  context growth and cost; they are not sanitized. Apply boundary evaluation to
  tool output that will influence a verdict.
- **The loop is bounded on three axes** -- `max_iterations`, optional
  `max_tool_calls`, and a cost-budget check each iteration -- so an injected
  tool result cannot drive unbounded spend.

### Binding tools from an MCP server

`ToolRegistry` is bring-your-own: a contract declares tool *names*, and something
has to bind them to implementations. `MCPStdioClient` does that from an MCP
server, which is authoritative for both the schema and the behaviour of its
tools — so no per-tool REST client is hand-written and nothing about a
third-party response shape is guessed:

```python
async with MCPStdioClient(["your-mcp-server"], env={"API_TOKEN": token}) as mcp:
    registry = ToolRegistry(contract=contract, require_schema=True)
    registry.register_all(mcp.handlers_for(contract.tool_names()))
```

Only names the contract declares are bound, so a server exposing extra tools
cannot widen what the agent can reach. A tool that fails comes back as
`is_error=True` for the model to react to. The server is spawned from an argv
list with no shell, so neither a tool name nor an argument chosen by a model can
become a shell command.

The response reader raises its stream buffer to 16 MiB: a real tool result — a
search over many matches, say — easily exceeds asyncio's 64 KiB default, and
`readline` raising `LimitOverrunError` mid-read corrupts the stream. A line past
even that ceiling is refused with a clear error rather than silently truncated,
since after an overrun the stream position is undefined and the session cannot be
trusted to re-frame the next reply.

Credentials a server needs belong in its environment: pass them to the
subprocess, and never print, persist, or put them in a prompt.

### The Bedrock tool binding

`BedrockLLM` implements `ToolLLMProvider`, so `WorkflowExecutor(llm=, tools=)`
works end to end against AWS. The Converse wire format was read from the
botocore service model for `bedrock-runtime` and confirmed against live calls —
not transcribed from prose. The details that bite:

| Concern | Shape |
|---|---|
| Request | `toolConfig.tools[].toolSpec`, with the JSON Schema nested one level deeper under **`inputSchema.json`** |
| Tool call | a `toolUse` block carrying `toolUseId`, `name`, and an `input` dict that arrives **already parsed** |
| Tool result | a `toolResult` block whose `content` is a **list** of blocks, with `status` of exactly `"success"` or `"error"` |
| `stopReason` | literally `"tool_use"`, so it needs no normalization |
| Assistant echo | **mandatory** — the turn carrying the `toolUse` blocks must be echoed back verbatim |

That last one is load-bearing: Bedrock matches `toolResult` blocks against the
previous turn's `toolUse` blocks, and a reconstructed assistant message fails
with `ValidationException: The number of toolResult blocks ... exceeds the number
of toolUse blocks of previous turn`. `build_history` therefore echoes
`response.raw["output"]["message"]` unmodified.

Because `run_tool_loop` passes `history=[]` on the first round trip, the provider
carries the messages it sent on the response (`_charter_request_messages`) so
`build_history` can extend the real exchange rather than emitting a `messages`
list that opens on an assistant turn — also rejected.

Offline tests in `tests/test_bedrock_tools.py` pin every one of those shapes. A
mock cannot prove AWS accepts them, so `tests/test_bedrock_live.py` covers the
same ground against real Bedrock; it is skipped unless `CHARTER_LIVE_BEDROCK=1`,
keeping CI offline and credential-free:

```bash
CHARTER_LIVE_BEDROCK=1 uv run pytest tests/test_bedrock_live.py -v
```

Cache tokens (`cacheReadInputTokens`, `cacheWriteInputTokens`) are excluded from
`inputTokens` by Bedrock. They are counted back in as input tokens and priced at
their own rates -- about 0.1x the input rate for reads and 1.25x for writes,
unless the price table says otherwise -- so a cache-enabled call reports what
it actually cost.

## Confidence, escalation and context

**Confidence.** `PhaseResult.confidence` is derived from the decisions
recorded on that phase unless the handler sets it explicitly, and
`AgentResult.overall_confidence` averages the completed phases that scored
themselves. A caller who assigns `overall_confidence` directly keeps their
value. Escalation only fires on a phase that actually reported confidence, so
an unscored phase does not escalate on its 0.0 default. NaN and infinite
scores count as 0.0 confidence and always escalate: `min(1.0, nan)` is `1.0`,
so a plain clamp would read a broken scorer as certainty.

**Confidence scoring** is a weighted average over five factors -- signal
strength (0.30), corroboration (0.25), data completeness (0.20), historical
accuracy (0.15) and boundary compliance (0.10) -- mapped to discrete levels
from `very_high` to `very_low`.

**Escalation acts.** After every completed phase, in both pipeline and
autonomous mode, a score below `EscalationPolicy.threshold` applies the
policy. `HALT` stops the run with status `ESCALATED`; every other action lets
it finish but sets `AgentResult.needs_review`, so a caller cannot mistake an
escalated run for a clean one.

**Retries start clean.** A phase retry keeps the failed attempt's spend, which
was real, but clears its output, decisions and confidence, so they cannot
skew the retry's score. A `TimeoutError` raised by the handler itself is
treated as a failure, not as the phase running out of time.

**Context engine** assembles a `ContextBundle` from three tiers:

- **Static** -- reference docs and domain knowledge
- **Dynamic** -- per-task enrichments fetched at runtime
- **Learned** -- lessons from past decisions (SQLite + FTS5)

`ContextEngine(max_tokens=...)` becomes the bundle's default budget for
`render()`, which takes documents in priority order, truncates the one that
crosses the budget and drops the rest.
A document with no `token_estimate` is counted by its words, so it cannot
slip past the budget.

## Evaluation: judging results

The `EvaluationEngine` validates an `AgentResult` against its contract:

- **Structural checks** (built-in): required fields present, all phases executed, confidence in range, output types match
- **Heuristic checks** (pluggable): domain-specific rules you register, e.g. "malicious verdict requires >= 2 corroborating signals"
- **Regression scenarios**: input + expected output + confidence range. Run a suite against the agent, get a pass/fail report with timing

## Decision audit trail

Every decision is recorded in a `DecisionRecord`:

```
DecisionRecord
  ├── agent_id, task_id, trace_id, phase, timestamp
  ├── decision (what was decided)
  ├── rationale (why)
  ├── confidence + confidence_factors
  ├── tools_used, context_refs
  └── correction, correction_rationale, reviewed_by  (human feedback)
```

Trace IDs propagate from `AgentTask` through every phase, decision, and LLM call -- one ID reconstructs the full execution path.

Corrected decisions feed back into the learned context tier. The executor retrieves lessons for every run, by `task.metadata["lesson_query"]` when set or otherwise by the text of the task's input, and passes them to handlers in `prior_outputs["_context"]`. `SQLiteLearnedProvider` prioritizes records with human corrections. It tokenises the query into quoted FTS5 terms, so input full of punctuation still matches, and update and delete triggers keep its full-text index consistent when a decision is replaced.

## Extension points

All extension points are `@runtime_checkable Protocol` types -- implement the methods, no inheritance required.

| Protocol | You implement | To provide |
|---|---|---|
| `LLMProvider` | `invoke()`, `invoke_json()` | Any LLM backend (Bedrock ships built-in) |
| `ToolLLMProvider` | `invoke_with_tools()`, `build_history()` | Model-driven tool calling. Separate from `LLMProvider` so a text-only backend stays valid. The provider owns *all* vendor translation — it converts `ToolSpec`s to its own tool format and parses its own tool-call blocks into `LLMResponse.tool_calls`, which is what keeps the loop provider-agnostic. `BedrockLLM` implements it |
| `StaticContextProvider` | `load_documents()` | Reference documents, loaded on every run |
| `DynamicContextProvider` | `fetch_context()` | Per-task enrichment data |
| `LearnedContextProvider` | `retrieve_lessons()` | Lessons from past decisions |
| `BoundaryEvaluator` | `evaluate()` | Output validation (rule-based + LLM-backed ship built-in). The executor runs it automatically on the final output (see *Boundary enforcement* above); handlers can also call `BaseAgent.check_boundaries_async()` directly, which the LLM evaluator requires from async code since its sync `evaluate()` refuses to block a running event loop. The default rule-based evaluator judges only rules with structured hints (`field:`, `keyword:`, `threshold:`, `type:`, `min_count:`) and reports the rest as *unverified*; the LLM evaluator fails closed -- an unreadable answer, an unanswered rule, or an outage on a rule the rule-based fallback cannot check is reported as a violation |
| `InputGuardrail` | `check()` | Input validation (prompt injection, PII, length ship built-in) |
| `DecisionLogger` | `log_decision()`, `log_evaluation()` | Audit persistence (`SQLiteLearnedProvider` ships built-in) |

Guardrails are opt-in at construction and fail closed once configured:

```python
executor = WorkflowExecutor(
    agent,
    guardrails=GuardrailPipeline([PromptInjectionGuardrail(), PIIDetectionGuardrail()]),
)
```

A violation aborts the run before context assembly or any handler call.
Guardrails walk the whole input -- nested lists, tuples, sets and dict keys
included -- so nesting cannot hide a string from them. For agents whose
inputs legitimately carry PII, such as email, use
`PIIDetectionGuardrail(block=False)` to log matches without blocking. The
built-in guardrails are lightweight pattern checks -- useful as defense in
depth, but `PromptInjectionGuardrail` is a small regex denylist and is not a
reliable defense against a determined injection attempt. Treat it as one layer,
not the boundary.

`BaseAgent` also exposes one override hook that is not a Protocol:

| Hook | Override to |
|---|---|
| `select_next_phase(available, executed, completed)` | Direct phase order in `AUTONOMOUS` mode; return `None` to end the run. Defaults to first-dependency-satisfied. |

## What's next

- **Mediation by default** -- `require_mediated_llm=True` makes unreported spend an error, but it is off by default, so the permissive path still exists for callers who have not opted in. Making it the default is a breaking change worth making once the flag has seen use. Both paths are pinned by tests in `tests/test_executor_integration.py`.
- **Extended thinking** -- thinking support in the Bedrock provider. Converse takes the configuration through `additionalModelRequestFields`; `BedrockLLM` currently reads only the text blocks of a response and skips reasoning blocks.
- **Context compaction** -- scheduled process that synthesizes corrected decisions into updated context bundles, closing the learning loop.
- **Subagent spawning** -- one agent spawning a child with different prompt/tools/context.
