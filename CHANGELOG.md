# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Breaking

- Contracts validate strictly. Unknown keys are errors (a misspelt `must_not`
  used to be silently dropped), contract models are frozen, timeouts must be
  positive, `retry_limit` non-negative, `threshold` within `[0, 1]`,
  `max_iterations` at least 1, and names non-empty. Phase names and tool names
  must be unique; `depends_on`, `skip_conditions` and `required_tools` must
  reference declared phases and tools; dependency cycles are rejected. A new
  `schema_version` field (default `1`) versions the contract schema itself.
- The executor checks a completed run's output against the contract's
  boundaries. A violated rule fails the run; a rule the agent's evaluator
  cannot judge sets `needs_review`. Pass `enforce_boundaries=False` to skip.
- `RuleBasedBoundaryEvaluator` reports a rule with no structured hint as
  `unverified` instead of passing it. Previously a semantic `must` rule was
  satisfied by any non-empty output and a semantic `must_not` never failed.
- `MCPStdioClient` no longer hands the server this process's environment.
  Pass the variables it needs with `env=`, or `inherit_env=True` to opt back in.
- `MCPToolAdapter.from_mcp` defaults to `trust_level=low` and
  `retry_limit=0`, matching `ToolSpec`.
- `ToolSpec.retry_limit` defaults to `0`. A timeout cancels only the caller's
  side, so a retry could repeat a side effect; contracts must now opt in for
  tools that are safe to run twice.
- A tool registered with no `ToolSpec`, or any tool on a registry without a
  contract, is treated as `UNTRUSTED` rather than `MODERATE`.
- An approval callback must return exactly `True`; any other value denies.
- `LLMBoundaryEvaluator.evaluate()` raises `RuntimeError` inside a running
  event loop instead of blocking it. Use `evaluate_async()` or
  `BaseAgent.check_boundaries_async()`.
- Escalation acts. `HALT` stops the run with the new `PhaseStatus.ESCALATED`;
  other actions set `AgentResult.needs_review`. Pipeline mode now escalates too.
- CLI usage errors exit with code 2 (argparse convention).
- `BedrockLLM._compute_cost` and `COST_PER_1K` are replaced by `estimate_cost`,
  `price_for`, `ModelPrice` and `MODEL_PRICES`.

### Added

- `NonRetryableToolError` for handlers to fail a call without a retry;
  `MCPToolError` raises it for an MCP `isError`.
- `LLMParseError`, carrying the response so failed parses keep their spend.
- `BedrockLLM(prices=...)` to supply the rates an account is actually billed.
- `BaseAgent.check_boundaries_async()`.
- `charter --version`, `__version__` and `__description__`.
- `AgentResult.boundary_violations` and `unverified_boundaries`;
  `charter.boundaries.split_findings` and `is_unverified`.
- `charter.llm.provider.spend_sink` and `SpendSink`: where a provider charges
  the spend of a call whose awaiter was cancelled. The executor sets it to the
  running phase; `BedrockLLM` honours it.
- `MCPStdioClient(inherit_env=...)` and `minimal_env()`.
- Lessons from `SQLiteLearnedProvider` carry `reviewed`, and `ContextBundle`
  renders them inside a delimited block labelled `[corrected]` or
  `[unreviewed]`.
- `make mutation`, `mutation-module`, `mutation-survivors` and friends run
  mutation testing with mutmut; `[tool.mutmut]` in `pyproject.toml`.
- A control-conformance matrix (`tests/test_control_conformance.py`): one
  fail-closed case per control. Property-based tests for the scheduler, contract
  validator, budget roll-up, confidence clamp and FTS query builder
  (`tests/test_properties.py`, `hypothesis` is a new dev dependency).
- `examples/evaluate.py`: gold scenario suites run through `RegressionRunner`
  with `brier_score` and `expected_calibration_error`, deterministic by
  default or `--bedrock` to score a real model; a model-in-the-loop test
  harness (`tests/test_examples_bedrock_live.py`, opt-in via `CHARTER_LIVE_BEDROCK=1`).
- A coverage floor (`fail_under` in `[tool.coverage.report]`) and a
  `make mutation-check` gate on the control modules.
- Three more example contracts, each with a runnable example and a mock MCP
  server under `examples/`: `alert_triage.json` (autonomous, approval-gated
  `isolate_host`, `halt` escalation), `detection_rule_review.json` (pipeline
  with a parallel wave, `request_review` escalation) and `account_takeover.json`
  (SaaS identity, gated `suspend_user`, `skip_conditions`, service-account guard).
- Example data grounded in real public sources, vendored under `examples/data/`
  with provenance in `ATTRIBUTION.md` and a `refresh.py` regenerator: a curated
  MITRE ATT&CK subset, real SigmaHQ rules, and Okta System Log events from the
  AppOmni Event Maturity Matrix. The detection-rule-review example includes a
  small Sigma condition evaluator (`examples/detection_rule_review/sigma_backtest.py`)
  and backtests rules against telemetry carrying real Atomic Red Team and
  Caldera command lines.

### Fixed

- The examples' model-driven handlers no longer fail a run when the model wraps
  its JSON in prose or a code fence: a shared `extract_json` helper pulls the
  first balanced object, and an unparseable reply falls back to a safe,
  low-confidence verdict instead of raising. `examples/evaluate.py` reports a
  lenient verdict-accuracy alongside the strict pass rate and lists per-scenario
  misses; in model mode the deterministic-tuned confidence bands widen.
- The examples' model-path prompts now enumerate the contract's allowed verdict,
  confidence, containment and false-positive-risk values, so a model answers in
  the vocabulary the gold scenarios use; `examples/evaluate.py` miss lines show
  the actual decision next to the reason.
- An escalated or failed run keeps the outputs its phases produced, so an
  operator handed the case sees the verdict the agent reached. Previously
  `AgentResult.output` was empty unless the run completed.
- A Bedrock call cancelled by a phase timeout is still billed; its spend is
  now charged to the phase when the response arrives instead of being lost.
- Re-logging a run's decisions no longer erases a human correction already on
  file in the learned store.
- Learned lessons are clipped, kept to one line, count against the context
  render budget, and are presented as reference material rather than
  instructions, so a stored string cannot forge a heading or escape the block.
- MCP server stderr stays in the log; it no longer reaches tool content through
  an error message. Each MCP request has one deadline, so a server streaming
  notifications cannot stall the handshake. A server that ignores SIGTERM is
  killed and the escalation logged.
- Phases running concurrently share one cost budget.
- Overlapping approval waits restore the real phase deadline.
- NaN and infinite confidence count as zero and escalate.
- The tool loop refuses calls to tools it did not offer, and answers calls
  dropped by `max_tool_calls` so the next request stays valid.
- Boundary checks support `threshold:` and `type:` in `must_not` rules, and
  fail closed on an unreadable LLM answer or an outage.
- Guardrails scan nested lists, tuples, sets and dict keys.
- `PIIDetectionGuardrail(block=False)` logs instead of blocking; the flag was
  previously ignored.
- The MCP client drains stderr, closes the server when the handshake fails,
  and always reaps it.
- `invoke_validated` retries parse failures and counts their cost.
- `BedrockLLM.invoke` reads the first text block rather than assuming block 0.
- Cost estimates price cache reads and writes at their own rates, and the
  price table uses current list prices.
- A phase retry no longer keeps the failed attempt's decisions, and a
  handler's own `TimeoutError` is a failure, not a phase timeout.
- Learned lessons are retrieved for each run; their full-text index stays
  consistent when a decision is replaced; queries with punctuation work.
- `ContextEngine(max_tokens=...)` sets the bundle's render budget, and
  documents without a token estimate count against it.
- `charter validate` reports malformed JSON and invalid contracts cleanly.
