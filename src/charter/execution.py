"""Workflow executor -- runs agent phases in pipeline or autonomous mode.

Pipeline mode:
  Phases execute in dependency order, computed as a topological sort over
  ``depends_on``.  Phases that are mutually independent and share a
  ``parallel_group`` run concurrently.  Each phase respects its timeout and
  retry limits.

Autonomous mode:
  The agent decides which phase to run next via
  ``BaseAgent.select_next_phase``, up to ``max_iterations``.  The executor
  still enforces timeouts and records telemetry per phase.

``parallel_group`` declares *concurrency*, not *sequence*: dependencies
always win.  Two phases sharing a group only run together if neither
depends on the other.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections import defaultdict
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

from .agentic import ToolLoopResult, run_tool_loop
from .base import BaseAgent
from .boundaries import split_findings
from .context import ContextBundle, ContextEngine
from .contracts import AgentContract, PhaseSpec
from .errors import ContextError
from .guardrails import GuardrailPipeline
from .llm.provider import ToolLLMProvider, spend_sink
from .models import AgentResult, AgentTask, PhaseResult
from .tools import ToolRegistry
from .types import EscalationAction, PhaseStatus, WorkflowMode

logger = logging.getLogger(__name__)

#: Phase outcomes that abort a pipeline run.
_FAILED_STATUSES = frozenset({PhaseStatus.FAILED, PhaseStatus.TIMED_OUT})

PhaseHandler = Callable[
    [AgentTask, PhaseResult, dict[str, Any]],
    Coroutine[Any, Any, dict[str, Any]],
]


#: Longest lesson query built from a task's input.
_MAX_LESSON_QUERY_CHARS = 1_000


def _lesson_query(task: AgentTask) -> str:
    """The text learned lessons are retrieved by.

    ``task.metadata["lesson_query"]`` when given; otherwise the task input's
    string values, which is what past decisions about similar input share.
    """
    explicit = task.metadata.get("lesson_query")
    if isinstance(explicit, str):
        return explicit
    texts: list[str] = []
    pending: list[Any] = [task.input_data]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
    return " ".join(reversed(texts))[:_MAX_LESSON_QUERY_CHARS]


@dataclass
class _Suspension:
    """A phase deadline held open while the phase waits on something external."""

    original: float
    started: float
    depth: int = 1
    waited: float = 0.0


class WorkflowExecutor:
    """Orchestrates an agent's phases according to its contract.

    When a ``ContextEngine`` is provided, context is built once at the
    start of a run and injected into every phase handler's
    ``prior_outputs`` under the ``"_context"`` key.

    Usage:
        executor = WorkflowExecutor(agent, context_engine=engine)
        executor.register_handler("enrich", my_enrich_fn)
        result = await executor.run(task)

    When the run completes, its merged output is checked against the
    contract's boundaries.  A violated rule fails the run; a rule the agent's
    evaluator cannot judge -- a semantic rule under the default rule-based
    evaluator -- sets ``needs_review`` and is listed in
    ``AgentResult.unverified_boundaries``.  Give the agent an
    ``LLMBoundaryEvaluator`` to have semantic rules judged, or pass
    ``enforce_boundaries=False`` to skip the check.

    ``require_mediated_llm=True`` turns the cost budget from advisory into
    enforceable.  Normally a handler that builds its own provider and never
    calls ``record_llm_response`` spends money invisibly, so ``max_cost``
    cannot bound it.  With the flag set, a phase that reports no spend at all
    while an ``llm`` is configured fails rather than passing silently.  It is
    opt-in because a legitimate pure-logic phase also reports no spend.
    """

    def __init__(
        self,
        agent: BaseAgent,
        *,
        context_engine: ContextEngine | None = None,
        max_cost: float | None = None,
        guardrails: GuardrailPipeline | None = None,
        llm: ToolLLMProvider | None = None,
        tools: ToolRegistry | None = None,
        require_mediated_llm: bool = False,
        enforce_boundaries: bool = True,
    ) -> None:
        """Create an executor for one agent.

        Args:
            agent: The agent whose contract defines the workflow.
            context_engine: Builds context once per run, injected into every
                phase as ``prior_outputs["_context"]``.
            max_cost: Budget for the whole run, in USD.
            guardrails: Input checks run before anything else; a violation
                fails the run.
            llm: Provider for ``run_tools``; needed with ``tools``.
            tools: Tool registry for ``run_tools``; needed with ``llm``.
            require_mediated_llm: Fail any phase that reports no LLM spend.
            enforce_boundaries: Check the final output against the contract's
                boundaries; a violation fails the run.

        Raises:
            ValueError: When ``require_mediated_llm`` is set without ``llm``.
        """
        self.agent = agent
        self.contract: AgentContract = agent.contract
        self._handlers: dict[str, PhaseHandler] = {}
        self._context_engine = context_engine
        self._max_cost = max_cost
        self._guardrails = guardrails
        self._llm = llm
        self._tools = tools
        self._require_mediated_llm = require_mediated_llm
        self._enforce_boundaries = enforce_boundaries
        # Fail fast rather than fail open: strict mode with no provider to
        # mediate would silently enforce nothing, which is the opposite of what
        # someone setting this flag is asking for.
        if require_mediated_llm and llm is None:
            raise ValueError(
                "require_mediated_llm=True needs a provider to mediate; pass WorkflowExecutor(llm=...) "
                "or leave the flag off."
            )
        #: Spend from phases that have already finished this run.  Reset per run
        #: so one executor can be reused across tasks.
        self._completed_cost = 0.0
        #: In-flight tool loops keyed by phase name.  A cancelled handler cannot
        #: return anything, so the loop accumulates into an object held here --
        #: that is what makes a timeout non-destructive.
        self._active_loops: dict[str, ToolLoopResult] = {}
        #: Phases currently executing, so concurrent phases in one wave see each
        #: other's spend.  Costs are recorded synchronously between awaits on a
        #: single event loop, so summing this is atomic without a lock.
        self._inflight: dict[str, PhaseResult] = {}
        #: Live phase deadlines, so they can be suspended and extended.
        self._active_timeouts: dict[str, asyncio.Timeout] = {}
        #: Phases whose deadline is suspended, keyed by phase name.
        self._suspensions: dict[str, _Suspension] = {}
        #: Run state above is per run, so concurrent runs on one executor would
        #: corrupt each other's budget and deadlines; they are serialised.
        self._run_lock = asyncio.Lock()

    @staticmethod
    def _reported_spend(phase_result: PhaseResult) -> bool:
        """True when a phase recorded any LLM usage at all."""
        return phase_result.cost > 0.0 or phase_result.tokens_in > 0 or phase_result.tokens_out > 0

    def _unmediated_spend_error(self, spec: PhaseSpec) -> str | None:
        """Diagnostic for a phase that must report LLM spend but might not.

        Returns ``None`` when strict mode is off, in which case a phase
        legitimately has nothing to report.
        """
        if not self._require_mediated_llm:
            return None
        return (
            f"Phase '{spec.name}' reported no LLM spend while require_mediated_llm=True. "
            "Route model calls through the executor via prior_outputs['_tools'](...), or call "
            "phase_result.record_llm_response(response) so the cost budget can see them."
        )

    def _spend_exceeds_budget(self, phase_result: PhaseResult) -> bool:
        """True when run-total spend, including this phase, is over budget.

        The budget covers a *run*, so a phase's own cost is only part of the
        picture: prior phases have already drawn it down.  Summing them is what
        stops each phase from starting again on a full budget.  ``result.phases``
        is not reachable from here, so completed spend is tracked as it accrues.
        """
        if self._max_cost is None:
            return False
        spend = self._completed_cost + sum(p.cost for p in self._inflight.values())
        if all(p is not phase_result for p in self._inflight.values()):
            spend += phase_result.cost
        return spend > self._max_cost

    async def run_tools(
        self,
        system_prompt: str,
        user_message: str,
        phase_result: PhaseResult,
        *,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        **kwargs: Any,
    ) -> ToolLoopResult:
        """Run an agentic tool loop for the current phase.

        Available to handlers as ``prior_outputs["_tools"]``. Because the
        executor owns the LLM call, token and cost telemetry is recorded on
        ``phase_result`` automatically and ``max_cost`` halts the loop
        mid-flight -- neither depends on the handler reporting anything.

        Requires both ``llm=`` and ``tools=`` on the executor.
        """
        if self._llm is None or self._tools is None:
            raise ValueError(
                "run_tools() requires WorkflowExecutor(llm=..., tools=...); "
                f"llm={'set' if self._llm else 'unset'}, tools={'set' if self._tools else 'unset'}"
            )

        # Hand the loop a result object we keep a reference to, so a phase
        # timeout that cancels this call still leaves its progress recoverable.
        loop_result = ToolLoopResult()
        self._active_loops[phase_result.phase_name] = loop_result

        return await run_tool_loop(
            self._llm,
            system_prompt,
            user_message,
            registry=self._tools,
            tools=self._tools.specs_for(self.contract),
            phase_result=phase_result,
            max_iterations=max_iterations if max_iterations is not None else self.contract.workflow.max_iterations,
            max_tool_calls=max_tool_calls,
            should_halt=lambda: self._spend_exceeds_budget(phase_result),
            trace_id=phase_result.trace_id,
            result=loop_result,
            **kwargs,
        )

    def validate_tools(self) -> list[str]:
        """Return contract-declared tools with no registered implementation."""
        if self._tools is None:
            return [t.name for t in self.contract.tools]
        return self._tools.validate_against(self.contract)

    def register_handler(self, phase_name: str, handler: PhaseHandler) -> None:
        """Bind a handler to the named phase."""
        self._handlers[phase_name] = handler

    def validate_handlers(self) -> list[str]:
        """Check that all contract phases have registered handlers.

        Returns a list of phase names missing handlers (empty means valid).
        """
        missing: list[str] = []
        for phase in self.contract.workflow.phases:
            if phase.name not in self._handlers:
                missing.append(phase.name)
        return missing

    async def run(self, task: AgentTask) -> AgentResult:
        """Execute the contract's workflow for one task.

        Concurrent calls on the same executor run one after another, because
        the budget, deadline and in-flight state are per run.  Use one executor
        per task to run tasks in parallel.
        """
        async with self._run_lock:
            return await self._run(task)

    async def _run(self, task: AgentTask) -> AgentResult:
        result = self.agent.create_result(task)
        mode = self.contract.workflow.mode
        self._completed_cost = 0.0
        self._active_loops.clear()
        self._inflight.clear()

        try:
            if not self._check_guardrails(task, result):
                return result

            context_bundle = await self._build_context(task)

            if mode == WorkflowMode.PIPELINE:
                await self._run_pipeline(task, result, context_bundle)
            elif mode == WorkflowMode.AUTONOMOUS:
                await self._run_autonomous(task, result, context_bundle)
            else:
                result.mark_failed(f"Unknown workflow mode: {mode}")
                return result

            # Whatever the phases produced is kept even when the run halted or
            # failed: an operator handed an escalated case needs the verdict the
            # agent reached, and an audit needs what a failed run got as far as.
            final_output = self._merge_phase_outputs(result)
            result.output = final_output
            if result.status not in (PhaseStatus.FAILED, PhaseStatus.ESCALATED) and await self._check_boundaries(
                result
            ):
                result.mark_completed(final_output)
        except Exception as exc:
            result.mark_failed(str(exc))
            logger.exception("workflow_execution_error", extra={"agent_id": self.agent.agent_id})

        return result

    def _check_guardrails(self, task: AgentTask, result: AgentResult) -> bool:
        """Run configured input guardrails. Returns False if the run must stop.

        Fails closed: any violation aborts the run before context is built or
        any handler sees the input.  Note the built-in guardrails are
        lightweight pattern checks -- defense in depth, not a complete
        injection or PII defense.
        """
        if self._guardrails is None:
            return True

        violations = self._guardrails.check(task.input_data)
        if not violations:
            return True

        summary = "; ".join(violations[:3])
        if len(violations) > 3:
            summary += f" (+{len(violations) - 3} more)"
        result.mark_failed(f"Input failed {len(violations)} guardrail check(s): {summary}")
        logger.warning(
            "input_guardrail_blocked",
            extra={"trace_id": task.trace_id, "violation_count": len(violations)},
        )
        return False

    async def _check_boundaries(self, result: AgentResult) -> bool:
        """Check the run's merged output against the contract. Returns False if the run failed.

        Fails closed on what can be judged: a violated rule fails the run.  A
        rule no evaluator could check is not silently passed either -- it is
        recorded on the result and the run is flagged for review, because a
        boundary nobody verified is not a boundary that held.
        """
        if not self._enforce_boundaries:
            return True
        boundaries = self.contract.boundaries
        if not boundaries.must and not boundaries.must_not:
            return True

        findings = await self.agent.check_boundaries_async(result.flat_output)
        violations, unverified = split_findings(findings)
        result.boundary_violations = violations
        result.unverified_boundaries = unverified
        if unverified:
            result.needs_review = True
            logger.warning(
                "boundaries_unverified",
                extra={"trace_id": result.trace_id, "count": len(unverified), "rules": unverified[:5]},
            )
        if not violations:
            return True

        summary = "; ".join(violations[:3])
        if len(violations) > 3:
            summary += f" (+{len(violations) - 3} more)"
        result.mark_failed(f"Output violated {len(violations)} boundary rule(s): {summary}")
        logger.warning(
            "boundary_violation",
            extra={"trace_id": result.trace_id, "violation_count": len(violations)},
        )
        return False

    async def _build_context(self, task: AgentTask) -> ContextBundle | None:
        if not self._context_engine:
            return None
        try:
            return await self._context_engine.build_context(
                agent_id=self.agent.agent_id,
                task_data=task.input_data,
                query=_lesson_query(task),
            )
        except ContextError:
            logger.warning("context_build_failed", extra={"trace_id": task.trace_id})
            return None

    async def _run_pipeline(self, task: AgentTask, result: AgentResult, context: ContextBundle | None = None) -> None:
        """Execute phases in dependency order, parallelizing within waves."""
        phases = self.contract.workflow.phases
        completed_outputs: dict[str, Any] = {}
        if context is not None:
            completed_outputs["_context"] = context

        try:
            waves = self._build_execution_waves(phases)
        except ValueError as exc:
            result.mark_failed(str(exc))
            logger.exception("workflow_schedule_invalid", extra={"agent_id": self.agent.agent_id})
            return

        skipped: set[str] = set()

        for wave in waves:
            if self._check_cost_budget(result):
                result.mark_failed("Cost budget exceeded")
                return

            pending = self._runnable_phases(wave, task, result, completed_outputs, skipped)
            if pending is None:
                return
            if pending and await self._run_wave(pending, task, result, completed_outputs):
                return

            if self._check_cost_budget(result):
                result.mark_failed("Cost budget exceeded")
                return

    def _runnable_phases(
        self,
        wave: list[PhaseSpec],
        task: AgentTask,
        result: AgentResult,
        completed_outputs: dict[str, Any],
        skipped: set[str],
    ) -> list[PhaseSpec] | None:
        """Record skipped phases and return the rest of the wave.

        Returns ``None`` when a phase cannot run because a dependency failed,
        which fails the run.
        """
        pending: list[PhaseSpec] = []
        for spec in wave:
            if self._should_skip(spec, completed_outputs):
                result.phases.append(
                    PhaseResult(phase_name=spec.name, trace_id=task.trace_id, status=PhaseStatus.SKIPPED)
                )
                skipped.add(spec.name)
                continue

            # After a correct topological sort the only way a dependency is
            # unsatisfied is that it failed or was skipped.  Propagating a
            # skip is legitimate; silently completing the run is not.
            if not self._dependencies_met(spec, completed_outputs):
                unmet = [d for d in spec.depends_on if d not in completed_outputs]
                logger.warning(
                    "phase_dependencies_not_met",
                    extra={"phase": spec.name, "depends_on": spec.depends_on, "unmet": unmet},
                )
                result.phases.append(
                    PhaseResult(phase_name=spec.name, trace_id=task.trace_id, status=PhaseStatus.SKIPPED)
                )
                skipped.add(spec.name)
                if not all(dep in skipped for dep in unmet):
                    result.mark_failed(f"Phase '{spec.name}' could not run; unmet dependencies: {', '.join(unmet)}")
                    return None
                continue

            pending.append(spec)
        return pending

    async def _run_wave(
        self,
        pending: list[PhaseSpec],
        task: AgentTask,
        result: AgentResult,
        completed_outputs: dict[str, Any],
    ) -> bool:
        """Run one wave's phases, concurrently when there are several.

        Returns True when the run must stop: a phase failed, or an escalation
        halted it.
        """
        if len(pending) == 1:
            phase_result = await self._execute_phase(pending[0], task, completed_outputs)
            result.phases.append(phase_result)
            if phase_result.status == PhaseStatus.COMPLETED:
                completed_outputs[pending[0].name] = phase_result.output
                return self._escalate(result, phase_result)
            if phase_result.status in _FAILED_STATUSES:
                result.mark_failed(f"Phase '{pending[0].name}' failed: {phase_result.error}")
                return True
            return False

        coros = [self._execute_phase(spec, task, completed_outputs) for spec in pending]
        phase_results = await asyncio.gather(*coros, return_exceptions=True)
        failures: list[str] = []
        completed: list[PhaseResult] = []
        for spec, pr in zip(pending, phase_results, strict=True):
            if isinstance(pr, BaseException):
                failed = PhaseResult(phase_name=spec.name, trace_id=task.trace_id)
                failed.mark_failed(str(pr))
                result.phases.append(failed)
                failures.append(f"'{spec.name}': {pr}")
                continue
            result.phases.append(pr)
            if pr.status == PhaseStatus.COMPLETED:
                completed_outputs[spec.name] = pr.output
                completed.append(pr)
            elif pr.status in _FAILED_STATUSES:
                failures.append(f"'{spec.name}': {pr.error}")

        # Match the sequential branch: a failed phase fails the run
        # regardless of whether it happened to run concurrently.
        if failures:
            result.mark_failed(f"Phase {'; '.join(failures)} failed")
            return True

        halted = False
        for pr in completed:
            halted = self._escalate(result, pr) or halted
        return halted

    async def _run_autonomous(self, task: AgentTask, result: AgentResult, context: ContextBundle | None = None) -> None:
        """Let the agent decide phase ordering, up to max_iterations.

        Failure semantics match pipeline mode: a failed or timed-out phase fails
        the run.  Reporting ``COMPLETED`` for a run whose phase blew up would
        mean an agent that produced no verdict still looks successful, which is
        the failure mode this framework exists to prevent.

        Exhausting ``max_iterations`` with phases still unexecuted is likewise a
        failure -- the run was cut short rather than finished.  An agent that
        deliberately stops early by returning ``None`` from
        ``select_next_phase`` is a legitimate completion and is not affected.
        """
        max_iter = self.contract.workflow.max_iterations
        completed_outputs: dict[str, Any] = {}
        if context is not None:
            completed_outputs["_context"] = context
        available = {p.name: p for p in self.contract.workflow.phases}
        executed: set[str] = set()
        agent_stopped = False

        for iteration in range(max_iter):
            if self._check_cost_budget(result):
                result.mark_failed("Cost budget exceeded")
                return

            next_phase = self.agent.select_next_phase(available, executed, completed_outputs)
            if next_phase is None:
                agent_stopped = True
                break

            phase_result = await self._execute_phase(next_phase, task, completed_outputs)
            result.phases.append(phase_result)
            executed.add(next_phase.name)

            if phase_result.status == PhaseStatus.COMPLETED:
                completed_outputs[next_phase.name] = phase_result.output
            elif phase_result.status in _FAILED_STATUSES:
                logger.warning(
                    "autonomous_phase_failed",
                    extra={"phase": next_phase.name, "iteration": iteration},
                )
                result.mark_failed(f"Phase '{next_phase.name}' failed: {phase_result.error}")
                return

            if phase_result.status == PhaseStatus.COMPLETED and self._escalate(result, phase_result):
                return

            if self._check_cost_budget(result):
                result.mark_failed("Cost budget exceeded")
                return

        if not agent_stopped:
            unexecuted = [name for name in available if name not in executed]
            if unexecuted:
                result.mark_failed(
                    f"Run ended after {max_iter} iteration(s) with phases not executed: {', '.join(unexecuted)}"
                )
                logger.warning(
                    "autonomous_iterations_exhausted",
                    extra={"agent_id": self.agent.agent_id, "unexecuted": unexecuted},
                )

    async def _execute_phase(
        self,
        spec: PhaseSpec,
        task: AgentTask,
        prior_outputs: dict[str, Any],
    ) -> PhaseResult:
        """Run a single phase with timeout and retry logic."""
        phase_result = PhaseResult(phase_name=spec.name, trace_id=task.trace_id)
        phase_result.mark_started()
        self._inflight[spec.name] = phase_result
        try:
            return await self._run_phase_attempts(spec, task, prior_outputs, phase_result)
        finally:
            # Move this phase's spend from in-flight to completed at once, so a
            # sibling still running in the same wave keeps seeing it.
            if self._inflight.pop(spec.name, None) is phase_result:
                self._completed_cost += phase_result.cost

    async def _run_phase_attempts(
        self,
        spec: PhaseSpec,
        task: AgentTask,
        prior_outputs: dict[str, Any],
        phase_result: PhaseResult,
    ) -> PhaseResult:
        """Run a phase's attempts, applying its timeout and retry limit."""
        handler = self._handlers.get(spec.name)
        if handler is None:
            phase_result.mark_failed(f"No handler registered for phase '{spec.name}'")
            return phase_result

        if self._llm is not None and self._tools is not None:
            prior_outputs = {
                **prior_outputs,
                "_tools": functools.partial(self.run_tools, phase_result=phase_result),
            }

        attempts = 1 + spec.retry_limit
        for attempt in range(attempts):
            if attempt > 0:
                # Decisions and output from the failed attempt must not count
                # towards the retry's confidence; only its spend carries over.
                phase_result.reset_for_retry()
            phase_deadline: asyncio.Timeout | None = None
            try:
                # asyncio.timeout rather than wait_for so the deadline can be
                # extended mid-flight -- see note_pause(): time a human spends at
                # an approval prompt is not the agent being slow, and charging it
                # to the phase budget cancels work that was already approved.
                async with asyncio.timeout(spec.timeout_seconds) as deadline:
                    phase_deadline = deadline
                    self._active_timeouts[spec.name] = deadline
                    # A provider call this deadline cancels is still billed;
                    # the sink is where the provider charges it afterwards.
                    sink_token = spend_sink.set(phase_result)
                    try:
                        output = await handler(task, phase_result, prior_outputs)
                    finally:
                        spend_sink.reset(sink_token)
                        self._active_timeouts.pop(spec.name, None)
            except TimeoutError as exc:
                phase_result.retry_count = attempt
                if phase_deadline is not None and not phase_deadline.expired():
                    # The handler raised TimeoutError itself -- a failing call
                    # inside it, not this phase running out of time.
                    if attempt < attempts - 1:
                        logger.warning(
                            "phase_error_retry",
                            extra={"phase": spec.name, "attempt": attempt + 1, "error": repr(exc)},
                        )
                        continue
                    phase_result.mark_failed(f"Handler raised TimeoutError: {exc}")
                    return phase_result
                if attempt < attempts - 1:
                    logger.warning(
                        "phase_timeout_retry",
                        extra={"phase": spec.name, "attempt": attempt + 1},
                    )
                    continue
                phase_result.mark_timed_out()
                self._salvage_partial_output(phase_result)
                return phase_result
            except Exception as exc:
                phase_result.retry_count = attempt
                if attempt < attempts - 1:
                    logger.warning(
                        "phase_error_retry",
                        extra={"phase": spec.name, "attempt": attempt + 1, "error": str(exc)},
                    )
                    continue
                phase_result.mark_failed(str(exc))
                return phase_result
            else:
                self._complete_phase(spec, phase_result, output)
                return phase_result

        return phase_result

    def _complete_phase(self, spec: PhaseSpec, phase_result: PhaseResult, output: dict[str, Any] | None) -> None:
        """Record a successful attempt's output and confidence."""
        phase_result.mark_completed(output or {})
        # Derive confidence from recorded decisions unless the handler scored
        # the phase itself, so confidence scoring works via the documented
        # record_decision() API alone.
        if phase_result.confidence == 0.0:
            phase_result.derive_confidence()
        unmediated = self._unmediated_spend_error(spec)
        if unmediated is not None and not self._reported_spend(phase_result):
            phase_result.mark_failed(unmediated)
            logger.warning("phase_unmediated_llm", extra={"phase": spec.name})

    def suspend_deadline(self, phase_name: str, grace_seconds: float = 3600.0) -> None:
        """Push a phase's deadline far out while it waits on something external.

        Crediting time *after* the wait is too late: if the human took longer than
        the deadline, the timeout has already fired and ``reschedule`` raises --
        which, inside an approval callback, reads as a denial and refuses work the
        operator just authorised. Suspending first and restoring after is the only
        ordering that works.

        Suspensions nest.  Approvals for concurrent tool calls overlap, so only
        the first suspension records the real deadline and only the last
        ``resume_deadline`` restores it; otherwise a second suspend would save
        the already-extended deadline as the one to restore.
        """
        suspension = self._suspensions.get(phase_name)
        if suspension is not None:
            suspension.depth += 1
            return
        deadline = self._active_timeouts.get(phase_name)
        if deadline is None:
            return
        when = deadline.when()
        if when is None:
            return
        try:
            deadline.reschedule(when + grace_seconds)
        except RuntimeError:
            logger.warning("phase_deadline_suspend_too_late", extra={"phase": phase_name})
            return
        self._suspensions[phase_name] = _Suspension(original=when, started=asyncio.get_running_loop().time())

    def resume_deadline(self, phase_name: str, waited_seconds: float) -> None:
        """Restore a suspended deadline, credited by the time actually waited.

        With nested suspensions the deadline is restored only when the last one
        resumes, credited by the longer of ``waited_seconds`` and the time the
        deadline was actually held suspended.
        """
        suspension = self._suspensions.get(phase_name)
        if suspension is None:
            return
        suspension.waited = max(suspension.waited, waited_seconds)
        suspension.depth -= 1
        if suspension.depth > 0:
            return
        del self._suspensions[phase_name]
        deadline = self._active_timeouts.get(phase_name)
        if deadline is None:
            return
        held = asyncio.get_running_loop().time() - suspension.started
        credit = max(0.0, suspension.waited, held)
        try:
            deadline.reschedule(suspension.original + credit)
        except RuntimeError:
            logger.warning("phase_deadline_resume_too_late", extra={"phase": phase_name})
            return
        logger.info(
            "phase_deadline_extended",
            extra={"phase": phase_name, "seconds": round(credit, 1)},
        )

    def note_pause(self, phase_name: str, seconds: float) -> None:
        """Credit time the phase spent blocked on something external.

        A phase timeout bounds how long the *agent* may work. Time a human spends
        at an approval prompt is not that, and charging it to the budget cancels
        work the operator just authorised: a job approved after four minutes of
        reading would be discarded by a 180-second deadline.

        Only ever extends, and only by time actually waited, so this cannot grant
        unbounded machine runtime. Spend stays bounded by ``max_cost``. A no-op
        when the named phase has no live deadline.
        """
        if seconds <= 0:
            return
        deadline = self._active_timeouts.get(phase_name)
        if deadline is None:
            return
        when = deadline.when()
        if when is None:
            return
        try:
            deadline.reschedule(when + seconds)
        except RuntimeError:
            # The deadline already expired -- extending it is no longer possible.
            # Never raise: this runs inside an approval callback, and a raising
            # callback is treated as a denial, so a bookkeeping failure would
            # silently refuse work the operator approved.
            logger.warning("phase_deadline_extend_too_late", extra={"phase": phase_name})
            return
        logger.info(
            "phase_deadline_extended",
            extra={"phase": phase_name, "seconds": round(seconds, 1)},
        )

    def _escalate(self, result: AgentResult, phase_result: PhaseResult) -> bool:
        """Apply the escalation policy to a completed phase.

        Returns True when the run must stop.  ``HALT`` stops it as
        ``ESCALATED``; every other action lets it continue but sets
        ``needs_review`` so a caller cannot miss the escalation.

        Only a phase that scored itself can escalate.  Treating the 0.0 default
        of an unscored phase as "very low" would escalate every phase of every
        run.  NaN is not 0.0, so a broken scorer does escalate.
        """
        score = phase_result.confidence
        if score == 0.0 or not self.agent.should_escalate(score):
            return False
        record = self.agent.apply_escalation(result, phase_result.phase_name, score)
        if record.action_taken == EscalationAction.HALT:
            result.mark_escalated(record.message)
            return True
        result.needs_review = True
        return False

    def _salvage_partial_output(self, phase_result: PhaseResult) -> None:
        """Preserve whatever a cancelled tool loop had produced.

        A handler killed by ``asyncio.wait_for`` cannot return, so without this
        the phase reports ``output={}`` and every model round-trip it paid for is
        lost -- the tokens are billed either way. Marked ``partial`` so a
        consumer never mistakes salvaged work for a completed phase.
        """
        loop = self._active_loops.get(phase_result.phase_name)
        if loop is None or phase_result.output:
            return

        if not (loop.text or loop.tool_calls or loop.iterations):
            return

        phase_result.output = {
            "partial": True,
            "summary": loop.text,
            "tools_used": [c.name for c in loop.tool_calls],
            "tool_errors": len(loop.errored_tools),
            "iterations": loop.iterations,
        }
        logger.warning(
            "phase_partial_output_salvaged",
            extra={"phase": phase_result.phase_name, "iterations": loop.iterations},
        )

    def _check_cost_budget(self, result: AgentResult) -> bool:
        """Return True if cost budget is exceeded.

        Also refreshes the running total the mid-flight halt check reads, so a
        tool loop in the next phase starts from what the run has already spent
        rather than from zero.
        """
        accumulated = sum(p.cost for p in result.phases)
        self._completed_cost = accumulated
        if self._max_cost is None:
            return False
        return accumulated > self._max_cost

    @staticmethod
    def _build_execution_waves(phases: list[PhaseSpec]) -> list[list[PhaseSpec]]:
        """Group phases into ordered waves that respect declared dependencies.

        Dependencies determine *order*; ``parallel_group`` determines only
        which mutually-independent phases share a wave.  A phase is never
        scheduled before something it depends on, whatever its group number.

        Within a dependency level, phases sharing an explicit
        ``parallel_group`` form one concurrent wave.  Phases with no group run
        one per wave, preserving declaration order.

        Raises ``ValueError`` on a dependency cycle or a dependency naming a
        phase that does not exist -- both are contract bugs that would
        otherwise strand phases with no diagnostic.
        """
        by_name = {p.name: p for p in phases}

        dangling: list[str] = []
        for spec in phases:
            for dep in spec.depends_on:
                if dep not in by_name:
                    dangling.append(f"'{spec.name}' -> '{dep}'")
        if dangling:
            raise ValueError(f"Workflow declares dependencies on undefined phases: {', '.join(dangling)}")

        remaining = {p.name: set(p.depends_on) for p in phases}
        order = {p.name: i for i, p in enumerate(phases)}
        waves: list[list[PhaseSpec]] = []
        satisfied: set[str] = set()

        while remaining:
            ready = [name for name, deps in remaining.items() if deps <= satisfied]
            if not ready:
                raise ValueError(f"Workflow has a dependency cycle among phases: {', '.join(sorted(remaining))}")
            ready.sort(key=lambda n: order[n])

            # Split this dependency level into waves by parallel_group so that
            # ungrouped phases stay sequential, matching pipeline semantics.
            grouped: dict[int, list[str]] = defaultdict(list)
            solo: list[str] = []
            for name in ready:
                group = by_name[name].parallel_group
                if group is None:
                    solo.append(name)
                else:
                    grouped[group].append(name)

            level_waves: list[tuple[int, list[str]]] = [(order[n], [n]) for n in solo]
            level_waves.extend((min(order[n] for n in names), names) for names in grouped.values())
            level_waves.sort(key=lambda item: item[0])

            for _, names in level_waves:
                waves.append([by_name[n] for n in names])
                for name in names:
                    satisfied.add(name)
                    del remaining[name]

        return waves

    @staticmethod
    def _dependencies_met(spec: PhaseSpec, completed: dict[str, Any]) -> bool:
        return all(dep in completed for dep in spec.depends_on)

    @staticmethod
    def _should_skip(spec: PhaseSpec, completed: dict[str, Any]) -> bool:
        """Evaluate skip conditions (simple key-in-output checks)."""
        for condition in spec.skip_conditions:
            parts = condition.split(".", 1)
            if len(parts) == 2:
                phase_name, key = parts
                if phase_name in completed and key in completed[phase_name]:
                    return True
        return False

    @staticmethod
    def _merge_phase_outputs(result: AgentResult) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for phase in result.phases:
            if phase.status == PhaseStatus.COMPLETED:
                merged[phase.phase_name] = phase.output
        return merged
