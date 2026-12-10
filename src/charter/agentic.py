"""Agentic tool loop -- model decides which tools to call, framework runs them.

``run_tool_loop`` drives the exchange: invoke the model, dispatch whatever tools
it asks for, feed the results back, repeat until it stops asking. The framework
owns the LLM call, which is what makes cost and token accounting mandatory
rather than something a handler has to remember to report.

The loop is bounded on three independent axes, because tool results are
untrusted content that flows straight back into the next prompt: a hard
iteration cap, an optional total tool-call cap, and an optional cost budget
checked every iteration. Content injected into a tool result cannot drive
unbounded spend.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from .contracts import ToolSpec
from .llm.provider import LLMResponse, ToolLLMProvider
from .models import PhaseResult
from .tools import ToolCall, ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 10


class ToolLoopResult(BaseModel):
    """Outcome of an agentic tool loop."""

    text: str = ""
    iterations: int = 0
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    stop_reason: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    exhausted: bool = False
    halted_reason: str = ""

    @property
    def errored_tools(self) -> list[ToolResult]:
        """Results of the tool calls that failed."""
        return [r for r in self.tool_results if r.is_error]


async def run_tool_loop(
    provider: ToolLLMProvider,
    system_prompt: str,
    user_message: str,
    *,
    registry: ToolRegistry,
    tools: list[ToolSpec] | None = None,
    phase_result: PhaseResult | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_tool_calls: int | None = None,
    should_halt: Callable[[], bool] | None = None,
    trace_id: str = "",
    result: ToolLoopResult | None = None,
    **provider_kwargs: Any,
) -> ToolLoopResult:
    """Run the model/tool exchange to completion.

    Args:
        provider: Backend implementing ``ToolLLMProvider``.
        system_prompt: The system prompt for every round trip.
        user_message: The user turn that starts the exchange.
        registry: Bound tool implementations. Only registered tools are offered
            to the model -- advertising an unimplemented tool invites a call
            that can only fail.
        tools: Specs to offer; defaults to the registry's registered subset.
        phase_result: When given, every LLM call's telemetry is recorded onto it,
            so ``max_cost`` and the result totals see the real spend.
        max_iterations: Hard cap on model round-trips.
        max_tool_calls: Optional cap on total tool executions across the loop.
        should_halt: Polled before each iteration; return True to stop early.
            The executor passes its cost-budget check here so a blown budget
            halts the loop mid-flight rather than after it finishes.
        trace_id: Correlates the loop's calls and logs with its run.
        result: Optional caller-owned result to accumulate into. Progress is
            written to it as the loop runs, so if the caller is cancelled --
            a phase timeout, typically -- the work done so far survives instead
            of being discarded with the coroutine.
        **provider_kwargs: Passed through to ``invoke_with_tools`` on every
            round trip, e.g. ``model_id`` or ``max_tokens``.

    Never raises on tool failure -- a failed tool comes back as an error result
    the model can react to. Provider errors do propagate, since a broken backend
    is not something the model can correct.
    """
    offered = tools if tools is not None else registry.specs_for()
    offered_by_name = {spec.name: spec for spec in offered}
    result = result if result is not None else ToolLoopResult()
    history: list[Any] = []

    for iteration in range(max_iterations):
        if should_halt is not None and should_halt():
            result.halted_reason = "halted before completion"
            logger.warning("tool_loop_halted", extra={"iteration": iteration, "trace_id": trace_id})
            return result

        response = await provider.invoke_with_tools(
            system_prompt,
            user_message,
            tools=offered,
            history=history or None,
            trace_id=trace_id,
            **provider_kwargs,
        )

        result.iterations = iteration + 1
        _accumulate(result, response, phase_result)
        result.text = response.text
        result.stop_reason = response.stop_reason

        if not response.wants_tools:
            return result

        calls = list(response.tool_calls)
        if not calls:
            # Provider signalled tool use but produced no parsable calls.
            # Returning is the safe move: looping again would re-send an
            # identical request and spend tokens for the same empty result.
            logger.warning(
                "tool_loop_no_calls_parsed",
                extra={"iteration": iteration, "stop_reason": response.stop_reason, "trace_id": trace_id},
            )
            result.halted_reason = "provider signalled tool use but returned no tool calls"
            return result

        dropped: list[ToolCall] = []
        if max_tool_calls is not None:
            remaining = max_tool_calls - len(result.tool_calls)
            if remaining <= 0:
                result.exhausted = True
                result.halted_reason = f"tool call budget of {max_tool_calls} exhausted"
                logger.warning("tool_loop_call_budget_exhausted", extra={"trace_id": trace_id})
                return result
            if len(calls) > remaining:
                calls, dropped = calls[:remaining], calls[remaining:]

        results = await _dispatch_offered(registry, calls, offered_by_name)
        result.tool_calls.extend(calls)
        result.tool_results.extend(results)

        # Every requested call still needs a result in the history: providers
        # such as Bedrock reject a turn whose tool results don't match the
        # previous turn's calls.  Dropped calls never ran, so they get an error
        # result there but are not recorded as tool calls.
        replies = [*results, *(_budget_exhausted(call, max_tool_calls) for call in dropped)]
        history = provider.build_history(history, response, replies)

    result.exhausted = True
    result.halted_reason = f"reached max_iterations of {max_iterations}"
    logger.warning("tool_loop_max_iterations", extra={"max_iterations": max_iterations, "trace_id": trace_id})
    return result


def _accumulate(
    result: ToolLoopResult,
    response: LLMResponse,
    phase_result: PhaseResult | None,
) -> None:
    """Fold one call's telemetry into the loop result and the phase."""
    result.tokens_in += response.tokens_in
    result.tokens_out += response.tokens_out
    result.cost += response.cost
    if phase_result is not None:
        phase_result.record_llm_response(response)


async def _dispatch_offered(
    registry: ToolRegistry,
    calls: list[ToolCall],
    offered: dict[str, ToolSpec],
) -> list[ToolResult]:
    """Dispatch the calls naming an offered tool; refuse the rest.

    A model can name a tool it was never shown -- one withheld by
    ``require_schema``, or registered but not declared.  Registration alone must
    not make it callable: what the model was offered is the authorisation.
    Order is preserved so each result lines up with its call.
    """
    allowed = [call for call in calls if call.name in offered]
    dispatched = iter(await registry.dispatch_all(allowed, specs=offered))
    results: list[ToolResult] = []
    for call in calls:
        if call.name in offered:
            results.append(next(dispatched))
            continue
        logger.warning("tool_not_offered", extra={"tool": call.name})
        results.append(
            ToolResult(
                tool_use_id=call.id,
                name=call.name,
                content=f"Tool '{call.name}' was not offered in this conversation and cannot be called.",
                is_error=True,
            )
        )
    return results


def _budget_exhausted(call: ToolCall, max_tool_calls: int | None) -> ToolResult:
    return ToolResult(
        tool_use_id=call.id,
        name=call.name,
        content=f"Not run: the tool call budget of {max_tool_calls} is exhausted.",
        is_error=True,
    )
