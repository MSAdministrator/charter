"""LLM provider protocol and shared response type.

Every LLM backend (Bedrock, Anthropic direct, OpenAI, local) implements
the ``LLMProvider`` protocol so the framework can offer LLM-aware
features (structured output validation, boundary evaluation) without
coupling to any vendor.
"""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

from charter.contracts import ToolSpec
from charter.errors import LLMError, LLMParseError, LLMValidationError
from charter.tools import ToolCall, ToolResult

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

#: ``stop_reason`` value signalling that the model wants to call tools.
#: Providers normalize their vendor-specific value to this.
STOP_REASON_TOOL_USE = "tool_use"


@dataclass
class LLMResponse:
    """Parsed response from an LLM call."""

    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    model: str = ""
    stop_reason: str = ""
    trace_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def wants_tools(self) -> bool:
        """True when the model is asking for tool results before continuing."""
        return self.stop_reason == STOP_REASON_TOOL_USE or bool(self.tool_calls)

    @property
    def json(self) -> dict[str, Any] | None:
        """The text parsed as a JSON object, or ``None`` when it isn't one."""
        try:
            result: dict[str, Any] = json.loads(self.text)
        except (json.JSONDecodeError, TypeError):
            return None
        else:
            return result


@runtime_checkable
class SpendSink(Protocol):
    """Anything that can be charged for an LLM call; ``PhaseResult`` is one."""

    def record_llm_response(self, response: LLMResponse) -> None:
        """Add one call's tokens and cost to the running total."""


#: Where a provider charges spend that would otherwise be lost.
#:
#: A provider call that is cancelled -- by a phase timeout, typically -- still
#: completes on the vendor's side and is still billed, but the awaiting
#: coroutine is gone, so nobody receives the response to record it.  The
#: executor sets this to the running phase before invoking a handler; a
#: provider reads it when a call starts and, if that call is cancelled, charges
#: the response here once it does arrive.  Nothing is charged here on the
#: normal path, where the caller records the returned response itself.
spend_sink: ContextVar[SpendSink | None] = ContextVar("charter_spend_sink", default=None)


@runtime_checkable
class LLMProvider(Protocol):
    """Vendor-agnostic interface for LLM invocation."""

    async def invoke(
        self,
        system_prompt: str,
        user_message: str,
        *,
        model_id: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        trace_id: str = "",
    ) -> LLMResponse:
        """Send one system and user turn.

        Args:
            system_prompt: The system prompt.
            user_message: The user turn.
            model_id: Model to use instead of the provider's default.
            max_tokens: Output token limit for this call.
            temperature: Sampling temperature for this call.
            trace_id: Correlates the call with its run.

        Returns:
            The response, with token and cost telemetry.
        """

    async def invoke_json(
        self,
        system_prompt: str,
        user_message: str,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Send one turn and parse the reply as JSON.

        Args:
            system_prompt: The system prompt.
            user_message: The user turn.
            **kwargs: Passed through to ``invoke``.

        Returns:
            The parsed JSON and the response it came from.
        """


@runtime_checkable
class ToolLLMProvider(Protocol):
    """Interface for backends that support model-driven tool calling.

    Deliberately separate from ``LLMProvider``: a text-only backend remains a
    valid ``LLMProvider`` without implementing any of this.

    The provider owns **all** vendor-specific translation. It converts
    ``ToolSpec`` entries into its own tool-definition format, and parses its own
    tool-call blocks into ``LLMResponse.tool_calls`` with
    ``stop_reason=STOP_REASON_TOOL_USE``. No framework code touches vendor JSON,
    which is what keeps the tool loop provider-agnostic.

    ``history`` carries prior turns of the current tool exchange in whatever
    shape the provider emitted from ``build_history``, so the framework never
    has to model a vendor's message format either.
    """

    async def invoke_with_tools(
        self,
        system_prompt: str,
        user_message: str,
        *,
        tools: list[ToolSpec],
        history: list[Any] | None = None,
        model_id: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        trace_id: str = "",
    ) -> LLMResponse:
        """Send a turn offering tools, continuing ``history`` when given.

        Args:
            system_prompt: The system prompt.
            user_message: The user turn that starts the exchange.
            tools: The tools the model may call.
            history: Provider-specific messages from earlier round trips.
            model_id: Model to use instead of the provider's default.
            max_tokens: Output token limit for this call.
            temperature: Sampling temperature for this call.
            trace_id: Correlates the call with its run.

        Returns:
            The response, with any tool calls parsed into ``tool_calls``.
        """

    def build_history(
        self,
        history: list[Any],
        response: LLMResponse,
        results: list[ToolResult],
    ) -> list[Any]:
        """Extend the history with a response and its tool results.

        Args:
            history: Messages sent so far.
            response: The response that requested the tools.
            results: One result per tool call in ``response``.

        Returns:
            The history to send on the next round trip.
        """


async def invoke_validated(
    provider: LLMProvider,
    system_prompt: str,
    user_message: str,
    output_type: type[T],
    *,
    retries: int = 2,
    **kwargs: Any,
) -> tuple[T, LLMResponse]:
    """Invoke an LLM and validate the response against a Pydantic model.

    On validation failure, retries with the validation error appended to
    the user message so the LLM can self-correct.

    The returned ``LLMResponse`` accumulates the telemetry of *every* attempt,
    not just the successful one.  A retry costs real money, so reporting only
    the final call would hide spend from ``max_cost`` -- the same class of
    silent-overspend the executor's budget exists to prevent.
    """
    last_error: str = ""
    spent_in = 0
    spent_out = 0
    spent_cost = 0.0

    for attempt in range(1 + retries):
        msg = user_message
        if attempt > 0 and last_error:
            msg = (
                f"{user_message}\n\n"
                f"Your previous response failed validation:\n{last_error}\n"
                f"Please fix the errors and respond with valid JSON."
            )

        try:
            parsed, resp = await provider.invoke_json(system_prompt, msg, **kwargs)
        except (json.JSONDecodeError, ValueError, LLMParseError) as exc:
            failed = getattr(exc, "response", None)
            if isinstance(failed, LLMResponse):
                spent_in += failed.tokens_in
                spent_out += failed.tokens_out
                spent_cost += failed.cost
                failed.tokens_in, failed.tokens_out, failed.cost = spent_in, spent_out, spent_cost
            last_error = f"JSON parse error: {exc}"
            if attempt == retries:
                # The response carries every attempt's spend, so a caller can
                # still record what the failed run cost.
                raise LLMParseError(
                    f"Failed to get valid JSON after {1 + retries} attempts: {last_error}",
                    response=failed if isinstance(failed, LLMResponse) else None,
                ) from exc
            continue

        spent_in += resp.tokens_in
        spent_out += resp.tokens_out
        spent_cost += resp.cost
        resp.tokens_in, resp.tokens_out, resp.cost = spent_in, spent_out, spent_cost

        try:
            validated = output_type.model_validate(parsed)
        except ValidationError as exc:
            errors = [f"{e['loc']}: {e['msg']}" for e in exc.errors()]
            last_error = "; ".join(errors)
            if attempt == retries:
                raise LLMValidationError(
                    f"Output validation failed after {1 + retries} attempts",
                    validation_errors=errors,
                ) from exc
        else:
            return validated, resp

    raise LLMError("Exhausted retries without valid response")
