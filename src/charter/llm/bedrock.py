"""AWS Bedrock Converse API integration.

Implements the ``LLMProvider`` and ``ToolLLMProvider`` protocols via a thin,
async-friendly wrapper around the Bedrock runtime ``converse`` API.  The client
is stateless -- per-call telemetry is returned on ``LLMResponse`` and aggregated
at the phase/result level by the framework.

The tool-use wire format here was taken from the botocore service model for
``bedrock-runtime`` and confirmed against live ``converse`` calls; none of it is
inferred from prose.  The shapes that matter:

- Request: ``toolConfig.tools[].toolSpec`` with the JSON Schema nested one level
  deeper, under ``inputSchema.json``.
- Response: a ``toolUse`` content block carrying ``toolUseId``, ``name``, and an
  ``input`` dict that arrives already parsed.
- Result: a ``toolResult`` block whose ``content`` is a *list* of blocks, with a
  ``status`` of exactly ``"success"`` or ``"error"``.
- ``stopReason`` is literally ``"tool_use"``, so it needs no normalization.
- The assistant turn carrying the tool calls **must** be echoed back verbatim on
  the next request; omitting it is a ``ValidationException``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from charter.contracts import ToolSpec
from charter.errors import LLMError, LLMParseError
from charter.tools import ToolCall, ToolResult

from .provider import LLMResponse, SpendSink, spend_sink

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelPrice:
    """Per-million-token rates for one model, in USD.

    ``cache_read`` and ``cache_write`` default to 0.1x and 1.25x the input
    rate.  A model whose price steps up for long prompts sets
    ``long_prompt_threshold`` (input tokens) and ``long_prompt``.
    """

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None
    long_prompt_threshold: int | None = None
    long_prompt: ModelPrice | None = None


#: Estimated rates, keyed by a substring of the model id; the longest matching
#: key wins.  These are Anthropic's first-party API list prices.  Bedrock is
#: priced by AWS and can differ, so pass ``BedrockLLM(prices=...)`` with the
#: rates your account is actually billed -- ``max_cost`` is only as accurate as
#: this table.  Entries for opus-4-5, opus-4-1, sonnet-4-5 and older models are
#: carried over unverified.
MODEL_PRICES: dict[str, ModelPrice] = {
    "fable-5-1": ModelPrice(10.0, 50.0, cache_read=0.25),
    "fable-5": ModelPrice(10.0, 50.0, cache_read=1.0),
    "opus-5-5": ModelPrice(4.0, 20.0, cache_read=0.20),
    "opus-5": ModelPrice(5.0, 25.0),
    "opus-4-8": ModelPrice(5.0, 25.0),
    "opus-4-7": ModelPrice(5.0, 25.0),
    "opus-4-6": ModelPrice(5.0, 25.0),
    "opus-4-5": ModelPrice(15.0, 75.0),
    "opus-4-1": ModelPrice(15.0, 75.0),
    "opus-4-20250514": ModelPrice(15.0, 75.0),
    "opus-20240229": ModelPrice(15.0, 75.0),
    "sonnet-5-5": ModelPrice(2.0, 10.0, cache_read=0.20),
    "sonnet-5": ModelPrice(2.0, 10.0),
    "sonnet-4-6": ModelPrice(3.0, 15.0),
    "sonnet-4-5": ModelPrice(3.0, 15.0),
    "sonnet-4-20250514": ModelPrice(3.0, 15.0),
    "sonnet-20250219": ModelPrice(3.0, 15.0),
    "sonnet-20241022": ModelPrice(3.0, 15.0),
    "sonnet-20240620": ModelPrice(3.0, 15.0),
    "sonnet-20240229": ModelPrice(3.0, 15.0),
    "haiku-5-5": ModelPrice(0.10, 0.50, long_prompt_threshold=100_000, long_prompt=ModelPrice(0.50, 2.50)),
    "haiku-4-5": ModelPrice(1.0, 5.0),
    "haiku-20241022": ModelPrice(0.80, 4.0),
    "haiku-20240307": ModelPrice(0.25, 1.25),
}

#: Rates assumed for a model the table does not know, with a logged warning.
FALLBACK_PRICE = ModelPrice(3.0, 15.0)

_warned_unpriced: set[str] = set()


def price_for(model: str, prices: Mapping[str, ModelPrice] = MODEL_PRICES) -> ModelPrice:
    """The rates for a model id, by its longest matching key in ``prices``."""
    model_lower = model.lower()
    matches = [key for key in prices if key in model_lower]
    if matches:
        return prices[max(matches, key=len)]
    if model not in _warned_unpriced:
        _warned_unpriced.add(model)
        logger.warning("bedrock_model_unpriced", extra={"model": model, "assumed": "fallback rates"})
    return FALLBACK_PRICE


def estimate_cost(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    prices: Mapping[str, ModelPrice] = MODEL_PRICES,
) -> float:
    """Estimated USD cost of one call, pricing cache reads and writes separately."""
    price = price_for(model, prices)
    prompt = input_tokens + cache_read_tokens + cache_write_tokens
    if (
        price.long_prompt is not None
        and price.long_prompt_threshold is not None
        and prompt > price.long_prompt_threshold
    ):
        price = price.long_prompt
    read_rate = price.cache_read if price.cache_read is not None else price.input * 0.1
    write_rate = price.cache_write if price.cache_write is not None else price.input * 1.25
    return (
        input_tokens * price.input
        + output_tokens * price.output
        + cache_read_tokens * read_rate
        + cache_write_tokens * write_rate
    ) / 1_000_000


DEFAULT_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"

#: Where ``invoke_with_tools`` stashes the ``messages`` list it sent, so
#: ``build_history`` can extend the real exchange without this provider holding
#: per-conversation state.  Underscored to keep it clear of Bedrock's own keys.
_REQUEST_MESSAGES_KEY = "_charter_request_messages"


class BedrockLLM:
    """Stateless async wrapper around AWS Bedrock Converse API.

    Implements ``LLMProvider`` protocol.  Per-call telemetry is returned
    on ``LLMResponse``; no mutable counters are kept on the instance.

    Usage::

        llm = BedrockLLM(profile_name="my-profile", region="us-east-1")
        resp = await llm.invoke("You are a helpful assistant.", "What is 2+2?")
        print(resp.text, resp.cost)
    """

    def __init__(
        self,
        *,
        profile_name: str | None = None,
        region: str = "us-east-1",
        model_id: str = DEFAULT_MODEL,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        connect_timeout: float = 120.0,
        read_timeout: float = 240.0,
        prices: Mapping[str, ModelPrice] | None = None,
    ) -> None:
        """Configure a Bedrock Converse client; nothing connects until first use.

        Args:
            profile_name: AWS profile to use; the default credential chain when None.
            region: AWS region of the Bedrock endpoint.
            model_id: Model to call when a request names none.
            max_tokens: Default output token limit.
            temperature: Default sampling temperature.
            connect_timeout: Seconds to wait for a connection.
            read_timeout: Seconds to wait for a response.
            prices: Rates for cost telemetry, overriding ``MODEL_PRICES`` by key.
        """
        self._profile_name = profile_name
        self._region = region
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        #: Rates used for cost telemetry; entries given here override the defaults.
        self._prices: dict[str, ModelPrice] = {**MODEL_PRICES, **(prices or {})}

    @cached_property
    def _client(self) -> Any:
        import boto3
        from botocore.config import Config

        session = boto3.Session(
            profile_name=self._profile_name,
            region_name=self._region,
        )
        # An agentic tool loop makes many sequential calls, and a long tool-using
        # turn can legitimately take minutes -- the default read timeout is far
        # too short for it.  Standard-mode retries cover throttling for free.
        return session.client(
            "bedrock-runtime",
            region_name=self._region,
            config=Config(
                connect_timeout=self._connect_timeout,
                read_timeout=self._read_timeout,
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )

    async def _converse(self, params: dict[str, Any], model: str, trace_id: str) -> dict[str, Any]:
        """Run ``converse`` off the event loop, keeping its spend if we are cancelled.

        boto3 is synchronous, so the call runs in a worker thread.  Cancelling
        the awaiting coroutine -- a phase timeout -- cannot stop that thread:
        the request completes and is billed regardless.  The future is shielded
        so it keeps running, and once it finishes its usage is charged to the
        ``spend_sink`` that was current when the call began.  Without this, a
        timed-out phase's last call is invisible to ``max_cost``.
        """
        loop = asyncio.get_running_loop()
        sink = spend_sink.get()
        future = loop.run_in_executor(None, lambda: self._client.converse(**params))
        try:
            raw: dict[str, Any] = await asyncio.shield(future)
        except asyncio.CancelledError:
            future.add_done_callback(lambda done: self._charge_orphaned(done, model, trace_id, sink))
            raise
        except Exception as exc:
            retryable = "Throttling" in str(exc) or "ServiceUnavailable" in str(exc)
            raise LLMError(f"Bedrock invocation failed: {exc}", retryable=retryable, raw=exc) from exc
        return raw

    def _charge_orphaned(
        self,
        done: asyncio.Future[dict[str, Any]],
        model: str,
        trace_id: str,
        sink: SpendSink | None,
    ) -> None:
        """Record the spend of a call whose awaiter was cancelled before it returned."""
        if done.cancelled() or done.exception() is not None:
            return
        raw = done.result()
        tokens_in, tokens_out, cost = self._usage(raw, model)
        logger.warning(
            "llm_call_completed_after_cancel",
            extra={"model": model, "trace_id": trace_id, "cost": cost, "charged": sink is not None},
        )
        if sink is not None:
            sink.record_llm_response(
                LLMResponse(
                    text="", tokens_in=tokens_in, tokens_out=tokens_out, cost=cost, model=model, trace_id=trace_id
                )
            )

    def _usage(self, raw: dict[str, Any], model: str) -> tuple[int, int, float]:
        """Extract token counts and cost from a ``converse`` response.

        Bedrock reports cache reads and writes separately and *excludes* them
        from ``inputTokens``.  They are counted as input tokens, and priced at
        their own rates.
        """
        usage = raw.get("usage", {})
        tokens_in = usage.get("inputTokens", 0)
        tokens_out = usage.get("outputTokens", 0)
        cache_read = usage.get("cacheReadInputTokens", 0)
        cache_write = usage.get("cacheWriteInputTokens", 0)
        cost = estimate_cost(
            model,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            prices=self._prices,
        )
        return tokens_in + cache_read + cache_write, tokens_out, cost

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
        """Send a single system+user turn and return the assistant response."""
        model = model_id or self.model_id
        params: dict[str, Any] = {
            "modelId": model,
            "system": [{"text": system_prompt}],
            "messages": [{"role": "user", "content": [{"text": user_message}]}],
            "inferenceConfig": {
                "maxTokens": max_tokens or self.max_tokens,
                "temperature": temperature if temperature is not None else self.temperature,
            },
        }

        raw = await self._converse(params, model, trace_id)

        blocks = raw.get("output", {}).get("message", {}).get("content", [])
        texts = [b["text"] for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str)]
        if not texts:
            raise LLMError(f"Bedrock response has no text content (stopReason={raw.get('stopReason', '')!r})")
        text = "".join(texts)
        tokens_in, tokens_out, cost = self._usage(raw, model)

        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            model=model,
            stop_reason=raw.get("stopReason", ""),
            trace_id=trace_id,
            raw=raw,
        )

    async def invoke_json(
        self,
        system_prompt: str,
        user_message: str,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Invoke and parse response as JSON. Raises LLMError on parse failure."""
        resp = await self.invoke(system_prompt, user_message, **kwargs)
        text = resp.text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMParseError(f"LLM response is not valid JSON: {exc}", response=resp, raw=exc) from exc

        return parsed, resp

    @staticmethod
    def _tool_config(tools: list[ToolSpec]) -> dict[str, Any]:
        """Translate ``ToolSpec`` entries into a Converse ``toolConfig``.

        ``prompt_description()`` is used rather than the bare description so the
        contract's when-to-use guidance actually reaches the model, and the JSON
        Schema nests under ``inputSchema.json`` -- one level deeper than most
        tool APIs put it.
        """
        return {
            "tools": [
                {
                    "toolSpec": {
                        "name": spec.name,
                        "description": spec.prompt_description(),
                        "inputSchema": {"json": spec.resolved_schema()},
                    }
                }
                for spec in tools
            ]
        }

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
        """Send a tool-enabled turn and return the model's response.

        ``history``, when present, is the full ``messages`` list this provider
        emitted from ``build_history`` -- it already contains the original user
        turn, so ``user_message`` is only used to seed the first request.
        """
        model = model_id or self.model_id
        messages: list[Any] = list(history) if history else [{"role": "user", "content": [{"text": user_message}]}]

        params: dict[str, Any] = {
            "modelId": model,
            "system": [{"text": system_prompt}],
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": max_tokens or self.max_tokens,
                "temperature": temperature if temperature is not None else self.temperature,
            },
        }
        if tools:
            params["toolConfig"] = self._tool_config(tools)

        raw = await self._converse(params, model, trace_id)

        # The loop hands ``build_history`` an empty list on the first round trip,
        # so the turns we just sent would be lost -- and a ``messages`` list that
        # opens on an assistant turn is rejected.  Carrying them on the response
        # keeps this provider stateless while letting ``build_history`` rebuild
        # the full exchange.
        raw[_REQUEST_MESSAGES_KEY] = messages

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in raw.get("output", {}).get("message", {}).get("content", []):
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                use = block["toolUse"]
                # ``input`` arrives already parsed; no JSON decoding needed.
                tool_calls.append(
                    ToolCall(
                        id=use.get("toolUseId", ""),
                        name=use.get("name", ""),
                        input=use.get("input") or {},
                    )
                )

        tokens_in, tokens_out, cost = self._usage(raw, model)

        return LLMResponse(
            text="\n".join(text_parts),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            model=model,
            # Already "tool_use" on this API, matching STOP_REASON_TOOL_USE.
            stop_reason=raw.get("stopReason", ""),
            trace_id=trace_id,
            raw=raw,
            tool_calls=tool_calls,
        )

    def build_history(
        self,
        history: list[Any],
        response: LLMResponse,
        results: list[ToolResult],
    ) -> list[Any]:
        """Append the assistant turn and its tool results to the message list.

        Bedrock requires the assistant message carrying the ``toolUse`` blocks to
        be echoed back **verbatim** -- it matches ``toolResult`` blocks against
        the previous turn's ``toolUse`` blocks and rejects the request outright
        if they don't line up.  So the raw message goes back unmodified rather
        than being reconstructed from ``response.tool_calls``.
        """
        # Prefer the messages actually sent: on the first round trip ``history``
        # is empty but the request already carried the user turn, and dropping it
        # would leave ``messages`` opening on an assistant turn.
        sent = response.raw.get(_REQUEST_MESSAGES_KEY)
        turns: list[Any] = list(sent) if sent else list(history)
        assistant = response.raw.get("output", {}).get("message")
        if assistant:
            turns.append(assistant)

        if results:
            turns.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": r.tool_use_id,
                                "content": [{"text": r.content_text}],
                                "status": "error" if r.is_error else "success",
                            }
                        }
                        for r in results
                    ],
                }
            )
        return turns
