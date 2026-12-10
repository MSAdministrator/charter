"""Tool execution -- turns declarative ``ToolSpec`` entries into callable tools.

A contract declares *what* a tool is (name, description, when to use it, how
much to trust it).  A ``ToolRegistry`` binds those names to async callables and
executes them on the agent's behalf, enforcing the limits the contract already
declares: per-tool timeout, retry limit, and trust level.

Dispatch is a name lookup against explicitly registered callables.  A tool name
chosen by an LLM can only ever select something the application registered --
there is no dynamic import, attribute lookup, or evaluation anywhere in this
path.

Trust boundaries, stated plainly because the framework cannot enforce them for
you:

- **Tool inputs are untrusted.**  They are produced by an LLM, which may be
  acting on content an attacker controls.  The registry passes them to the
  handler unmodified; validating them is the handler's job.
- **Tool results are untrusted.**  They flow back into the next prompt, which
  makes a tool that reads attacker-controlled data an indirect prompt-injection
  vector.  Results are truncated to bound context growth, not sanitized.
- **Approval gating fails closed.**  A tool whose trust level requires approval
  is denied when no approval callback is configured, and a tool with no declared
  ``ToolSpec`` is treated as ``UNTRUSTED``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Any

from pydantic import BaseModel, Field

from .contracts import AgentContract, ToolSpec
from .errors import NonRetryableToolError
from .types import ToolTrustLevel

logger = logging.getLogger(__name__)

#: A tool implementation: takes the LLM-supplied input dict, returns any
#: JSON-serializable result.  Async so tools can do I/O.
ToolHandler = Callable[[dict[str, Any]], Awaitable[Any]]

#: Approval hook consulted before running a tool whose trust level requires it.
#: Only a return value of exactly ``True`` approves the call.
ApprovalCallback = Callable[["ToolCall", ToolSpec], Awaitable[bool]]

DEFAULT_MAX_RESULT_CHARS = 100_000


class ToolCall(BaseModel):
    """A tool invocation requested by the model."""

    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """The outcome of a tool invocation, ready to return to the model."""

    tool_use_id: str
    name: str = ""
    content: Any = None
    is_error: bool = False
    truncated: bool = False
    duration_seconds: float | None = None

    @property
    def content_text(self) -> str:
        """Content rendered as text, for providers that only accept strings."""
        if isinstance(self.content, str):
            return self.content
        import json

        try:
            return json.dumps(self.content, default=str)
        except (TypeError, ValueError):
            return str(self.content)


class ToolRegistry:
    """Binds tool names to implementations and executes them under contract limits.

    Usage::

        registry = ToolRegistry(contract=contract)
        registry.register("lookup_reputation", lookup_reputation)

        missing = registry.validate_against(contract)   # declared but unbound

    Approval can be required by trust level (``require_approval_at``) or by exact
    tool name (``require_approval_for``).  The latter exists because a trust level
    describes how much to believe a tool's *output*, not whether it mutates
    state -- a read-only enrichment and a job-creating write can share one.

    Every failure mode -- unknown tool, denied approval, timeout, handler
    exception -- comes back as a ``ToolResult`` with ``is_error=True`` rather
    than an exception.  The model sees the error and can correct itself, which
    is usually more useful than aborting the run; and a tool that raises can
    never take down the agent loop.
    """

    def __init__(
        self,
        *,
        contract: AgentContract | None = None,
        approval_callback: ApprovalCallback | None = None,
        require_approval_at: Iterable[ToolTrustLevel] = (),
        require_approval_for: Iterable[str] = (),
        max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
        require_schema: bool = False,
    ) -> None:
        """Create a registry.

        Args:
            contract: Declares the tools, their trust levels and limits.
            approval_callback: Asked before a gated tool runs; only ``True``
                approves.
            require_approval_at: Trust levels that need approval.
            require_approval_for: Tool names that need approval.
            max_result_chars: Longest tool result passed back to the model.
            require_schema: Withhold tools with no declared input schema.
        """
        self._handlers: dict[str, ToolHandler] = {}
        self._contract = contract
        self._approval_callback = approval_callback
        self._require_approval_at = set(require_approval_at)
        self._require_approval_for = set(require_approval_for)
        self._max_result_chars = max_result_chars
        self._require_schema = require_schema

    def register(self, name: str, handler: ToolHandler) -> None:
        """Bind a tool name to an implementation."""
        self._handlers[name] = handler

    def register_all(self, handlers: Mapping[str, ToolHandler]) -> None:
        """Bind several tools at once."""
        for name, handler in handlers.items():
            self.register(name, handler)

    def get(self, name: str) -> ToolHandler | None:
        """The handler bound to this name, or ``None``."""
        return self._handlers.get(name)

    def names(self) -> list[str]:
        """Names of the registered tools, sorted."""
        return sorted(self._handlers)

    def validate_against(self, contract: AgentContract) -> list[str]:
        """Return contract-declared tool names that have no registered handler.

        Empty means every declared tool is callable.  Mirrors
        ``WorkflowExecutor.validate_handlers``.
        """
        return [t.name for t in contract.tools if t.name not in self._handlers]

    def specs_for(self, contract: AgentContract | None = None) -> list[ToolSpec]:
        """Return the ToolSpecs that are both declared and registered.

        Only registered tools are offered to the model -- advertising a tool
        with no implementation invites a call that can only fail.

        With ``require_schema=True``, tools that fall back to the permissive
        schema are withheld too: without declared parameters the model is
        guessing argument names, so a deployment that would rather lose a
        capability than field malformed calls can opt out of offering them.
        """
        source = contract or self._contract
        if source is None:
            return []

        offered = [t for t in source.tools if t.name in self._handlers]
        if not self._require_schema:
            return offered

        specified: list[ToolSpec] = []
        for spec in offered:
            if spec.has_declared_schema():
                specified.append(spec)
            else:
                logger.warning("tool_withheld_no_schema", extra={"tool": spec.name})
        return specified

    def unspecified_tools(self, contract: AgentContract | None = None) -> list[str]:
        """Registered tools with no declared input schema.

        These are callable but the model has to guess their arguments, which
        makes handler-side input validation load-bearing for them.
        """
        source = contract or self._contract
        if source is None:
            return []
        return [t.name for t in source.tools if t.name in self._handlers and not t.has_declared_schema()]

    def _spec(self, name: str) -> ToolSpec | None:
        if self._contract is None:
            return None
        return self._contract.get_tool(name)

    async def _approve(self, call: ToolCall, spec: ToolSpec | None) -> tuple[bool, str]:
        """Check the approval gate. Returns (allowed, denial_reason).

        Runs *before* the tool's ``timeout_seconds`` and outside its retry loop,
        which is what makes an interactive gate viable: a human deliberating is
        not a slow tool, and a prompt inside the timeout would be cancelled and
        then re-shown by the retry.

        Fails closed: a tool that requires approval is denied when no callback is
        configured.  An approval hook that raises is also a denial -- a broken
        gate must not become an open one.
        """
        # No declared spec means nothing vouches for the tool, so it gets the
        # lowest trust rather than a middling default that skips the gate.
        trust = spec.trust_level if spec else ToolTrustLevel.UNTRUSTED
        by_trust = trust in self._require_approval_at
        by_name = call.name in self._require_approval_for
        if not (by_trust or by_name):
            return True, ""

        if self._approval_callback is None:
            reason = "is listed in require_approval_for" if by_name else f"has trust level '{trust.value}'"
            return False, f"Tool '{call.name}' {reason} which requires approval, but no approval callback is configured"

        if spec is None:
            return False, f"Tool '{call.name}' requires approval but has no declared ToolSpec"

        try:
            approved = await self._approval_callback(call, spec)
        except Exception as exc:
            logger.warning("tool_approval_error", extra={"tool": call.name, "error": str(exc)})
            return False, f"Approval check for '{call.name}' failed: {exc}"

        # Identity, not truthiness: a callback returning "no", a non-empty
        # list or any other truthy non-answer must not approve a gated call.
        if approved is not True:
            return False, f"Tool '{call.name}' was denied by the approval callback"
        return True, ""

    async def dispatch(self, call: ToolCall, *, spec: ToolSpec | None = None) -> ToolResult:
        """Execute one tool call and return its result.

        Applies the declared ``timeout_seconds`` and ``retry_limit`` from the
        tool's ``ToolSpec`` when one is available.  Never raises.
        """
        resolved = spec or self._spec(call.name)
        handler = self._handlers.get(call.name)

        if handler is None:
            available = ", ".join(self.names()) or "(none)"
            logger.warning("tool_not_registered", extra={"tool": call.name})
            return ToolResult(
                tool_use_id=call.id,
                name=call.name,
                content=f"Unknown tool '{call.name}'. Available tools: {available}",
                is_error=True,
            )

        allowed, denial = await self._approve(call, resolved)
        if not allowed:
            logger.warning("tool_approval_denied", extra={"tool": call.name})
            return ToolResult(tool_use_id=call.id, name=call.name, content=denial, is_error=True)

        timeout = resolved.timeout_seconds if resolved else 30.0
        attempts = 1 + (resolved.retry_limit if resolved else 0)
        loop = asyncio.get_running_loop()
        started = loop.time()
        last_error = ""

        for attempt in range(attempts):
            try:
                raw = await asyncio.wait_for(handler(dict(call.input)), timeout=timeout)
            except NonRetryableToolError as exc:
                last_error = f"Tool '{call.name}' failed: {exc}"
                break
            except TimeoutError:
                last_error = f"Tool '{call.name}' timed out after {timeout}s"
                if attempt < attempts - 1:
                    logger.warning("tool_timeout_retry", extra={"tool": call.name, "attempt": attempt + 1})
                    continue
            except Exception as exc:
                last_error = f"Tool '{call.name}' failed: {exc}"
                if attempt < attempts - 1:
                    logger.warning(
                        "tool_error_retry",
                        extra={"tool": call.name, "attempt": attempt + 1, "error": str(exc)},
                    )
                    continue
            else:
                content, truncated = self._bound(raw)
                return ToolResult(
                    tool_use_id=call.id,
                    name=call.name,
                    content=content,
                    is_error=False,
                    truncated=truncated,
                    duration_seconds=loop.time() - started,
                )

        return ToolResult(
            tool_use_id=call.id,
            name=call.name,
            content=last_error,
            is_error=True,
            duration_seconds=loop.time() - started,
        )

    async def dispatch_all(
        self,
        calls: list[ToolCall],
        *,
        specs: Mapping[str, ToolSpec] | None = None,
    ) -> list[ToolResult]:
        """Execute several tool calls concurrently, preserving order.

        Args:
            calls: The tool calls to execute.
            specs: Specs to apply by tool name, overriding the registry's own
                contract.  The tool loop passes the specs it offered, so a
                registry built without a contract still enforces their trust
                levels, timeouts and retry limits.

        Returns:
            One result per call, in the order given.
        """
        if not calls:
            return []
        by_name = specs or {}
        results = await asyncio.gather(
            *(self.dispatch(c, spec=by_name.get(c.name)) for c in calls),
            return_exceptions=True,
        )
        out: list[ToolResult] = []
        for call, result in zip(calls, results, strict=True):
            if isinstance(result, BaseException):
                # dispatch() is written not to raise; this is a backstop so a
                # bug in it degrades to an error result instead of killing the run.
                logger.exception("tool_dispatch_crashed", extra={"tool": call.name})
                out.append(
                    ToolResult(
                        tool_use_id=call.id,
                        name=call.name,
                        content=f"Tool dispatch failed unexpectedly: {result}",
                        is_error=True,
                    )
                )
            else:
                out.append(result)
        return out

    def _bound(self, raw: Any) -> tuple[Any, bool]:
        """Truncate oversized output before it re-enters the prompt.

        Tool output is untrusted and flows into the next request, so its size
        drives both context growth and cost.  Structured results are preserved
        as-is when small enough; oversized ones degrade to truncated text.
        """
        if raw is None:
            return "", False

        if isinstance(raw, str):
            if len(raw) <= self._max_result_chars:
                return raw, False
            return raw[: self._max_result_chars] + "\n... [truncated]", True

        import json

        try:
            rendered = json.dumps(raw, default=str)
        except (TypeError, ValueError):
            rendered = str(raw)

        if len(rendered) <= self._max_result_chars:
            return raw, False
        return rendered[: self._max_result_chars] + "\n... [truncated]", True
