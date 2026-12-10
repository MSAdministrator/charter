"""MCP client -- binds a Model Context Protocol server's tools into a ToolRegistry.

``MCPToolAdapter`` converts tool *descriptions* between MCP and ``ToolSpec``.
This module supplies the other half: actually *calling* them. An MCP server is
authoritative for both the schema and the behaviour of its tools, so bridging to
one is how a contract's declared tools get real implementations without
hand-writing a REST client per tool.

The transport is newline-delimited JSON-RPC over the server's stdin/stdout.

Trust boundaries:

- The server is spawned from an explicit argv list, never through a shell, so a
  tool name or argument chosen by a model cannot become a shell command.
- Tool arguments come from the model and are forwarded as JSON-RPC params
  without interpolation.
- Tool results are untrusted content that flows back into the next prompt.
  ``ToolRegistry`` bounds their size; nothing here evaluates them.
- A tool that fails comes back as ``is_error=True`` rather than raising, so the
  model can react instead of the run aborting.
- The server does not inherit this process's environment unless asked to. A
  run that holds cloud credentials for its LLM provider must not hand them to
  a third-party tool server by default.
- Server stderr is diagnostics for the operator's log, never tool content; it
  does not reach the model.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Iterable, Mapping, Sequence
from types import TracebackType
from typing import Any

from charter.errors import CharterError, NonRetryableToolError

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2024-11-05"
DEFAULT_TIMEOUT = 120.0

#: Max size of a single JSON-RPC response line. asyncio's stream default is
#: 64 KiB, which a large search result or other tool payload blows past -- a live
#: run hit ``LimitOverrunError`` on exactly that. 16 MiB is generous enough for
#: real payloads while still bounding memory; a line beyond it is refused with a
#: clear error rather than silently truncated.
STREAM_LIMIT = 16 * 1024 * 1024

#: How much of the server's most recent stderr is kept for diagnostics.
STDERR_TAIL_BYTES = 8 * 1024

#: Seconds ``close()`` gives the server to exit after SIGTERM before SIGKILL,
#: and after SIGKILL before giving up on reaping it.
TERMINATE_TIMEOUT = 10.0
KILL_TIMEOUT = 5.0

#: Environment variables a server gets when none are given and the parent's
#: environment is not inherited: enough to find executables, a home directory
#: and a locale, and nothing that looks like a credential.
MINIMAL_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TMPDIR",
        "TMP",
        "TEMP",
        "SYSTEMROOT",
        "USERPROFILE",
        "PATHEXT",
    }
)


def minimal_env() -> dict[str, str]:
    """The parent environment restricted to ``MINIMAL_ENV_KEYS``."""
    return {key: value for key, value in os.environ.items() if key in MINIMAL_ENV_KEYS}


class MCPError(CharterError):
    """The MCP server could not be reached or spoke something unparseable."""


class MCPToolError(MCPError, NonRetryableToolError):
    """The server ran the tool and reported ``isError``.

    Not retried: the server answered, so a retry repeats the call rather than
    recovering from a fault.
    """


class MCPStdioClient:
    """Speaks MCP over stdio to a server subprocess.

    Usage::

        async with MCPStdioClient(["npx", "tsx", "src/index.ts"], cwd=server) as mcp:
            names = [t["name"] for t in await mcp.list_tools()]
            registry.register_all(mcp.handlers_for(contract.tool_names()))

    One client owns one subprocess. Requests are issued sequentially and
    correlated by id, which is sufficient because ``ToolRegistry.dispatch_all``
    already serialises through this object's lock.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        inherit_env: bool = False,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        """Configure a client; the server starts on ``start()`` or ``async with``.

        Args:
            command: Server argv; run without a shell.
            cwd: Working directory for the server.
            env: Environment for the server.  When None, the server gets
                ``minimal_env()`` -- or this process's whole environment if
                ``inherit_env`` is set.  Pass the variables a server needs
                (an API key, say) explicitly rather than inheriting everything.
            inherit_env: Give the server this process's full environment when
                ``env`` is None.  Off by default so credentials held for other
                purposes do not leak to a tool server.
            timeout: Seconds to wait for each reply, measured from the request.

        Raises:
            ValueError: When ``command`` is empty.
        """
        if not command:
            raise ValueError("command must name an executable to spawn")
        self._command = list(command)
        self._cwd = cwd
        if env is not None:
            self._env: dict[str, str] | None = dict(env)
        else:
            self._env = None if inherit_env else minimal_env()
        self._timeout = timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._lock = asyncio.Lock()
        self._stderr_tail_buffer = bytearray()
        self._stderr_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> MCPStdioClient:
        """Start the server and complete the handshake, closing it if either fails."""
        try:
            await self.start()
            await self.initialize()
        except BaseException:
            # __aexit__ never runs when __aenter__ raises, so a failed handshake
            # would otherwise leave the server running.
            await self.close()
            raise
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        """Stop the server, however the block exited."""
        # The subprocess is torn down regardless of how the block exited, so the
        # exception triple is deliberately unused.
        await self.close()

    async def start(self) -> None:
        """Spawn the server subprocess.

        ``create_subprocess_exec`` takes an argv list -- no shell is involved, so
        nothing in the command or in later tool arguments can be interpreted as
        a shell metacharacter.
        """
        if self._proc is not None:
            return
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self._cwd,
                env=self._env,
                # A single tool result can be large; the 64 KiB default would
                # raise LimitOverrunError mid-read and corrupt the stream.
                limit=STREAM_LIMIT,
            )
        except OSError as exc:
            raise MCPError(f"Could not start MCP server {self._command[0]!r}: {exc}") from exc
        self._stderr_tail_buffer.clear()
        self._stderr_task = asyncio.create_task(self._drain_stderr(self._proc))

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        """Read stderr continuously, keeping only its most recent bytes.

        Left unread, the pipe fills, the server blocks writing a log line, and
        every request then times out -- with up to ``2 * STREAM_LIMIT`` buffered
        in this process meanwhile.
        """
        if proc.stderr is None:
            return
        try:
            while chunk := await proc.stderr.read(4096):
                self._stderr_tail_buffer.extend(chunk)
                overflow = len(self._stderr_tail_buffer) - STDERR_TAIL_BYTES
                if overflow > 0:
                    del self._stderr_tail_buffer[:overflow]
        except Exception as exc:
            logger.debug("mcp_stderr_drain_stopped", extra={"error": str(exc)})

    async def close(self) -> None:
        """Terminate the subprocess, escalating to kill if it ignores that.

        Always waits for the process to exit, so it is reaped rather than left
        as a zombie.
        """
        proc, self._proc = self._proc, None
        task, self._stderr_task = self._stderr_task, None
        try:
            if proc is not None and proc.returncode is None:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=TERMINATE_TIMEOUT)
                except (TimeoutError, ProcessLookupError):
                    logger.warning("mcp_server_ignored_terminate", extra={"command": self._command[0]})
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), timeout=KILL_TIMEOUT)
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def _stderr_tail(self, limit: int = 2000) -> str:
        """The server's most recent stderr, for the operator's log only.

        Never placed in an exception message: ``ToolRegistry`` turns a handler's
        exception text into tool content for the model, so server logs there
        would both leak whatever the server printed and hand it a prompt.
        """
        task = self._stderr_task
        if task is not None and not task.done():
            # The server is usually exiting when this is called; give the drain
            # a moment to collect its last words.
            await asyncio.wait({task}, timeout=0.5)
        data = bytes(self._stderr_tail_buffer[-limit:])
        return data.decode("utf-8", "replace").strip()

    async def _send(self, message: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise MCPError("MCP server is not running")
        proc.stdin.write((json.dumps(message) + "\n").encode())
        await proc.stdin.drain()

    async def _read_result(self, request_id: int) -> dict[str, Any]:
        """Read lines until the reply with ``request_id`` arrives.

        Servers interleave notifications and log lines with responses, so
        anything that is not the awaited reply is skipped rather than treated as
        a protocol violation.
        """
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise MCPError("MCP server is not running")

        # One deadline for the whole reply, not per line: a server streaming
        # notifications would otherwise reset the clock forever.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout

        while True:
            try:
                line = await asyncio.wait_for(proc.stdout.readline(), timeout=max(0.0, deadline - loop.time()))
            except TimeoutError as exc:
                raise MCPError(f"MCP server did not answer request {request_id} within {self._timeout}s") from exc
            except (ValueError, asyncio.LimitOverrunError) as exc:
                # A line past STREAM_LIMIT. readline leaves the stream position
                # undefined, so the session is unrecoverable -- fail clean rather
                # than resume and mis-frame the next reply. Ask for a smaller page.
                raise MCPError(
                    f"MCP response for request {request_id} exceeded the {STREAM_LIMIT}-byte read buffer; "
                    "request fewer results"
                ) from exc

            if not line:
                detail = await self._stderr_tail()
                logger.error(
                    "mcp_server_exited",
                    extra={"command": self._command[0], "request_id": request_id, "stderr_tail": detail},
                )
                raise MCPError(
                    f"MCP server {self._command[0]!r} closed its output before answering request {request_id}; "
                    "its stderr is in the log"
                )

            try:
                message = json.loads(line.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                # Servers commonly emit plain-text banners on stdout; ignoring a
                # non-JSON line is more robust than failing the whole session.
                continue

            if isinstance(message, dict) and message.get("id") == request_id:
                if "error" in message:
                    raise MCPError(f"MCP server returned an error for request {request_id}: {message['error']}")
                result = message.get("result")
                return result if isinstance(result, dict) else {}

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        async with self._lock:
            self._next_id += 1
            request_id = self._next_id
            await self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
            return await self._read_result(request_id)

    async def initialize(self) -> None:
        """Perform the MCP handshake."""
        await self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "charter", "version": "1"},
            },
        )
        async with self._lock:
            await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return the server's ``tools/list`` descriptors."""
        result = await self._request("tools/list")
        tools = result.get("tools", [])
        return list(tools) if isinstance(tools, list) else []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[Any, bool]:
        """Invoke one tool. Returns ``(content, is_error)``.

        Per the MCP spec a result carries a ``content`` list of typed blocks and
        an ``isError`` flag. Text blocks are joined; anything else is handed back
        structurally for the caller to serialise.
        """
        result = await self._request("tools/call", {"name": name, "arguments": arguments})

        blocks = result.get("content", [])
        is_error = bool(result.get("isError", False))

        if isinstance(blocks, list):
            texts = [b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text" and "text" in b]
            if texts and len(texts) == len([b for b in blocks if isinstance(b, dict)]):
                return "\n".join(texts), is_error
            if blocks:
                return blocks, is_error

        return result.get("structuredContent", result), is_error

    def handlers_for(self, names: Iterable[str]) -> dict[str, Any]:
        """Build ``ToolRegistry``-compatible handlers for the named tools.

        Only the names asked for are bound, so a server offering tools a
        contract never declared cannot widen what the agent can reach.
        """

        def make(tool_name: str) -> Any:
            async def handler(payload: dict[str, Any]) -> Any:
                content, is_error = await self.call_tool(tool_name, payload)
                if is_error:
                    # Surfacing as an exception lets ToolRegistry mark the result
                    # is_error and hand the model something it can correct.
                    raise MCPToolError(f"{tool_name} failed: {content}")
                return content

            return handler

        return {name: make(name) for name in names}
