"""A minimal MCP server over stdio, for the example mock servers.

Speaks newline-delimited JSON-RPC 2.0 on stdin/stdout: ``initialize``,
``notifications/initialized``, ``tools/list`` and ``tools/call``.  Enough for
``charter.providers.mcp_client.MCPStdioClient`` to bind the tools; not a
general MCP implementation.

Tool handlers are plain functions taking the argument dict and returning
anything JSON-serialisable.  Arguments are checked against the tool's declared
``required`` properties before the handler runs, and a handler that raises is
reported as an ``isError`` result rather than killing the server.

Diagnostics go to stderr, which the charter client keeps out of tool content.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any

ToolFn = Callable[[dict[str, Any]], Any]

PROTOCOL_VERSION = "2024-11-05"


class ToolError(Exception):
    """Raised by a tool handler to return an ``isError`` result with a message."""


def _write(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def _result(request_id: Any, result: dict[str, Any]) -> None:
    _write({"jsonrpc": "2.0", "id": request_id, "result": result})


def _error(request_id: Any, code: int, message: str) -> None:
    _write({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}})


def _text(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _call(tools: dict[str, tuple[dict[str, Any], ToolFn]], params: dict[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    if not isinstance(name, str) or name not in tools:
        return _text(f"unknown tool: {name!r}", is_error=True)
    schema, fn = tools[name]
    arguments = params.get("arguments") or {}
    if not isinstance(arguments, dict):
        return _text("arguments must be an object", is_error=True)
    missing = [key for key in schema.get("required", []) if key not in arguments]
    if missing:
        return _text(f"{name}: missing required argument(s): {', '.join(missing)}", is_error=True)
    try:
        return _text(fn(arguments))
    except ToolError as exc:
        return _text(str(exc), is_error=True)
    except Exception as exc:
        print(f"{name} raised {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return _text(f"{name} failed: {type(exc).__name__}", is_error=True)


def serve(name: str, tools: dict[str, tuple[dict[str, Any], ToolFn]], descriptions: dict[str, str]) -> None:
    """Answer requests on stdin until it closes.

    Args:
        name: Server name reported in ``initialize``.
        tools: Tool name to ``(input_schema, handler)``.
        descriptions: Tool name to the description advertised in ``tools/list``.
    """
    listing = [
        {"name": tool, "description": descriptions.get(tool, ""), "inputSchema": schema}
        for tool, (schema, _fn) in tools.items()
    ]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            print(f"ignoring non-JSON line: {line[:80]!r}", file=sys.stderr, flush=True)
            continue
        if not isinstance(message, dict):
            continue
        request_id = message.get("id")
        method = message.get("method")
        if request_id is None:
            continue  # a notification; nothing to answer
        if method == "initialize":
            _result(
                request_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": name, "version": "0.1"},
                },
            )
        elif method == "tools/list":
            _result(request_id, {"tools": listing})
        elif method == "tools/call":
            _result(request_id, _call(tools, message.get("params") or {}))
        else:
            _error(request_id, -32601, f"method not found: {method}")
