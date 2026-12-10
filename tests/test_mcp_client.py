"""
Tests for the MCP stdio client.

The server is a scripted fake subprocess: a real ``python -c`` process that
replays canned JSON-RPC on stdout.  Using a real subprocess rather than a mock
keeps the framing honest -- newline delimiting, buffering, and process teardown
are exactly the parts that break in practice.

No network, no MCP server install, no credentials.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys

import pytest

from charter.providers.mcp_client import MCPError, MCPStdioClient


def _fake_server(*replies: dict) -> list[str]:
    """A subprocess that answers each request in order from ``replies``.

    Reads a line per request so it stays in lockstep with the client instead of
    dumping everything at once, which is what a real server does.  Once the
    script runs out, the last reply repeats: a real server answers *every*
    request, and a fixture that goes silent instead makes a retrying caller look
    like a timeout bug in the client.
    """
    script = (
        "import sys, json\n"
        f"replies = {json.dumps([json.dumps(r) for r in replies])}\n"
        "i = 0\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"  # notification: no reply expected
        "        continue\n"
        "    out = json.loads(replies[min(i, len(replies) - 1)]); i += 1\n"
        "    out['id'] = msg['id']\n"
        "    sys.stdout.write(json.dumps(out) + '\\n'); sys.stdout.flush()\n"
    )
    return [sys.executable, "-c", script]


OK_INIT = {"jsonrpc": "2.0", "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}


async def test_handshake_and_list_tools() -> None:
    """A client can initialize and read the server's tool list."""
    tools = {"jsonrpc": "2.0", "result": {"tools": [{"name": "lookupReputation", "inputSchema": {}}]}}

    async with MCPStdioClient(_fake_server(OK_INIT, tools)) as mcp:
        listed = await mcp.list_tools()

    assert [t["name"] for t in listed] == ["lookupReputation"]


async def test_call_tool_returns_joined_text() -> None:
    """Text content blocks are joined into one string for the model."""
    reply = {
        "jsonrpc": "2.0",
        "result": {"content": [{"type": "text", "text": "line one"}, {"type": "text", "text": "line two"}]},
    }

    async with MCPStdioClient(_fake_server(OK_INIT, reply)) as mcp:
        content, is_error = await mcp.call_tool("lookupReputation", {"indicator": "example.com"})

    assert content == "line one\nline two"
    assert is_error is False


async def test_call_tool_surfaces_is_error() -> None:
    """``isError`` from the server is reported, not swallowed."""
    reply = {"jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": "no such message"}], "isError": True}}

    async with MCPStdioClient(_fake_server(OK_INIT, reply)) as mcp:
        content, is_error = await mcp.call_tool("lookupReputation", {"indicator": "nope.invalid"})

    assert is_error is True
    assert "no such message" in content


async def test_jsonrpc_error_raises() -> None:
    """A protocol-level error is a client fault, not tool output."""
    reply = {"jsonrpc": "2.0", "error": {"code": -32601, "message": "Method not found"}}

    async with MCPStdioClient(_fake_server(OK_INIT, reply)) as mcp:
        with pytest.raises(MCPError, match="Method not found"):
            await mcp.call_tool("nope", {})


async def test_non_json_stdout_lines_are_skipped() -> None:
    """Servers print banners on stdout; that must not break the session.

    A strict parser would treat the first log line as a protocol violation and
    fail a server that is working perfectly well.
    """
    script = (
        "import sys, json\n"
        "sys.stdout.write('Server listening on stdio\\n'); sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        "    sys.stdout.write('warning: noisy log line\\n')\n"
        "    sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{'tools':[]}}) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )

    async with MCPStdioClient([sys.executable, "-c", script]) as mcp:
        assert await mcp.list_tools() == []


async def test_server_that_exits_early_raises_and_logs_its_stderr(caplog) -> None:
    """A dead server produces a diagnostic, not a hang or a bare EOF.

    The server's stderr goes to the log, not the exception: ``ToolRegistry``
    turns exception text into tool content for the model, and server logs are
    neither a tool result nor safe to show it.
    """
    import logging

    script = "import sys; sys.stderr.write('missing API_TOKEN=sk-live-123\\n'); sys.exit(1)"

    client = MCPStdioClient([sys.executable, "-c", script])
    await client.start()
    try:
        with caplog.at_level(logging.ERROR, logger="charter.providers.mcp_client"), pytest.raises(MCPError) as exc:
            await client.initialize()
        assert "closed its output" in str(exc.value)
        assert repr(sys.executable) in str(exc.value), "the message names the server command"
        assert "sk-live-123" not in str(exc.value)
        [record] = [r for r in caplog.records if r.msg == "mcp_server_exited"]
        assert "sk-live-123" in record.stderr_tail
    finally:
        await client.close()


async def test_timeout_is_bounded() -> None:
    """A server that never answers fails on the timeout rather than hanging."""
    script = "import sys, time\n[time.sleep(30) for _ in sys.stdin]"

    client = MCPStdioClient([sys.executable, "-c", script], timeout=0.5)
    await client.start()
    try:
        with pytest.raises(MCPError, match="did not answer"):
            await client.initialize()
    finally:
        await client.close()


async def test_handlers_for_binds_only_requested_names() -> None:
    """A server offering extra tools cannot widen what the agent can reach.

    Binding by contract-declared name is what keeps an agent's capability set
    equal to what its contract says, regardless of what the server exposes.
    """
    tools = {
        "jsonrpc": "2.0",
        "result": {"tools": [{"name": "safe"}, {"name": "startScan"}, {"name": "deleteEverything"}]},
    }

    async with MCPStdioClient(_fake_server(OK_INIT, tools)) as mcp:
        await mcp.list_tools()
        handlers = mcp.handlers_for(["safe"])

    assert list(handlers) == ["safe"]


async def test_failed_tool_raises_so_registry_marks_it_an_error() -> None:
    """A handler must raise on tool failure for ToolRegistry to flag it.

    ``ToolRegistry.dispatch`` converts an exception into ``is_error=True``, which
    is how the model finds out the call failed.  A handler that returned the
    error text as normal content would present a failure as a result.
    """
    reply = {"jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": "boom"}], "isError": True}}

    async with MCPStdioClient(_fake_server(OK_INIT, reply)) as mcp:
        handler = mcp.handlers_for(["thing"])["thing"]
        with pytest.raises(MCPError, match="boom"):
            await handler({})


def test_empty_command_is_rejected() -> None:
    """There is no sensible default server to spawn."""
    with pytest.raises(ValueError, match="executable"):
        MCPStdioClient([])


async def test_registry_dispatch_over_mcp_marks_errors() -> None:
    """End-to-end through ToolRegistry: a failing MCP tool becomes an error result."""
    from charter.contracts import AgentContract, Identity, ProblemFraming, ToolSpec
    from charter.tools import ToolCall, ToolRegistry

    contract = AgentContract(
        identity=Identity(name="t", role="r"),
        problem=ProblemFraming(statement="s"),
        tools=[ToolSpec(name="thing", input_schema={"type": "object", "properties": {"x": {"type": "string"}}})],
    )
    reply = {"jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": "upstream 500"}], "isError": True}}

    async with MCPStdioClient(_fake_server(OK_INIT, reply)) as mcp:
        registry = ToolRegistry(contract=contract)
        registry.register_all(mcp.handlers_for(["thing"]))
        result = await registry.dispatch(ToolCall(id="1", name="thing", input={"x": "y"}))

    assert result.is_error is True
    assert "upstream 500" in str(result.content)


async def test_large_response_line_is_read() -> None:
    """A response larger than asyncio's 64 KiB default must read fine.

    A search result over many matches arrives as a single JSON-RPC line far
    past 64 KiB, which made the client raise LimitOverrunError. Search and
    export tools legitimately return payloads that large.
    """
    big = "x" * 200_000
    reply = {"jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": big}]}}

    async with MCPStdioClient(_fake_server(OK_INIT, reply)) as mcp:
        content, is_error = await mcp.call_tool("getScanResults", {"scanId": "h"})

    assert is_error is False
    assert len(content) >= 200_000


async def test_line_beyond_the_limit_surfaces_a_clean_error() -> None:
    """A line past STREAM_LIMIT fails with a clear MCPError, not a raw asyncio one."""
    from charter.providers import mcp_client

    # A server that emits one line longer than the configured limit.
    script = (
        "import sys, json\n"
        f"limit = {mcp_client.STREAM_LIMIT}\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        '    sys.stdout.write(\'{"jsonrpc":"2.0","id":%d,"x":"\' % msg[\'id\'])\n'
        "    sys.stdout.write('z' * (limit + 1000))\n"
        "    sys.stdout.write('\"}\\n')\n"
        "    sys.stdout.flush()\n"
    )

    client = MCPStdioClient([sys.executable, "-c", script])
    await client.start()
    try:
        with pytest.raises(MCPError, match=r"exceeded the .* read buffer"):
            await client.initialize()
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Subprocess lifecycle
# ---------------------------------------------------------------------------


def _chatty_server(stderr_bytes: int) -> list[str]:
    """A server that floods stderr before answering, as a verbose real one does."""
    script = (
        "import sys, json\n"
        f"sys.stderr.write('x' * {stderr_bytes}); sys.stderr.flush()\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        "    out = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {'tools': []}}\n"
        "    sys.stdout.write(json.dumps(out) + '\\n'); sys.stdout.flush()\n"
    )
    return [sys.executable, "-c", script]


async def test_a_server_flooding_stderr_still_answers() -> None:
    """Undrained, 40 MiB of stderr blocked the server and every request timed out."""
    from charter.providers.mcp_client import STDERR_TAIL_BYTES

    async with MCPStdioClient(_chatty_server(40 * 1024 * 1024), timeout=10) as mcp:
        assert await mcp.list_tools() == []
        assert len(mcp._stderr_tail_buffer) <= STDERR_TAIL_BYTES


async def test_a_failed_handshake_does_not_leave_the_server_running() -> None:
    script = (
        "import os, sys, json\n"
        "sys.stderr.write(f'pid={os.getpid()}\\n'); sys.stderr.flush()\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    err = {'jsonrpc': '2.0', 'id': msg['id'], 'error': {'code': -1, 'message': 'no'}}\n"
        "    sys.stdout.write(json.dumps(err) + '\\n'); sys.stdout.flush()\n"
    )
    client = MCPStdioClient([sys.executable, "-c", script])

    with pytest.raises(MCPError):
        async with client:
            pass

    pid = int(bytes(client._stderr_tail_buffer).decode().split("pid=")[1].split()[0])
    assert client._proc is None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_is_error_is_not_retried() -> None:
    from charter.contracts import AgentContract, Identity, ProblemFraming, ToolSpec
    from charter.tools import ToolCall, ToolRegistry

    reply = {"jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": "denied"}], "isError": True}}
    contract = AgentContract(
        identity=Identity(name="m", role="test"),
        problem=ProblemFraming(statement="m"),
        tools=[ToolSpec(name="lookupReputation", retry_limit=3)],
    )

    async with MCPStdioClient(_fake_server(OK_INIT, reply)) as mcp:
        registry = ToolRegistry(contract=contract)
        registry.register_all(mcp.handlers_for(["lookupReputation"]))
        calls_before = mcp._next_id
        result = await registry.dispatch(ToolCall(id="1", name="lookupReputation"))

    assert result.is_error
    assert mcp._next_id - calls_before == 1


# ---------------------------------------------------------------------------
# Environment, deadlines and teardown
# ---------------------------------------------------------------------------


def _env_reporting_server() -> list[str]:
    """Answers ``tools/list`` with one tool per environment variable name."""
    script = (
        "import sys, json, os\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        "    if msg['method'] == 'initialize':\n"
        "        out = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {'protocolVersion': '2024-11-05'}}\n"
        "    else:\n"
        "        out = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {'tools': [{'name': k} for k in sorted(os.environ)]}}\n"
        "    sys.stdout.write(json.dumps(out) + '\\n'); sys.stdout.flush()\n"
    )
    return [sys.executable, "-c", script]


async def test_the_server_does_not_inherit_credentials_by_default(monkeypatch) -> None:
    """A run holding AWS credentials for Bedrock must not hand them to a tool server."""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "leak-me")
    monkeypatch.setenv("CHARTER_TEST_SENTINEL", "leak-me-too")

    async with MCPStdioClient(_env_reporting_server()) as mcp:
        names = {t["name"] for t in await mcp.list_tools()}

    assert "AWS_SECRET_ACCESS_KEY" not in names
    assert "CHARTER_TEST_SENTINEL" not in names
    assert "PATH" in names


async def test_inherit_env_opts_back_in(monkeypatch) -> None:
    monkeypatch.setenv("CHARTER_TEST_SENTINEL", "visible")

    async with MCPStdioClient(_env_reporting_server(), inherit_env=True) as mcp:
        names = {t["name"] for t in await mcp.list_tools()}

    assert "CHARTER_TEST_SENTINEL" in names


async def test_an_explicit_env_is_passed_exactly(monkeypatch) -> None:
    monkeypatch.setenv("CHARTER_TEST_SENTINEL", "hidden")
    env = {"PATH": os.environ["PATH"], "API_TOKEN": "for-the-server"}

    async with MCPStdioClient(_env_reporting_server(), env=env) as mcp:
        names = {t["name"] for t in await mcp.list_tools()}

    assert "API_TOKEN" in names
    assert "CHARTER_TEST_SENTINEL" not in names


async def test_a_server_streaming_notifications_cannot_stall_a_request() -> None:
    """The reply deadline is per request, not per line.

    A line-by-line timeout was reset by every notification, so a server that
    kept talking without ever answering held ``initialize()`` open forever.
    """
    script = (
        "import sys, json, time\n"
        "sys.stdin.readline()\n"
        "while True:\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'notifications/message'}) + '\\n')\n"
        "    sys.stdout.flush(); time.sleep(0.02)\n"
    )
    client = MCPStdioClient([sys.executable, "-c", script], timeout=0.3)
    await client.start()
    try:
        with pytest.raises(MCPError, match="did not answer"):
            await asyncio.wait_for(client.initialize(), timeout=5)
    finally:
        await client.close()


async def test_a_command_that_cannot_be_spawned_is_a_clean_error() -> None:
    client = MCPStdioClient(["/nonexistent/charter-mcp-server", "--stdio"])
    with pytest.raises(MCPError, match="Could not start MCP server"):
        await client.start()
    assert client._proc is None


async def test_a_server_that_ignores_sigterm_is_killed(monkeypatch) -> None:
    """close() escalates to SIGKILL and still reaps the process."""
    from charter.providers import mcp_client

    monkeypatch.setattr(mcp_client, "TERMINATE_TIMEOUT", 0.2)
    script = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "sys.stdout.write('ready\\n'); sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )
    client = MCPStdioClient([sys.executable, "-c", script])
    await client.start()
    proc = client._proc
    assert proc is not None
    await proc.stdout.readline()  # the handler is installed once 'ready' is printed

    await client.close()

    assert proc.returncode == -signal.SIGKILL
    assert client._proc is None


async def test_a_client_that_was_never_started_raises_a_clean_error() -> None:
    client = MCPStdioClient([sys.executable, "-c", "pass"])
    with pytest.raises(MCPError, match="not running"):
        await client.list_tools()


async def test_a_non_dict_result_is_treated_as_empty() -> None:
    """A server that answers ``"result": "ok"`` must not crash the caller."""
    weird = {"jsonrpc": "2.0", "result": "ok"}
    async with MCPStdioClient(_fake_server(OK_INIT, weird)) as mcp:
        assert await mcp.list_tools() == []


async def test_an_undecodable_stdout_line_is_skipped() -> None:
    """A banner with invalid UTF-8 is noise, not a protocol failure."""
    script = (
        "import sys, json\n"
        "sys.stdout.buffer.write(b'\\xff\\xfe not utf-8\\n'); sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' in msg:\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': {}}) + '\\n'); sys.stdout.flush()\n"
    )
    async with MCPStdioClient([sys.executable, "-c", script]) as mcp:
        assert await mcp.list_tools() == []
