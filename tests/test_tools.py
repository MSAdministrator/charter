"""Tests for charter.tools -- tool registry, dispatch, and gating."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from charter.contracts import AgentContract, Identity, ProblemFraming, ToolSpec
from charter.tools import ToolCall, ToolRegistry
from charter.types import ToolTrustLevel


def _contract(*tools: ToolSpec) -> AgentContract:
    return AgentContract(
        identity=Identity(name="tool-test", role="test"),
        problem=ProblemFraming(statement="Exercise tool dispatch"),
        tools=list(tools),
    )


def _call(name: str, **kwargs: Any) -> ToolCall:
    return ToolCall(id=f"call-{name}", name=name, input=kwargs)


async def _echo(payload: dict[str, Any]) -> dict[str, Any]:
    return {"echoed": payload}


# ---------------------------------------------------------------------------
# Registration and validation
# ---------------------------------------------------------------------------


def test_validate_against_reports_unregistered_tools() -> None:
    contract = _contract(ToolSpec(name="a"), ToolSpec(name="b"), ToolSpec(name="c"))
    registry = ToolRegistry(contract=contract)
    registry.register("a", _echo)

    missing = registry.validate_against(contract)
    assert sorted(missing) == ["b", "c"]


def test_specs_for_offers_only_registered_tools() -> None:
    """An unimplemented tool must not be advertised to the model.

    Offering a tool with no handler invites a call that can only come back as
    an error, wasting a round trip.
    """
    contract = _contract(ToolSpec(name="implemented"), ToolSpec(name="declared_only"))
    registry = ToolRegistry(contract=contract)
    registry.register("implemented", _echo)

    assert [s.name for s in registry.specs_for()] == ["implemented"]


def test_register_all_binds_several_tools() -> None:
    registry = ToolRegistry()
    registry.register_all({"one": _echo, "two": _echo})
    assert registry.names() == ["one", "two"]


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


async def test_dispatch_returns_handler_output() -> None:
    contract = _contract(ToolSpec(name="echo"))
    registry = ToolRegistry(contract=contract)
    registry.register("echo", _echo)

    result = await registry.dispatch(_call("echo", value=42))

    assert result.is_error is False
    assert result.content == {"echoed": {"value": 42}}
    assert result.tool_use_id == "call-echo"
    assert result.duration_seconds is not None


async def test_unknown_tool_returns_error_result_and_runs_nothing() -> None:
    """An unregistered name must produce an error result, not an exception.

    The model can correct a bad tool name if it sees the error; a raise would
    abort the whole run instead. Critically, nothing is executed.
    """
    registry = ToolRegistry(contract=_contract(ToolSpec(name="known")))
    registry.register("known", _echo)

    result = await registry.dispatch(_call("nonexistent"))

    assert result.is_error is True
    assert "Unknown tool 'nonexistent'" in result.content
    assert "known" in result.content, "error should list what is available"


async def test_handler_exception_becomes_error_result() -> None:
    """A tool that raises must not propagate into the agent loop."""

    async def boom(payload: dict[str, Any]) -> Any:
        raise RuntimeError("upstream API down")

    registry = ToolRegistry(contract=_contract(ToolSpec(name="flaky", retry_limit=0)))
    registry.register("flaky", boom)

    result = await registry.dispatch(_call("flaky"))

    assert result.is_error is True
    assert "upstream API down" in result.content


async def test_dispatch_enforces_declared_timeout() -> None:
    """A hung tool must not stall the agent indefinitely."""

    async def slow(payload: dict[str, Any]) -> Any:
        await asyncio.sleep(5)
        return "never"

    spec = ToolSpec(name="slow", timeout_seconds=0.05, retry_limit=0)
    registry = ToolRegistry(contract=_contract(spec))
    registry.register("slow", slow)

    result = await registry.dispatch(_call("slow"))

    assert result.is_error is True
    assert "timed out" in result.content


async def test_dispatch_retries_up_to_declared_limit() -> None:
    calls = 0

    async def flaky(payload: dict[str, Any]) -> Any:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise RuntimeError("transient")
        return "recovered"

    spec = ToolSpec(name="flaky", retry_limit=2, timeout_seconds=5.0)
    registry = ToolRegistry(contract=_contract(spec))
    registry.register("flaky", flaky)

    result = await registry.dispatch(_call("flaky"))

    assert result.is_error is False
    assert result.content == "recovered"
    assert calls == 3


async def test_oversized_output_is_truncated() -> None:
    """Tool output bounds context growth and cost when it re-enters the prompt."""

    async def firehose(payload: dict[str, Any]) -> str:
        return "x" * 5_000

    registry = ToolRegistry(contract=_contract(ToolSpec(name="firehose")), max_result_chars=100)
    registry.register("firehose", firehose)

    result = await registry.dispatch(_call("firehose"))

    assert result.truncated is True
    assert len(result.content) < 5_000
    assert "[truncated]" in result.content


async def test_small_structured_output_is_preserved() -> None:
    registry = ToolRegistry(contract=_contract(ToolSpec(name="echo")), max_result_chars=10_000)
    registry.register("echo", _echo)

    result = await registry.dispatch(_call("echo", a=1))

    assert result.truncated is False
    assert isinstance(result.content, dict)


async def test_dispatch_all_preserves_order_and_isolates_failures() -> None:
    async def ok(payload: dict[str, Any]) -> str:
        return "fine"

    async def boom(payload: dict[str, Any]) -> Any:
        raise RuntimeError("nope")

    contract = _contract(ToolSpec(name="ok"), ToolSpec(name="boom", retry_limit=0))
    registry = ToolRegistry(contract=contract)
    registry.register("ok", ok)
    registry.register("boom", boom)

    results = await registry.dispatch_all([_call("ok"), _call("boom"), _call("ok")])

    assert [r.name for r in results] == ["ok", "boom", "ok"]
    assert [r.is_error for r in results] == [False, True, False]


# ---------------------------------------------------------------------------
# Trust-level approval gate (fail-closed)
# ---------------------------------------------------------------------------


async def test_approval_required_without_callback_denies() -> None:
    """Fail closed: approval required but unconfigured must deny, not allow.

    This is the security-critical default. A missing gate that silently permits
    execution is worse than no gate at all, because the contract claims the tool
    is protected.
    """
    ran = False

    async def destructive(payload: dict[str, Any]) -> str:
        nonlocal ran
        ran = True
        return "executed"

    spec = ToolSpec(name="destructive", trust_level=ToolTrustLevel.UNTRUSTED)
    registry = ToolRegistry(
        contract=_contract(spec),
        require_approval_at={ToolTrustLevel.UNTRUSTED},
        # no approval_callback
    )
    registry.register("destructive", destructive)

    result = await registry.dispatch(_call("destructive"))

    assert result.is_error is True
    assert "requires approval" in result.content
    assert ran is False, "tool must not execute when approval is unavailable"


async def test_approval_callback_can_deny() -> None:
    ran = False

    async def destructive(payload: dict[str, Any]) -> str:
        nonlocal ran
        ran = True
        return "executed"

    async def deny(call: ToolCall, spec: ToolSpec) -> bool:
        return False

    spec = ToolSpec(name="destructive", trust_level=ToolTrustLevel.LOW)
    registry = ToolRegistry(
        contract=_contract(spec),
        approval_callback=deny,
        require_approval_at={ToolTrustLevel.LOW},
    )
    registry.register("destructive", destructive)

    result = await registry.dispatch(_call("destructive"))

    assert result.is_error is True
    assert "denied" in result.content
    assert ran is False


async def test_approval_callback_can_allow() -> None:
    seen: list[str] = []

    async def approve(call: ToolCall, spec: ToolSpec) -> bool:
        seen.append(call.name)
        return True

    spec = ToolSpec(name="guarded", trust_level=ToolTrustLevel.LOW)
    registry = ToolRegistry(
        contract=_contract(spec),
        approval_callback=approve,
        require_approval_at={ToolTrustLevel.LOW},
    )
    registry.register("guarded", _echo)

    result = await registry.dispatch(_call("guarded", x=1))

    assert result.is_error is False
    assert seen == ["guarded"]


async def test_approval_callback_exception_denies() -> None:
    """A broken approval gate must not become an open one."""
    ran = False

    async def destructive(payload: dict[str, Any]) -> str:
        nonlocal ran
        ran = True
        return "executed"

    async def broken(call: ToolCall, spec: ToolSpec) -> bool:
        raise RuntimeError("approval service unreachable")

    spec = ToolSpec(name="destructive", trust_level=ToolTrustLevel.UNTRUSTED)
    registry = ToolRegistry(
        contract=_contract(spec),
        approval_callback=broken,
        require_approval_at={ToolTrustLevel.UNTRUSTED},
    )
    registry.register("destructive", destructive)

    result = await registry.dispatch(_call("destructive"))

    assert result.is_error is True
    assert ran is False


async def test_trusted_tools_bypass_the_gate() -> None:
    """Only the configured trust levels require approval."""
    calls: list[str] = []

    async def approve(call: ToolCall, spec: ToolSpec) -> bool:
        calls.append(call.name)
        return True

    spec = ToolSpec(name="safe", trust_level=ToolTrustLevel.AUTHORITATIVE)
    registry = ToolRegistry(
        contract=_contract(spec),
        approval_callback=approve,
        require_approval_at={ToolTrustLevel.UNTRUSTED},
    )
    registry.register("safe", _echo)

    result = await registry.dispatch(_call("safe"))

    assert result.is_error is False
    assert calls == [], "approval should not be consulted for non-gated trust levels"


# ---------------------------------------------------------------------------
# ToolSpec schema resolution
# ---------------------------------------------------------------------------


def test_resolved_schema_prefers_structured_field() -> None:
    schema = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
    spec = ToolSpec(name="search", input_schema=schema)
    assert spec.resolved_schema() == schema


def test_resolved_schema_falls_back_to_schema_ref() -> None:
    """Legacy string schemas still work -- no shipped contract sets input_schema yet."""
    spec = ToolSpec(name="search", schema_ref='{"type":"object","properties":{"q":{"type":"string"}}}')
    resolved = spec.resolved_schema()
    assert resolved["properties"]["q"]["type"] == "string"


def test_resolved_schema_degrades_to_permissive_object() -> None:
    """A tool with no declared parameters must still be callable."""
    assert ToolSpec(name="no_args").resolved_schema() == {"type": "object", "properties": {}}


def test_resolved_schema_survives_unparseable_schema_ref() -> None:
    spec = ToolSpec(name="broken", schema_ref="not json{{")
    assert spec.resolved_schema() == {"type": "object", "properties": {}}


def test_prompt_description_folds_in_contract_guidance() -> None:
    """when_to_use / when_not_to_use should reach the model, not just humans."""
    spec = ToolSpec(
        name="lookup_reputation",
        description="Look up an indicator's reputation.",
        when_to_use=["Always call first"],
        when_not_to_use=["Never skip"],
        response_guidance="Weigh independent sources over any single score.",
    )
    text = spec.prompt_description()

    assert "Look up an indicator's reputation." in text
    assert "Always call first" in text
    assert "Never skip" in text
    assert "Weigh independent sources over any single score." in text


@pytest.mark.parametrize("filename", ["ioc_triage.json"])
def test_shipped_contract_tools_all_resolve_a_schema(filename: str) -> None:
    """Every shipped tool must yield a usable schema, declared or not.

    A tool that leaves both schema fields empty relies on the permissive
    fallback to be callable at all.
    """
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "contracts" / filename
    contract = AgentContract.model_validate(json.loads(path.read_text()))

    for tool in contract.tools:
        schema = tool.resolved_schema()
        assert isinstance(schema, dict)
        assert schema.get("type") == "object", f"{tool.name} resolved to {schema}"


# ---------------------------------------------------------------------------
# Schema strictness lever
# ---------------------------------------------------------------------------


def test_has_declared_schema_distinguishes_real_from_fallback() -> None:
    assert ToolSpec(name="bare").has_declared_schema() is False
    assert ToolSpec(name="empty", input_schema={"type": "object", "properties": {}}).has_declared_schema() is False
    assert (
        ToolSpec(
            name="real", input_schema={"type": "object", "properties": {"q": {"type": "string"}}}
        ).has_declared_schema()
        is True
    )


def test_require_schema_withholds_underspecified_tools() -> None:
    """A deployment can refuse to advertise tools whose arguments are unknown."""
    contract = _contract(
        ToolSpec(name="specified", input_schema={"type": "object", "properties": {"q": {"type": "string"}}}),
        ToolSpec(name="unspecified"),
    )
    strict = ToolRegistry(contract=contract, require_schema=True)
    strict.register_all({"specified": _echo, "unspecified": _echo})

    assert [s.name for s in strict.specs_for()] == ["specified"]
    assert strict.unspecified_tools() == ["unspecified"]


def test_require_schema_defaults_off() -> None:
    """Default must stay permissive -- shipped contracts still have gaps."""
    contract = _contract(ToolSpec(name="unspecified"))
    registry = ToolRegistry(contract=contract)
    registry.register("unspecified", _echo)

    assert [s.name for s in registry.specs_for()] == ["unspecified"]


async def test_withheld_tool_is_still_dispatchable_if_the_model_asks() -> None:
    """require_schema controls advertising, not authorization.

    A withheld tool is one the model was not told about; if it somehow calls it
    anyway the registry still runs it. Gating execution is what trust levels
    and the approval callback are for -- conflating the two would make
    require_schema look like a security control it isn't.
    """
    contract = _contract(ToolSpec(name="unspecified"))
    registry = ToolRegistry(contract=contract, require_schema=True)
    registry.register("unspecified", _echo)

    result = await registry.dispatch(_call("unspecified", x=1))
    assert result.is_error is False


# ---------------------------------------------------------------------------
# Approval runs before the tool's timeout and retry limit
# ---------------------------------------------------------------------------


async def test_slow_approval_does_not_trip_the_tools_timeout() -> None:
    """A human at a prompt must not be cancelled by the tool's timeout.

    Observed live: gating by wrapping the handler put the prompt *inside*
    ``asyncio.wait_for(handler, timeout=60)``, so the operator had the tool's
    timeout to answer -- and the retry then prompted a second time. Approval has
    to be evaluated before execution begins.
    """
    contract = AgentContract(
        identity=Identity(name="t", role="r"),
        problem=ProblemFraming(statement="s"),
        tools=[ToolSpec(name="startScan", timeout_seconds=0.05, retry_limit=1)],
    )

    async def slow_approval(call: ToolCall, spec: ToolSpec) -> bool:
        await asyncio.sleep(0.2)  # four times the tool's timeout
        return True

    registry = ToolRegistry(
        contract=contract,
        approval_callback=slow_approval,
        require_approval_for=["startScan"],
    )
    registry.register("startScan", lambda payload: asyncio.sleep(0, result="scan-1"))

    result = await registry.dispatch(ToolCall(id="1", name="startScan", input={}))

    assert result.is_error is False, f"approval time was charged to the tool timeout: {result.content}"
    assert result.content == "scan-1"


async def test_approval_is_requested_once_despite_retries() -> None:
    """Re-prompting an operator for the same call is not acceptable.

    A retry_limit above zero used to produce a second prompt for one decision.
    """
    contract = AgentContract(
        identity=Identity(name="t", role="r"),
        problem=ProblemFraming(statement="s"),
        tools=[ToolSpec(name="startScan", timeout_seconds=5.0, retry_limit=3)],
    )
    prompts: list[str] = []

    async def counting_approval(call: ToolCall, spec: ToolSpec) -> bool:
        prompts.append(call.id)
        return True

    registry = ToolRegistry(
        contract=contract,
        approval_callback=counting_approval,
        require_approval_for=["startScan"],
    )

    attempts = {"n": 0}

    async def flaky(payload: dict[str, Any]) -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("transient")
        return "scan-1"

    registry.register("startScan", flaky)
    result = await registry.dispatch(ToolCall(id="1", name="startScan", input={}))

    assert result.content == "scan-1", "the retries should still work"
    assert attempts["n"] == 3
    assert prompts == ["1"], f"expected exactly one approval prompt, got {len(prompts)}"


async def test_require_approval_for_gates_by_name_regardless_of_trust() -> None:
    """Name-based gating exists because trust level is about output, not writes.

    ``startScan`` creates a job; a read-only enrichment can carry the same trust
    level, so trust alone cannot decide whether to prompt.
    """
    contract = AgentContract(
        identity=Identity(name="t", role="r"),
        problem=ProblemFraming(statement="s"),
        tools=[ToolSpec(name="startScan", trust_level=ToolTrustLevel.HIGH)],
    )
    asked: list[str] = []

    async def approve(call: ToolCall, spec: ToolSpec) -> bool:
        asked.append(call.name)
        return False

    registry = ToolRegistry(
        contract=contract,
        approval_callback=approve,
        require_approval_at=(),  # trust level alone would not gate this
        require_approval_for=["startScan"],
    )
    registry.register("startScan", lambda payload: asyncio.sleep(0, result="x"))

    result = await registry.dispatch(ToolCall(id="1", name="startScan", input={}))

    assert asked == ["startScan"]
    assert result.is_error is True


async def test_name_gated_tool_without_a_callback_fails_closed() -> None:
    """A gate with nothing to ask must deny, not proceed."""
    contract = AgentContract(
        identity=Identity(name="t", role="r"),
        problem=ProblemFraming(statement="s"),
        tools=[ToolSpec(name="startScan")],
    )
    registry = ToolRegistry(contract=contract, require_approval_for=["startScan"])
    registry.register("startScan", lambda payload: asyncio.sleep(0, result="x"))

    result = await registry.dispatch(ToolCall(id="1", name="startScan", input={}))

    assert result.is_error is True
    assert "no approval callback is configured" in str(result.content)


async def test_ungated_tools_are_unaffected_by_require_approval_for() -> None:
    """Naming one tool must not start gating every tool."""
    contract = AgentContract(
        identity=Identity(name="t", role="r"),
        problem=ProblemFraming(statement="s"),
        tools=[ToolSpec(name="startScan"), ToolSpec(name="getScanResults")],
    )

    async def deny(call: ToolCall, spec: ToolSpec) -> bool:
        return False

    registry = ToolRegistry(contract=contract, approval_callback=deny, require_approval_for=["startScan"])
    registry.register_all(
        {
            "startScan": lambda payload: asyncio.sleep(0, result="started"),
            "getScanResults": lambda payload: asyncio.sleep(0, result="results"),
        }
    )

    assert (await registry.dispatch(ToolCall(id="1", name="getScanResults", input={}))).content == "results"
    assert (await registry.dispatch(ToolCall(id="2", name="startScan", input={}))).is_error is True


# ---------------------------------------------------------------------------
# Fail-closed gating and retry defaults
# ---------------------------------------------------------------------------


async def test_undeclared_tool_is_gated_as_untrusted() -> None:
    """A registered tool with no ToolSpec must not slip past the approval gate."""
    registry = ToolRegistry(contract=_contract(), require_approval_at={ToolTrustLevel.UNTRUSTED})
    registry.register("undeclared", _echo)

    result = await registry.dispatch(_call("undeclared"))

    assert result.is_error
    assert "untrusted" in result.content


async def test_registry_without_a_contract_gates_every_tool() -> None:
    registry = ToolRegistry(require_approval_at={ToolTrustLevel.UNTRUSTED})
    registry.register("anything", _echo)

    result = await registry.dispatch(_call("anything"))

    assert result.is_error


@pytest.mark.parametrize("answer", ["no", "yes", 1, ["x"], None, False])
async def test_only_true_approves(answer: Any) -> None:
    async def callback(call: ToolCall, spec: ToolSpec) -> Any:
        return answer

    contract = _contract(ToolSpec(name="gated", trust_level=ToolTrustLevel.LOW))
    registry = ToolRegistry(contract=contract, approval_callback=callback, require_approval_at={ToolTrustLevel.LOW})
    registry.register("gated", _echo)

    result = await registry.dispatch(_call("gated"))

    assert result.is_error
    assert "denied" in result.content


def test_tools_are_not_retried_by_default() -> None:
    assert ToolSpec(name="t").retry_limit == 0


async def test_timed_out_tool_runs_once_by_default() -> None:
    """A timeout cancels only the caller's side, so a retry would repeat the work."""
    runs = 0

    async def slow_write(payload: dict[str, Any]) -> str:
        nonlocal runs
        runs += 1
        await asyncio.sleep(1)
        return "written"

    registry = ToolRegistry(contract=_contract(ToolSpec(name="write", timeout_seconds=0.01)))
    registry.register("write", slow_write)

    result = await registry.dispatch(_call("write"))

    assert result.is_error
    assert runs == 1


async def test_non_retryable_error_is_not_retried() -> None:
    from charter.errors import NonRetryableToolError

    runs = 0

    async def refuses(payload: dict[str, Any]) -> str:
        nonlocal runs
        runs += 1
        raise NonRetryableToolError("account locked")

    registry = ToolRegistry(contract=_contract(ToolSpec(name="t", retry_limit=3)))
    registry.register("t", refuses)

    result = await registry.dispatch(_call("t"))

    assert result.is_error
    assert "account locked" in result.content
    assert runs == 1


async def test_dispatch_all_applies_the_specs_it_is_given() -> None:
    """The tool loop passes the specs it offered, which carry the trust levels."""
    registry = ToolRegistry(require_approval_at={ToolTrustLevel.UNTRUSTED})
    registry.register("lookup", _echo)
    trusted = ToolSpec(name="lookup", trust_level=ToolTrustLevel.HIGH)

    [result] = await registry.dispatch_all([_call("lookup")], specs={"lookup": trusted})

    assert not result.is_error


# ---------------------------------------------------------------------------
# A declared retry_limit covers timeouts as well as errors
# ---------------------------------------------------------------------------


async def test_a_timed_out_tool_is_retried_up_to_its_retry_limit() -> None:
    spec = ToolSpec(name="slow_then_fast", timeout_seconds=0.05, retry_limit=1)
    registry = ToolRegistry(contract=_contract(spec))
    calls = 0

    async def handler(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(1)
        return {"attempt": calls}

    registry.register("slow_then_fast", handler)
    result = await registry.dispatch(_call("slow_then_fast"))

    assert calls == 2
    assert result.is_error is False
    assert result.content == {"attempt": 2}


async def test_a_tool_that_times_out_on_every_attempt_reports_the_timeout() -> None:
    spec = ToolSpec(name="always_slow", timeout_seconds=0.02, retry_limit=1)
    registry = ToolRegistry(contract=_contract(spec))
    calls = 0

    async def handler(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(1)
        return {}

    registry.register("always_slow", handler)
    result = await registry.dispatch(_call("always_slow"))

    assert calls == 2
    assert result.is_error is True
    assert "timed out" in str(result.content)
