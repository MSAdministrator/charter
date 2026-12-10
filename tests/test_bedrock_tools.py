"""
Tests for ``BedrockLLM``'s Converse tool-use translation.

Every wire-format detail asserted here was verified against the botocore service
model for ``bedrock-runtime`` and confirmed with live ``converse`` calls.  These
tests exist to pin that format: a mock cannot tell you what AWS accepts, but it
can tell you when a refactor stops producing the shape AWS was observed to
accept.  The live counterpart is ``test_bedrock_live.py``.

No network, no credentials -- the boto3 client is a ``MagicMock`` throughout.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from charter.contracts import ToolSpec
from charter.llm.bedrock import BedrockLLM
from charter.llm.provider import STOP_REASON_TOOL_USE
from charter.tools import ToolResult


def _llm() -> BedrockLLM:
    """A BedrockLLM with no client -- callers patch ``_client``."""
    llm = BedrockLLM()
    llm.model_id = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    llm.max_tokens = 4096
    llm.temperature = 0.0
    return llm


def _tool_use_response(
    *,
    tool_use_id: str = "tooluse_abc123",
    name: str = "get_weather",
    tool_input: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A real ``converse`` tool-use response, transcribed from a live call."""
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": tool_use_id,
                            "name": name,
                            "input": tool_input if tool_input is not None else {"city": "Seattle"},
                            "type": "tool_use",
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 583, "outputTokens": 54, "totalTokens": 637},
    }


async def _invoke(llm: BedrockLLM, client: MagicMock, **kwargs: Any) -> Any:
    with patch.object(type(llm), "_client", new_callable=lambda: property(lambda self: client)):
        return await llm.invoke_with_tools("system", "user", **kwargs)


# ---------------------------------------------------------------------------
# Request translation: ToolSpec -> toolConfig
# ---------------------------------------------------------------------------


def test_tool_config_nests_schema_under_input_schema_json() -> None:
    """The JSON Schema sits at ``inputSchema.json``, not ``inputSchema``.

    This extra level is the single easiest thing to get wrong, and getting it
    wrong is a ValidationException rather than a silent degradation.
    """
    spec = ToolSpec(
        name="get_weather",
        description="Get weather.",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
    )

    config = BedrockLLM._tool_config([spec])

    assert list(config) == ["tools"]
    tool_spec = config["tools"][0]["toolSpec"]
    assert tool_spec["name"] == "get_weather"
    assert tool_spec["inputSchema"] == {"json": {"type": "object", "properties": {"city": {"type": "string"}}}}


def test_tool_config_sends_contract_guidance_as_description() -> None:
    """when-to-use guidance reaches the model, not just the bare description.

    A contract carries this guidance precisely so the model sees it; sending
    only ``description`` would silently drop it at the boundary.
    """
    spec = ToolSpec(
        name="validateRule",
        description="Validate rule syntax.",
        when_to_use=["After drafting a rule"],
        when_not_to_use=["To check effectiveness"],
    )

    description = BedrockLLM._tool_config([spec])["tools"][0]["toolSpec"]["description"]

    assert "Validate rule syntax." in description
    assert "After drafting a rule" in description
    assert "To check effectiveness" in description


async def test_no_tool_config_sent_when_no_tools_offered() -> None:
    """An empty tool list must omit ``toolConfig`` entirely.

    Bedrock rejects ``toolConfig`` with an empty ``tools`` list, so this is the
    difference between a working text turn and a failed request.
    """
    llm, client = _llm(), MagicMock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2},
    }

    await _invoke(llm, client, tools=[])

    assert "toolConfig" not in client.converse.call_args.kwargs


# ---------------------------------------------------------------------------
# Response parsing: toolUse -> LLMResponse.tool_calls
# ---------------------------------------------------------------------------


async def test_tool_use_block_parses_into_tool_calls() -> None:
    """``toolUse`` becomes a ToolCall, with ``input`` already a dict.

    Converse hands back parsed input; re-parsing it as JSON would raise.
    """
    llm, client = _llm(), MagicMock()
    client.converse.return_value = _tool_use_response()

    resp = await _invoke(llm, client, tools=[])

    assert len(resp.tool_calls) == 1
    call = resp.tool_calls[0]
    assert call.id == "tooluse_abc123"
    assert call.name == "get_weather"
    assert call.input == {"city": "Seattle"}


async def test_tool_use_stop_reason_signals_wants_tools() -> None:
    """Bedrock's ``stopReason`` is already the framework's sentinel value."""
    llm, client = _llm(), MagicMock()
    client.converse.return_value = _tool_use_response()

    resp = await _invoke(llm, client, tools=[])

    assert resp.stop_reason == STOP_REASON_TOOL_USE
    assert resp.wants_tools is True


async def test_text_and_tool_use_blocks_both_survive() -> None:
    """A turn may narrate and call a tool; neither part may be dropped."""
    llm, client = _llm(), MagicMock()
    raw = _tool_use_response()
    raw["output"]["message"]["content"].insert(0, {"text": "Let me check."})
    client.converse.return_value = raw

    resp = await _invoke(llm, client, tools=[])

    assert resp.text == "Let me check."
    assert len(resp.tool_calls) == 1


async def test_cache_tokens_are_billed_not_ignored() -> None:
    """Cache reads/writes are excluded from ``inputTokens`` and must be added.

    Ignoring them makes a cache-enabled run look cheaper than it was, which
    matters because ``max_cost`` is enforced against these numbers.
    """
    llm, client = _llm(), MagicMock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 100,
            "outputTokens": 10,
            "cacheReadInputTokens": 400,
            "cacheWriteInputTokens": 500,
        },
    }

    resp = await _invoke(llm, client, tools=[])

    assert resp.tokens_in == 1000, "cache read/write tokens should be counted as input"
    assert resp.cost > 0


# ---------------------------------------------------------------------------
# build_history: the verbatim-echo requirement
# ---------------------------------------------------------------------------


async def test_build_history_echoes_assistant_turn_verbatim() -> None:
    """The assistant message goes back byte-identical.

    Bedrock matches ``toolResult`` blocks against the previous turn's
    ``toolUse`` blocks; a reconstructed message fails with "The number of
    toolResult blocks ... exceeds the number of toolUse blocks of previous
    turn."  Verified live.
    """
    llm, client = _llm(), MagicMock()
    raw = _tool_use_response()
    client.converse.return_value = raw
    resp = await _invoke(llm, client, tools=[])

    history = llm.build_history(
        [],
        resp,
        [ToolResult(tool_use_id="tooluse_abc123", name="get_weather", content="52F")],
    )

    assistant_turns = [t for t in history if t.get("role") == "assistant"]
    assert len(assistant_turns) == 1
    assert assistant_turns[0] is raw["output"]["message"], "must be the original object, unmodified"


async def test_build_history_preserves_original_user_turn_on_first_trip() -> None:
    """The first exchange must not lose the user turn.

    ``run_tool_loop`` passes ``history=[]`` initially, so a provider that only
    extends ``history`` would emit a ``messages`` list opening on an assistant
    turn -- which Bedrock rejects.
    """
    llm, client = _llm(), MagicMock()
    client.converse.return_value = _tool_use_response()
    resp = await _invoke(llm, client, tools=[])

    history = llm.build_history([], resp, [ToolResult(tool_use_id="tooluse_abc123", name="get_weather", content="52F")])

    assert history[0]["role"] == "user"
    assert history[0]["content"] == [{"text": "user"}]
    assert [t["role"] for t in history] == ["user", "assistant", "user"]


async def test_build_history_emits_tool_result_blocks() -> None:
    """Results come back as ``toolResult`` with content as a *list* of blocks."""
    llm, client = _llm(), MagicMock()
    client.converse.return_value = _tool_use_response()
    resp = await _invoke(llm, client, tools=[])

    history = llm.build_history([], resp, [ToolResult(tool_use_id="tooluse_abc123", name="get_weather", content="52F")])

    block = history[-1]["content"][0]["toolResult"]
    assert block["toolUseId"] == "tooluse_abc123"
    assert block["content"] == [{"text": "52F"}], "content must be a list of blocks"
    assert block["status"] == "success"


async def test_build_history_marks_failed_tools_with_error_status() -> None:
    """A failed tool sets ``status="error"`` so the model can react.

    The enum is exactly {"success", "error"}; losing the distinction would hide
    tool failure from the model, which is the one actor able to correct it.
    """
    llm, client = _llm(), MagicMock()
    client.converse.return_value = _tool_use_response()
    resp = await _invoke(llm, client, tools=[])

    history = llm.build_history(
        [],
        resp,
        [ToolResult(tool_use_id="tooluse_abc123", name="get_weather", content="boom", is_error=True)],
    )

    assert history[-1]["content"][0]["toolResult"]["status"] == "error"


async def test_history_is_sent_verbatim_as_messages() -> None:
    """A follow-up call sends the accumulated history, not a fresh user turn."""
    llm, client = _llm(), MagicMock()
    client.converse.return_value = _tool_use_response()
    prior = [
        {"role": "user", "content": [{"text": "original"}]},
        {"role": "assistant", "content": [{"text": "thinking"}]},
    ]

    await _invoke(llm, client, tools=[], history=prior)

    assert client.converse.call_args.kwargs["messages"] == prior


async def test_multiple_tool_calls_in_one_turn_all_parse() -> None:
    """Parallel tool calls in a single turn must all survive.

    ``dispatch_all`` runs them concurrently, so dropping one would strand a
    ``toolUse`` with no matching result and fail the next request.
    """
    llm, client = _llm(), MagicMock()
    raw = _tool_use_response()
    raw["output"]["message"]["content"].append(
        {"toolUse": {"toolUseId": "tooluse_def456", "name": "get_time", "input": {}, "type": "tool_use"}}
    )
    client.converse.return_value = raw

    resp = await _invoke(llm, client, tools=[])

    assert [c.id for c in resp.tool_calls] == ["tooluse_abc123", "tooluse_def456"]
    assert resp.tool_calls[1].input == {}, "an argument-less call yields an empty dict, not None"


async def test_bedrock_satisfies_tool_llm_provider_protocol() -> None:
    """BedrockLLM is usable wherever the framework wants a tool provider."""
    from charter.llm.provider import ToolLLMProvider

    assert isinstance(_llm(), ToolLLMProvider)


@pytest.mark.parametrize("stop_reason", ["malformed_tool_use", "model_context_window_exceeded"])
async def test_tool_failure_stop_reasons_do_not_claim_tools(stop_reason: str) -> None:
    """Converse failure modes must not be mistaken for a tool request.

    Both are real ``stopReason`` values. Treating either as ``tool_use`` would
    send the loop hunting for tool calls that aren't there.
    """
    llm, client = _llm(), MagicMock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": ""}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 5, "outputTokens": 0},
    }

    resp = await _invoke(llm, client, tools=[])

    assert resp.wants_tools is False
