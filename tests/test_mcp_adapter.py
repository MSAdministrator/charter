"""Tests for charter.providers.mcp_adapter -- MCP tool bridging."""

from __future__ import annotations

import json

from charter.contracts import ToolSpec
from charter.providers.mcp_adapter import MCPToolAdapter
from charter.types import ToolTrustLevel


def _sample_mcp_descriptor() -> dict:
    return {
        "name": "search_logs",
        "description": "Search security logs by query",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "default": 100},
            },
            "required": ["query"],
        },
        "annotations": {
            "title": "Use for log analysis tasks",
        },
    }


class TestFromMCP:
    def test_basic_conversion(self):
        spec = MCPToolAdapter.from_mcp(_sample_mcp_descriptor())
        assert spec.name == "search_logs"
        assert spec.description == "Search security logs by query"
        # A server's own description of itself earns low trust and no retries
        # until a contract says otherwise.
        assert spec.trust_level == ToolTrustLevel.LOW
        assert spec.retry_limit == 0

    def test_non_dict_annotations_are_ignored(self):
        descriptor = {**_sample_mcp_descriptor(), "annotations": "not a dict"}
        spec = MCPToolAdapter.from_mcp(descriptor)
        assert spec.when_to_use == []

    def test_a_nameless_descriptor_is_rejected(self):
        import pytest

        for descriptor in ({"description": "anonymous"}, {"name": ""}, {"name": 7}):
            with pytest.raises(ValueError, match="no name"):
                MCPToolAdapter.from_mcp(descriptor)

    def test_a_non_string_description_becomes_empty(self):
        spec = MCPToolAdapter.from_mcp({"name": "odd", "description": ["not", "text"]})
        assert spec.description == ""

    def test_schema_ref_is_the_compact_json_of_the_input_schema(self):
        spec = MCPToolAdapter.from_mcp({"name": "t", "inputSchema": {"type": "object", "properties": {}}})
        assert spec.schema_ref == '{"type":"object","properties":{}}'
        assert spec.input_schema == {"type": "object", "properties": {}}

    def test_a_non_dict_input_schema_is_ignored(self):
        spec = MCPToolAdapter.from_mcp({"name": "t", "inputSchema": "nope"})
        assert spec.input_schema is None
        assert spec.schema_ref == ""

    def test_preserves_schema(self):
        spec = MCPToolAdapter.from_mcp(_sample_mcp_descriptor())
        schema = json.loads(spec.schema_ref)
        assert schema["type"] == "object"
        assert "query" in schema["properties"]

    def test_custom_trust_level(self):
        spec = MCPToolAdapter.from_mcp(_sample_mcp_descriptor(), trust_level=ToolTrustLevel.HIGH)
        assert spec.trust_level == ToolTrustLevel.HIGH

    def test_annotations_to_when_to_use(self):
        spec = MCPToolAdapter.from_mcp(_sample_mcp_descriptor())
        assert "Use for log analysis tasks" in spec.when_to_use

    def test_minimal_descriptor(self):
        spec = MCPToolAdapter.from_mcp({"name": "minimal"})
        assert spec.name == "minimal"
        assert spec.description == ""
        assert spec.schema_ref == ""


class TestToMCP:
    def test_basic_conversion(self):
        spec = ToolSpec(
            name="analyze_email",
            description="Analyze email headers",
            trust_level=ToolTrustLevel.HIGH,
        )
        desc = MCPToolAdapter.to_mcp(spec)
        assert desc["name"] == "analyze_email"
        assert desc["description"] == "Analyze email headers"
        assert "inputSchema" in desc

    def test_schema_ref_preserved(self):
        schema = {"type": "object", "properties": {"email_id": {"type": "string"}}}
        spec = ToolSpec(name="test", schema_ref=json.dumps(schema))
        desc = MCPToolAdapter.to_mcp(spec)
        assert desc["inputSchema"] == schema

    def test_authoritative_readonly_hint(self):
        spec = ToolSpec(name="test", trust_level=ToolTrustLevel.AUTHORITATIVE)
        desc = MCPToolAdapter.to_mcp(spec)
        assert desc["annotations"]["readOnlyHint"] is True

    def test_non_authoritative_readonly_hint(self):
        spec = ToolSpec(name="test", trust_level=ToolTrustLevel.MODERATE)
        desc = MCPToolAdapter.to_mcp(spec)
        assert desc["annotations"]["readOnlyHint"] is False


class TestRoundTrip:
    def test_roundtrip_preserves_core_fields(self):
        original = _sample_mcp_descriptor()
        spec = MCPToolAdapter.from_mcp(original)
        back = MCPToolAdapter.to_mcp(spec)

        assert back["name"] == original["name"]
        assert back["description"] == original["description"]
        assert back["inputSchema"] == original["inputSchema"]

    def test_batch_conversion(self):
        descriptors = [
            {"name": "tool_a", "description": "A"},
            {"name": "tool_b", "description": "B"},
        ]
        specs = MCPToolAdapter.from_mcp_list(descriptors)
        assert len(specs) == 2
        assert specs[0].name == "tool_a"

        back = MCPToolAdapter.to_mcp_list(specs)
        assert len(back) == 2
        assert back[1]["name"] == "tool_b"


def test_from_mcp_honours_custom_timeout_and_retry_limit():
    spec = MCPToolAdapter.from_mcp(_sample_mcp_descriptor(), timeout_seconds=5.0, retry_limit=2)
    assert spec.timeout_seconds == 5.0
    assert spec.retry_limit == 2
