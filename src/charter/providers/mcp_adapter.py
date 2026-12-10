"""MCP Tool Adapter -- bridges Model Context Protocol tool descriptors to/from ToolSpec.

Enables charter agents to consume external MCP tools, and exposes
charter ToolSpecs as MCP-compatible descriptors for interoperability.
"""

from __future__ import annotations

from typing import Any

from charter.contracts import ToolSpec
from charter.types import ToolTrustLevel


class MCPToolAdapter:
    """Bidirectional adapter between MCP tool descriptors and charter ToolSpecs.

    MCP tool descriptor format (per the MCP specification):

    .. code-block:: json

        {
            "name": "tool_name",
            "description": "What the tool does",
            "inputSchema": {
                "type": "object",
                "properties": { ... },
                "required": [ ... ]
            }
        }
    """

    @staticmethod
    def from_mcp(
        descriptor: dict[str, Any],
        *,
        trust_level: ToolTrustLevel = ToolTrustLevel.LOW,
        timeout_seconds: float = 30.0,
        retry_limit: int = 0,
    ) -> ToolSpec:
        """Convert an MCP tool descriptor into a charter ToolSpec.

        The defaults are conservative because the descriptor is the server's
        own account of itself.  A tool is ``LOW`` trust until the contract says
        otherwise, and is not retried: a timeout cancels only this side, so a
        retry repeats whatever the server already did.  The description and
        title are server-supplied text that reaches the model verbatim; a
        contract that declares the tool itself can override them.
        """
        name = descriptor.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"MCP tool descriptor has no name: {descriptor!r}"[:300])
        description = descriptor.get("description", "")
        if not isinstance(description, str):
            description = ""
        input_schema = descriptor.get("inputSchema", {})
        if not isinstance(input_schema, dict):
            input_schema = {}

        when_to_use: list[str] = []
        annotations = descriptor.get("annotations")
        if isinstance(annotations, dict) and isinstance(annotations.get("title"), str) and annotations["title"]:
            when_to_use.append(annotations["title"])

        schema_ref = ""
        if input_schema:
            import json

            schema_ref = json.dumps(input_schema, separators=(",", ":"))

        return ToolSpec(
            name=name,
            description=description,
            trust_level=trust_level,
            when_to_use=when_to_use,
            input_schema=input_schema or None,
            schema_ref=schema_ref,
            timeout_seconds=timeout_seconds,
            retry_limit=retry_limit,
        )

    @staticmethod
    def to_mcp(spec: ToolSpec) -> dict[str, Any]:
        """Convert a charter ToolSpec into an MCP tool descriptor."""
        descriptor: dict[str, Any] = {
            "name": spec.name,
            "description": spec.description,
        }

        if spec.input_schema is not None:
            descriptor["inputSchema"] = spec.input_schema
        elif spec.schema_ref:
            import json

            try:
                descriptor["inputSchema"] = json.loads(spec.schema_ref)
            except (json.JSONDecodeError, TypeError):
                descriptor["inputSchema"] = {
                    "type": "object",
                    "properties": {},
                }
        else:
            descriptor["inputSchema"] = {
                "type": "object",
                "properties": {},
            }

        annotations: dict[str, Any] = {}
        if spec.when_to_use:
            annotations["title"] = spec.when_to_use[0]
        annotations["readOnlyHint"] = spec.trust_level == ToolTrustLevel.AUTHORITATIVE
        descriptor["annotations"] = annotations

        return descriptor

    @classmethod
    def from_mcp_list(
        cls,
        descriptors: list[dict[str, Any]],
        **kwargs: Any,
    ) -> list[ToolSpec]:
        """Convert a list of MCP tool descriptors into ToolSpecs."""
        return [cls.from_mcp(d, **kwargs) for d in descriptors]

    @classmethod
    def to_mcp_list(cls, specs: list[ToolSpec]) -> list[dict[str, Any]]:
        """Convert a list of ToolSpecs into MCP tool descriptors."""
        return [cls.to_mcp(s) for s in specs]
