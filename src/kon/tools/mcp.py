"""The ``mcp_<server>_<tool>`` tools — direct (elective) MCP exposure.

Each MCP tool a server advertises becomes one kon tool with a params model
generated from the server's ``inputSchema``. These are the context-expensive
path (every schema lands in the system prompt) and exist because user and
agent freedom beats ideology: if you want the model to *see* the tools,
elect them in ``[tools].extra``; if you want the schemas kept out of the
window, put the server in a ``[mcp_pools.<pool>]`` and use ``codemode``
instead. Same servers, two cost models — the operator chooses.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic import BaseModel, Field, create_model

from ..core.types import ToolResult
from ..mcp import MCPToolInfo, get_mcp_manager, sanitized_tool_name
from .base import BaseTool

# JSON-Schema type → python type for the generated params model.
_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def params_model_from_schema(server: str, tool: str, schema: dict[str, Any]) -> type[BaseModel]:
    """Build a pydantic model from an MCP ``inputSchema`` (best-effort).

    The generated model is what ``model_json_schema()`` sends to the LLM
    provider, so descriptions and ``enum``s survive the trip. Unmappable
    shapes degrade to a passthrough ``arguments: dict`` field — the call
    still works, the model just sees less structure.
    """
    fields: dict[str, tuple[Any, Any]] = {}
    properties = schema.get("properties") if isinstance(schema, dict) else None
    required = set(schema.get("required", []) or []) if isinstance(schema, dict) else set()
    if isinstance(properties, dict) and properties:
        for name, prop in properties.items():
            if not isinstance(prop, dict):
                continue
            py_type: Any = _TYPE_MAP.get(str(prop.get("type", "")), Any)
            if prop.get("enum"):
                py_type = Any  # enums of unknown element types: validate loosely
            field_kwargs: dict[str, Any] = {}
            if prop.get("description"):
                field_kwargs["description"] = str(prop["description"])
            if name in required:
                fields[name] = (py_type, Field(**field_kwargs))
            else:
                fields[name] = (py_type | None, Field(default=None, **field_kwargs))
    if not fields:
        # No usable properties: accept anything, validate nothing.
        return create_model(
            _model_name(server, tool), arguments=(dict, Field(default_factory=dict))
        )
    # Dynamic kwargs are the whole point; the pydantic stubs can't express them.
    return create_model(_model_name(server, tool), **fields)  # type: ignore[call-overload,arg-type]


def _keep(part: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in part)


def _model_name(server: str, tool: str) -> str:
    return f"MCP_{_keep(server)}_{_keep(tool)}_Params"


class MCPTool(BaseTool):
    """One MCP tool exposed as a kon tool."""

    def __init__(self, *, server: str, info: MCPToolInfo) -> None:
        self.server = server
        self.info = info
        self.name = sanitized_tool_name(server, info.name)
        self.params = params_model_from_schema(server, info.name, info.input_schema)
        self.description = (
            f"[mcp:{server}] {info.description}".strip() or f"MCP tool {server}.{info.name}"
        )
        self.mutating = True  # unknown semantics: gate behind approvals
        self.tool_icon = "⇄"

    def format_call(self, params: BaseModel) -> str:
        data = params.model_dump(exclude_none=True, exclude_defaults=True)
        return f"{self.info.name} {json.dumps(data, ensure_ascii=False)}"

    async def execute(
        self, params: BaseModel, cancel_event: asyncio.Event | None = None
    ) -> ToolResult:
        arguments = params.model_dump(exclude_none=True)
        manager = get_mcp_manager()
        try:
            text = await manager.call(self.server, self.info.name, arguments)
        except Exception as e:
            return ToolResult(
                success=False,
                result=f"MCP {self.server}.{self.info.name} failed: {e}",
                ui_summary=str(e)[:120],
            )
        return ToolResult(
            success=True, result=text, ui_summary=f"mcp:{self.server}.{self.info.name}"
        )
