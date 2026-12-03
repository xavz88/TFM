"""Validated LangChain tools used by the LangGraph agent."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

# Marks argument fields that the graph fills itself; they are hidden from the model.
INTERNAL_ARGUMENT = "x-internal"
# A guest message rarely carries more than a few requests; the checklist is bounded so it
# cannot consume the output budget.
MAX_CHECKLIST_REQUESTS = 5
# Requests in the turn's plan (split node, FR-03).
MAX_PLAN_REQUESTS = 6
_DROPPED_SCHEMA_KEYS = {"title", "default", INTERNAL_ARGUMENT}


class ToolExecutionError(RuntimeError):
    """Expected tool failure safe to return to the agent as an observation."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    function: Callable[..., Any]

    def as_langchain_tool(self) -> StructuredTool:
        return StructuredTool.from_function(
            func=self.function,
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
        )


class EmptyArgs(BaseModel):
    query: str


def _clean_schema(node: Any) -> Any:
    if isinstance(node, dict):
        return {
            key: _clean_schema(value)
            for key, value in node.items()
            if key not in _DROPPED_SCHEMA_KEYS
        }
    if isinstance(node, list):
        return [_clean_schema(value) for value in node]
    return node


def tool_arguments_schema(tool: StructuredTool) -> dict[str, Any]:
    """Return the JSON schema of the arguments the model may set for a tool."""
    schema = tool.args_schema
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        raw: dict[str, Any] = schema.model_json_schema()
    elif isinstance(schema, dict):
        raw = dict(schema)
    else:
        raw = {"type": "object", "properties": {}}
    properties = raw.get("properties", {})
    visible = {
        name: _clean_schema(value)
        for name, value in properties.items()
        if not (isinstance(value, dict) and value.get(INTERNAL_ARGUMENT))
    }
    result: dict[str, Any] = {
        "type": "object",
        "properties": visible,
        "additionalProperties": False,
    }
    required = [name for name in raw.get("required", []) if name in visible]
    if required:
        result["required"] = required
    return result


def decision_schema(
    tools: Mapping[str, StructuredTool],
    *,
    allow_final: bool = True,
    final_reasoning: bool = False,
    request_types: list[str] | None = None,
) -> dict[str, Any]:
    """JSON schema constraining one agent step to a tool call or a final answer.

    Each available tool is one alternative whose ``tool`` is the tool name and whose
    ``arguments`` follow that tool's argument schema, so a tool decision always carries
    a valid tool name and well-formed arguments. With ``allow_final=False`` the step must
    be a tool call. With ``final_reasoning=True`` a final answer must first carry an
    internal ``reasoning`` string (never shown to the guest), so the guest-facing
    ``final`` text stays free of the model's interpretation steps. With ``request_types``
    a final answer must first list every request in the guest's message with its type (one
    of ``request_types``), so the graph can check that the tool each type needs really ran
    before the answer is accepted.
    """
    alternatives: list[dict[str, Any]] = [
        {
            "type": "object",
            "properties": {
                "tool": {"const": name},
                "arguments": tool_arguments_schema(tool),
            },
            "required": ["tool", "arguments"],
            "additionalProperties": False,
        }
        for name, tool in tools.items()
    ]
    if not allow_final:
        return {"anyOf": alternatives}
    final_properties: dict[str, Any] = {}
    if request_types:
        final_properties["requests"] = {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_CHECKLIST_REQUESTS,
            "items": {
                "type": "object",
                "properties": {
                    "request": {"type": "string", "minLength": 1},
                    "type": {"enum": list(request_types)},
                },
                "required": ["request", "type"],
                "additionalProperties": False,
            },
        }
    if final_reasoning:
        # No maxLength: llama.cpp expands string length bounds into deeply nested grammar
        # rules that crashed its sampler; LLM_MAX_TOKENS bounds the output instead.
        final_properties["reasoning"] = {"type": "string", "minLength": 1}
    final_properties["final"] = {"type": "string", "minLength": 1}
    alternatives.append(
        {
            "type": "object",
            "properties": final_properties,
            "required": list(final_properties),
            "additionalProperties": False,
        }
    )
    return {"anyOf": alternatives}


def plan_schema(request_types: list[str]) -> dict[str, Any]:
    """JSON schema of the split step: the message's requests, each with one known type."""
    return {
        "type": "object",
        "properties": {
            "requests": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_PLAN_REQUESTS,
                "items": {
                    "type": "object",
                    "properties": {
                        "request": {"type": "string", "minLength": 1},
                        "type": {"enum": list(request_types)},
                    },
                    "required": ["request", "type"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["requests"],
        "additionalProperties": False,
    }


def describe_tools(tools: Mapping[str, StructuredTool]) -> str:
    descriptions = []
    for name, tool in tools.items():
        descriptions.append(
            f"- {name}: {tool.description}; arguments schema: "
            f"{tool_arguments_schema(tool)['properties']}"
        )
    return "\n".join(descriptions)
