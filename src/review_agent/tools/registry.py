"""Tool schemas and validated dispatch, independent of any LLM SDK."""

import asyncio
import inspect
import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

CORE_TOOL_NAMES = frozenset(
    {
        "file_read",
        "code_search",
        "file_find",
        "file_read_diff",
        "submit_comment",
        "task_done",
    }
)


def bounded_text(text: str, limit: int = 64 * 1024) -> str:
    """Bound UTF-8 bytes without returning an incomplete multibyte character."""
    data = text.encode("utf-8", errors="replace")
    if len(data) <= limit:
        return text
    marker = "\n[truncated]"
    return data[: limit - len(marker)].decode("utf-8", errors="ignore") + marker


@dataclass(frozen=True)
class _Tool:
    parameters: type[BaseModel]
    handler: Callable[..., Any]
    schema: dict[str, Any]


class ToolRegistry:
    """Preserve core names, validate inputs, and run synchronous tools off-loop."""

    def __init__(self) -> None:
        self._tools: dict[str, _Tool] = {}

    @staticmethod
    def is_reserved(name: str) -> bool:
        return name in CORE_TOOL_NAMES

    def register(
        self,
        name: str,
        description: str,
        parameters: type[BaseModel],
        handler: Callable[..., Any],
        *,
        builtin: bool = False,
    ) -> None:
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]{0,63}", name) is None:
            raise ValueError("invalid tool name")
        if name in self._tools or (self.is_reserved(name) and not builtin):
            raise ValueError(f"tool name is reserved or already registered: {name}")
        if builtin and not self.is_reserved(name):
            raise ValueError("unknown core tool name")
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters.model_json_schema(),
            },
        }
        self._tools[name] = _Tool(parameters, handler, schema)

    def schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        selected = names if names is not None else list(self._tools)
        return [deepcopy(self._tools[name].schema) for name in selected]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            tool = self._tools[name]
            params = tool.parameters.model_validate(arguments)
            if inspect.iscoroutinefunction(tool.handler):
                result = await tool.handler(params)
            else:
                result = await asyncio.to_thread(tool.handler, params)
                if inspect.isawaitable(result):
                    result = await result
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 -- tool failures must become text for the agent loop.
            text = json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
        return bounded_text(text)
