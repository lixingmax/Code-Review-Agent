"""Allowlisted MCP tools with scoped connections and bounded calls."""

import asyncio
import json
import logging
from contextlib import AsyncExitStack
from datetime import timedelta
from typing import Any, ClassVar, Self

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from pydantic import RootModel

from review_agent.config import MCPServerConfig
from review_agent.tools.registry import ToolRegistry, bounded_text

logger = logging.getLogger(__name__)


class MCPToolManager:
    """Connect trusted, user-configured servers; never launch commands from a PR."""

    def __init__(self, configs: dict[str, MCPServerConfig]) -> None:
        self.configs = configs
        self._stack = AsyncExitStack()
        self._tools: dict[str, tuple[ClientSession, Any, float]] = {}

    async def __aenter__(self) -> Self:
        try:
            for name, config in self.configs.items():
                # Empty allowlists deliberately expose nothing and start no process.
                if not config.allowed_tools:
                    continue
                if config.transport == "stdio":
                    streams = await self._stack.enter_async_context(stdio_client(
                        StdioServerParameters(
                            command=config.command or "", args=config.args,
                            env={key: value.get_secret_value() for key, value in config.env.items()},
                            encoding="utf-8", encoding_error_handler="replace",
                        )
                    ))
                else:
                    streams = await self._stack.enter_async_context(
                        streamablehttp_client(str(config.url))
                    )
                session = await self._stack.enter_async_context(ClientSession(
                    streams[0], streams[1],
                    read_timeout_seconds=timedelta(seconds=config.timeout_seconds),
                ))
                await session.initialize()
                cursor = None
                while True:
                    page = await session.list_tools(cursor=cursor)
                    for tool in page.tools:
                        if tool.name not in config.allowed_tools:
                            continue
                        if ToolRegistry.is_reserved(tool.name) or tool.name in self._tools:
                            raise ValueError(f"MCP tool name is reserved or duplicated: {tool.name}")
                        self._tools[tool.name] = (session, tool, config.timeout_seconds)
                    cursor = page.nextCursor
                    if not cursor:
                        break
                logger.info("Connected MCP server %s", name)
        except BaseException:
            await self._stack.aclose()
            self._tools.clear()
            raise
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        try:
            await self._stack.aclose()
        finally:
            self._tools.clear()

    def register_tools(self, registry: ToolRegistry) -> None:
        """Preserve the server's JSON Schema without weakening core validation."""
        for name, (_, tool, _) in self._tools.items():
            schema = tool.inputSchema

            class Parameters(RootModel[dict[str, Any]]):
                external_schema: ClassVar[dict[str, Any]]

                @classmethod
                def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:
                    return cls.external_schema

            Parameters.external_schema = schema

            async def invoke(params: Parameters, tool_name: str = name) -> str:
                return await self.call_tool(tool_name, params.root)

            registry.register(name, tool.description or name, Parameters, invoke)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Turn timeout, remote errors and non-text content into bounded tool text."""
        if name not in self._tools:
            return json.dumps({"error": "MCP tool is not available"})
        session, _, timeout = self._tools[name]
        try:
            async with asyncio.timeout(timeout):
                result = await session.call_tool(name, arguments)
            if result.isError:
                return json.dumps({"error": "MCP server reported a tool failure"})
            texts = [item.text for item in result.content if item.type == "text"]
            return bounded_text("\n".join(texts) or json.dumps(result.structuredContent or {}))
        except Exception as exc:  # noqa: BLE001 -- external failures are data, not loop crashes.
            return json.dumps({"error": f"MCP tool failed: {type(exc).__name__}"})
