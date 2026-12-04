"""Offline MCP contract, lifecycle, pipeline and real stdio discovery tests."""

import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from typer.testing import CliRunner

from review_agent import cli, pipeline
from review_agent.config import MCPServerConfig, Settings
from review_agent.mcp import client as client_module
from review_agent.mcp import server
from review_agent.mcp.client import MCPToolManager
from review_agent.models import FileDiff, ReviewReport, RunStats
from review_agent.tools.registry import ToolRegistry


def tool(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name, description="Read requirement context",
        inputSchema={"type": "object", "properties": {"query": {"type": "string"}}},
    )


@pytest.fixture
def fake_mcp(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(closed=[], sessions=[], connections=[])

    @asynccontextmanager
    async def transport(*args: Any, **kwargs: Any):
        state.connections.append((args, kwargs))
        try:
            yield ("read", "write", None)
        finally:
            state.closed.append("transport")

    class Session:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            state.sessions.append(self)
            self.initialize = AsyncMock()
            self.list_tools = AsyncMock(return_value=SimpleNamespace(
                tools=[tool("lookup"), tool("hidden")], nextCursor=None
            ))
            self.call_tool = AsyncMock(return_value=SimpleNamespace(
                isError=False, content=[SimpleNamespace(type="text", text="requirement")],
                structuredContent=None,
            ))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            state.closed.append("session")

    monkeypatch.setattr(client_module, "stdio_client", transport)
    monkeypatch.setattr(client_module, "streamablehttp_client", transport)
    monkeypatch.setattr(client_module, "ClientSession", Session)
    return state


@pytest.mark.parametrize("transport", ["stdio", "streamable_http"])
async def test_discovery_allowlist_dispatch_and_close(fake_mcp: Any, transport: str) -> None:
    connection = {"command": "python"} if transport == "stdio" else {"url": "http://local/mcp"}
    config = MCPServerConfig(transport=transport, allowed_tools=["lookup"], **connection)
    async with MCPToolManager({"external": config}) as manager:
        registry = ToolRegistry()
        manager.register_tools(registry)
        assert [s["function"]["name"] for s in registry.schemas()] == ["lookup"]
        assert registry.schemas()[0]["function"]["parameters"] == tool("lookup").inputSchema
        assert await registry.execute("lookup", {"query": "x"}) == "requirement"
        fake_mcp.sessions[0].call_tool.assert_awaited_once_with("lookup", {"query": "x"})
    assert fake_mcp.closed == ["session", "transport"]
    assert "error" in await manager.call_tool("lookup", {})


async def test_empty_allowlist_does_not_launch_server(fake_mcp: Any) -> None:
    async with MCPToolManager({"unused": MCPServerConfig(command="python")}) as manager:
        registry = ToolRegistry()
        manager.register_tools(registry)
        assert registry.schemas() == []
    assert fake_mcp.connections == []


@pytest.mark.parametrize("name", ["file_read", "submit_comment", "task_done"])
async def test_core_name_collision_closes_connections(fake_mcp: Any, name: str) -> None:
    original = client_module.ClientSession

    def factory(*args: Any, **kwargs: Any):
        session = original(*args, **kwargs)
        session.list_tools.return_value = SimpleNamespace(tools=[tool(name)], nextCursor=None)
        return session

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(client_module, "ClientSession", factory)
        with pytest.raises(ValueError, match="reserved"):
            async with MCPToolManager({"bad": MCPServerConfig(command="python", allowed_tools=[name])}):
                pass
    assert fake_mcp.closed == ["session", "transport"]


async def test_duplicate_external_names_are_rejected(fake_mcp: Any) -> None:
    config = MCPServerConfig(command="python", allowed_tools=["lookup"])
    with pytest.raises(ValueError, match="duplicated"):
        async with MCPToolManager({"first": config, "second": config}):
            pass
    assert fake_mcp.closed == ["session", "transport", "session", "transport"]


@pytest.mark.parametrize("failure", ["timeout", "exception", "remote"])
async def test_tool_failures_are_safe_text(fake_mcp: Any, failure: str) -> None:
    config = MCPServerConfig(command="python", allowed_tools=["lookup"], timeout_seconds=0.01)
    async with MCPToolManager({"external": config}) as manager:
        session = fake_mcp.sessions[0]
        if failure == "timeout":
            async def slow(*args: Any) -> None:
                await asyncio.Event().wait()
            session.call_tool.side_effect = slow
        elif failure == "exception":
            session.call_tool.side_effect = RuntimeError("secret-must-not-leak")
        else:
            session.call_tool.return_value.isError = True
        result = await manager.call_tool("lookup", {})
        assert "error" in result
        assert "secret-must-not-leak" not in result


async def test_server_forwards_local_review_and_preserves_errors(monkeypatch: Any) -> None:
    settings = Settings()
    review = AsyncMock(return_value=ReviewReport(stats=RunStats(errors=["incomplete run"])))
    monkeypatch.setattr(server, "load_config", lambda: settings)
    monkeypatch.setattr(server, "review_local", review)
    text = await server.review_local_diff("repo", "base", "head")
    review.assert_awaited_once_with("repo", "base", "head", settings=settings)
    assert "incomplete run" in text
    assert "未发现需要报告的问题" not in text


async def test_server_pr_reads_metadata_and_never_publishes(monkeypatch: Any) -> None:
    settings = Settings(github_token="offline-token")
    github = SimpleNamespace(get_pull=AsyncMock(return_value=SimpleNamespace(base_sha="b", head_sha="h")))

    @asynccontextmanager
    async def connection(*args: Any, **kwargs: Any):
        yield github

    review = AsyncMock(return_value=ReviewReport())
    monkeypatch.setattr(server, "load_config", lambda: settings)
    monkeypatch.setattr(server, "GitHubClient", connection)
    monkeypatch.setattr(server, "review_local", review)
    await server.review_pr("owner/repo", 42, "workspace")
    github.get_pull.assert_awaited_once_with(42)
    review.assert_awaited_once_with(Path("workspace"), "b", "h", settings=settings)


def test_cli_starts_stdio_server(monkeypatch: Any) -> None:
    calls = []
    monkeypatch.setattr(server, "serve", lambda: calls.append("stdio"))
    result = CliRunner().invoke(cli.app, ["mcp-serve"])
    assert result.exit_code == 0
    assert calls == ["stdio"]


async def test_real_stdio_server_discovers_tools_without_network() -> None:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "review_agent.mcp.server"],
        encoding="utf-8", encoding_error_handler="replace",
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        result = await session.list_tools()
        assert {item.name for item in result.tools} == {"review_local_diff", "review_pr"}


async def test_real_stdio_review_no_changes_is_offline(tmp_path: Path) -> None:
    import subprocess

    await asyncio.to_thread(subprocess.run,
        ["git", "init", str(tmp_path)], check=True, capture_output=True,
        encoding="utf-8", errors="replace",
    )
    await asyncio.to_thread(subprocess.run,
        ["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@example.com",
         "commit", "--allow-empty", "-m", "initial"],
        check=True, capture_output=True, encoding="utf-8", errors="replace",
    )
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "review_agent.mcp.server"],
        encoding="utf-8", encoding_error_handler="replace",
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        async with asyncio.timeout(15):
            result = await session.call_tool("review_local_diff", {"repo_path": str(tmp_path)})
        assert not result.isError
        assert "未发现需要报告的问题" in result.content[0].text


async def test_pipeline_passes_live_manager_to_reviewer_and_closes_it(
    fake_mcp: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = [FileDiff(path="app.py", status="modified", raw_patch="+x = 1")]
    monkeypatch.setattr(pipeline, "_prepare", lambda *a: (object(), changed, changed, [], []))
    monkeypatch.setattr(pipeline, "_read_rules", lambda *a: "")
    seen = []

    async def review(*args: Any, stats: RunStats, mcp_tools: MCPToolManager) -> Any:
        registry = ToolRegistry()
        mcp_tools.register_tools(registry)
        seen.append(await registry.execute("lookup", {"query": "contract"}))
        return [], stats

    monkeypatch.setattr(pipeline, "review_file_group", review)
    settings = Settings(
        enable_critic=False, enable_static_scan=False,
        mcp_servers={"issues": MCPServerConfig(command="python", allowed_tools=["lookup"])},
    )
    await pipeline.review_local("unused", settings=settings, llm=object())
    assert seen == ["requirement"]
    assert fake_mcp.closed == ["session", "transport"]
