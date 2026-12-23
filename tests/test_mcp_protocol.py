from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server import MCPServer
from mcp.types import TextContent

from mcp_docs import __version__
from mcp_docs.server import EXPECTED_TOOLS, mcp

ROOT = Path(__file__).resolve().parents[1]


async def assert_safe_tool_dispatch(client: Client) -> None:
    result = await client.call_tool("get_document", {"document_id": "not-a-uuid"})

    assert not result.is_error
    assert isinstance(result.content[0], TextContent)
    assert "Invalid document ID" in result.content[0].text


def test_server_uses_public_sdk_v2_metadata() -> None:
    assert isinstance(mcp, MCPServer)
    assert mcp.name == "mcp-docs"
    assert mcp.version == __version__


@pytest.mark.asyncio
async def test_server_supports_modern_and_legacy_protocols() -> None:
    async with Client(mcp, cache=None) as modern:
        assert modern.protocol_version == "2026-07-28"
        assert modern.server_info is not None
        assert modern.server_info.name == "mcp-docs"
        assert modern.server_info.version == __version__

        first = await modern.list_tools()
        second = await modern.list_tools()
        tool_names = [tool.name for tool in first.tools]

        assert tool_names == [tool.name for tool in second.tools] == EXPECTED_TOOLS
        assert first.result_type == "complete"
        assert first.ttl_ms == 0
        assert first.cache_scope == "private"
        assert first.meta == {
            "io.modelcontextprotocol/serverInfo": {
                "name": "mcp-docs",
                "version": __version__,
            }
        }
        await assert_safe_tool_dispatch(modern)

    async with Client(mcp, mode="legacy", cache=None) as legacy:
        assert legacy.protocol_version == "2025-11-25"
        assert legacy.server_info is not None
        assert legacy.server_info.name == "mcp-docs"
        assert legacy.server_info.version == __version__
        assert [tool.name for tool in (await legacy.list_tools()).tools] == EXPECTED_TOOLS
        await assert_safe_tool_dispatch(legacy)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_protocol"),
    [("auto", "2026-07-28"), ("legacy", "2025-11-25")],
)
async def test_stdio_entrypoint_supports_modern_and_legacy_wire_protocols(
    mode: str,
    expected_protocol: str,
) -> None:
    params = StdioServerParameters(
        command=str(Path(sys.executable).with_name("mcp-docs")),
        cwd=ROOT,
        env={"VECTOR_COLLECTION_NAME": "mcp_docs_protocol_test"},
    )

    async with Client(stdio_client(params), mode=mode, cache=None) as client:
        assert client.protocol_version == expected_protocol
        assert client.server_info is not None
        assert client.server_info.name == "mcp-docs"
        assert client.server_info.version == __version__
        assert [tool.name for tool in (await client.list_tools()).tools] == EXPECTED_TOOLS
        await assert_safe_tool_dispatch(client)


def test_tool_surface() -> None:
    assert sorted(EXPECTED_TOOLS) == [
        "delete_document",
        "get_document",
        "get_document_page_image",
        "get_status",
        "index_documents",
        "keyword_search",
        "list_documents",
        "manage_roots",
        "register_document",
        "search_documents",
        "update_document_tags",
    ]


@pytest.mark.asyncio
async def test_page_image_mcp_content(monkeypatch) -> None:
    import json
    from unittest.mock import AsyncMock

    from mcp.types import ImageContent

    from mcp_docs.tools import documents

    payload = {"document_id": "doc", "page_number": 1, "mime": "image/png", "data_base64": "YWJj"}
    monkeypatch.setattr(documents.ops, "get_document_page_image", AsyncMock(return_value=payload))
    async with Client(mcp, cache=None) as client:
        result = await client.call_tool("get_document_page_image", {"document_id": "doc"})
    assert not result.is_error
    assert len(result.content) == 2
    assert isinstance(result.content[0], TextContent)
    assert json.loads(result.content[0].text) == {
        "document_id": "doc",
        "page_number": 1,
        "mime": "image/png",
    }
    assert isinstance(result.content[1], ImageContent)
    assert result.content[1].data == "YWJj"
    assert result.content[1].mime_type == "image/png"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments", "operation", "args", "kwargs"),
    [
        (
            "index_documents",
            {"visuals": True},
            "indexing.index_document_visuals",
            (None,),
            {"force": False},
        ),
        (
            "index_documents",
            {"document_id": "doc", "visuals": True, "force": True},
            "indexing.index_document_visuals",
            ("doc",),
            {"force": True},
        ),
        ("index_documents", {"document_id": "doc"}, "indexing.index_document", ("doc",), {}),
        ("index_documents", {"force": True}, "indexing.index_all_documents", (), {"force": True}),
        ("manage_roots", {}, "roots.list_document_roots", (), {}),
        ("manage_roots", {"action": "scan"}, "roots.scan_all_roots", (), {}),
        ("manage_roots", {"action": "scan", "path": "p"}, "roots.scan_document_root", ("p",), {}),
        (
            "manage_roots",
            {"action": "add", "path": "p", "name": "n", "recursive": False, "auto_scan": False},
            "roots.add_document_root",
            ("p",),
            {"name": "n", "recursive": False, "auto_scan": False},
        ),
        (
            "manage_roots",
            {"action": "remove", "path": "p", "delete_documents": True},
            "roots.remove_document_root",
            ("p",),
            {"delete_documents": True},
        ),
    ],
)
async def test_consolidated_tool_dispatch(
    monkeypatch, tool, arguments, operation, args, kwargs
) -> None:
    from unittest.mock import AsyncMock

    op = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(f"mcp_docs.ops.{operation}", op)
    async with Client(mcp, cache=None) as client:
        result = await client.call_tool(tool, arguments)
    assert not result.is_error
    op.assert_awaited_once()
    assert op.await_args.args == args
    assert {k: v for k, v in op.await_args.kwargs.items() if k != "deps"} == kwargs


@pytest.mark.asyncio
async def test_invalid_consolidated_arguments() -> None:
    async with Client(mcp, cache=None) as client:
        result = await client.call_tool("index_documents", {"document_id": "doc", "force": True})
        assert "validation_failed" in result.content[0].text
        assert (await client.call_tool("manage_roots", {"action": "show"})).is_error
