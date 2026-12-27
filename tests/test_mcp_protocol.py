from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import get_args
from unittest.mock import AsyncMock, MagicMock

import anyio
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server import MCPServer
from mcp.types import ImageContent, TextContent
from vector_core import GlobalVocabulary
from vector_core.errors import EmbeddingUnavailableError

from mcp_docs import __version__, singletons
from mcp_docs.models import DocumentStatus, DocumentType, ExtractionStatus
from mcp_docs.server import EXPECTED_TOOLS, mcp
from mcp_docs.storage.database import DocumentStore
from mcp_docs.tools import _types
from tests.test_vocabulary_accounting import _make_indexer

ROOT = Path(__file__).resolve().parents[1]


def error_of(result) -> dict:
    """The error of a failed call, which is the same as text and as structured content."""
    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert json.loads(result.content[0].text) == result.structured_content
    return result.structured_content["error"]


async def assert_safe_tool_dispatch(client: Client) -> None:
    result = await client.call_tool("get_document", {"document_id": "missing.pdf"})
    error = error_of(result)
    assert error["code"] == "not_found" and "missing.pdf" in error["message"]


def test_server_uses_public_sdk_v2_metadata() -> None:
    assert isinstance(mcp, MCPServer)
    assert mcp.name == "mcp-docs"
    assert mcp.version == __version__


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
        env={
            "VECTOR_COLLECTION_NAME": "mcp_docs_protocol_test",
            **{key: os.environ[key] for key in os.environ if key.startswith(("VECTOR_", "DOCS_"))},
        },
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


async def test_tools_are_annotated() -> None:
    async with Client(mcp, cache=None) as client:
        hints = {tool.name: tool.annotations for tool in (await client.list_tools()).tools}
    assert all(hint.open_world_hint is False for hint in hints.values())
    assert {name for name, hint in hints.items() if hint.read_only_hint} == {
        "get_document",
        "get_document_page_image",
        "get_status",
        "keyword_search",
        "list_documents",
        "search_documents",
    }
    # Each of the others can overwrite or remove something.
    assert {name for name, hint in hints.items() if hint.destructive_hint} == {
        "delete_document",
        "index_documents",
        "manage_roots",
        "register_document",
        "update_document_tags",
    }


async def test_schemas_are_compact_and_spell_out_choices() -> None:
    async with Client(mcp, cache=None) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    for tool in tools.values():
        assert '"title"' not in json.dumps(tool.input_schema)
        assert tool.input_schema["additionalProperties"] is False
        # Results are not validated, so an error can replace any of them.
        assert tool.output_schema is None
        assert "Returns:" not in tool.description

    def choices(tool: str, parameter: str) -> list[str]:
        schema = tools[tool].input_schema["properties"][parameter]
        return schema.get("enum") or schema["anyOf"][0]["enum"]

    assert choices("search_documents", "modality") == ["text", "visual", "all"]
    for name in ("search_documents", "keyword_search", "list_documents"):
        assert choices(name, "doc_type") == [kind.value for kind in DocumentType]
    assert choices("list_documents", "status") == [status.value for status in DocumentStatus]
    assert choices("list_documents", "extraction_status") == [
        status.value for status in ExtractionStatus
    ]
    assert get_args(_types.DocType) == tuple(DocumentType)


async def test_server_introduces_itself() -> None:
    async with Client(mcp, cache=None) as client:
        for tool in ("search_documents", "keyword_search", "get_document", "register_document"):
            assert tool in client.instructions


async def test_page_image_mcp_content(monkeypatch) -> None:
    from mcp_docs.ops import documents

    payload = {"document_id": "doc", "page_number": 1, "mime": "image/png", "data_base64": "YWJj"}
    monkeypatch.setattr(documents, "get_document_page_image", AsyncMock(return_value=payload))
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
            {"delete_documents": True, "apply": False},
        ),
        (
            "manage_roots",
            {"action": "remove", "path": "p", "delete_documents": True, "apply": True},
            "roots.remove_document_root",
            ("p",),
            {"delete_documents": True, "apply": True},
        ),
        (
            "get_document",
            {"document_id": "doc", "include_chunks": True, "chunk_offset": 5, "chunk_limit": 2},
            "documents.get_document",
            ("doc",),
            {
                "content_hash": None,
                "include_chunks": True,
                "chunk_offset": 5,
                "chunk_limit": 2,
                "include_full_content": False,
                "start_char": None,
            },
        ),
        (
            "keyword_search",
            {"keyword": "a"},
            "search.keyword_search",
            ("a",),
            {
                "limit": 20,
                "doc_type": None,
                "search_filename": True,
                "search_content": True,
                "include_full_content": False,
            },
        ),
    ],
)
async def test_consolidated_tool_dispatch(
    monkeypatch, tool, arguments, operation, args, kwargs
) -> None:
    op = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(f"mcp_docs.ops.{operation}", op)
    async with Client(mcp, cache=None) as client:
        result = await client.call_tool(tool, arguments)
    assert not result.is_error
    op.assert_awaited_once()
    assert op.await_args.args == args
    assert {k: v for k, v in op.await_args.kwargs.items() if k != "deps"} == kwargs


async def test_every_tool_reports_errors_as_such(monkeypatch) -> None:
    """A returned error dict would be a successful result to the client."""
    failure = {"error_code": "conflict", "message": "busy", "details": {"by": "x"}}
    calls = {
        "register_document": ("documents.register_document", {"path": "x"}),
        "get_document": ("documents.get_document", {"document_id": "x"}),
        "update_document_tags": (
            "documents.update_document_tags",
            {"document_id": "x", "tags": []},
        ),
        "delete_document": ("documents.delete_document", {"document_id": "x"}),
        "list_documents": ("documents.list_documents", {}),
        "get_document_page_image": ("documents.get_document_page_image", {"document_id": "x"}),
        "index_documents": ("indexing.index_documents", {}),
        "get_status": ("indexing.get_status", {}),
        "manage_roots": ("roots.list_document_roots", {}),
        "search_documents": ("search.search_documents", {"query": "x"}),
        "keyword_search": ("search.keyword_search", {"keyword": "x"}),
    }
    assert sorted(calls) == sorted(EXPECTED_TOOLS)
    async with Client(mcp, cache=None) as client:
        for tool, (operation, arguments) in calls.items():
            monkeypatch.setattr(f"mcp_docs.ops.{operation}", AsyncMock(return_value=failure))
            error = error_of(await client.call_tool(tool, arguments))
            assert error == {"code": "conflict", "message": "busy", "details": {"by": "x"}}, tool


@pytest.mark.parametrize(
    ("tool", "arguments", "operation", "result"),
    [
        (
            "index_documents",
            {},
            "indexing.index_all_documents",
            {"indexed": 1, "errors": ["it failed"], "unavailable_sources": []},
        ),
        (
            "index_documents",
            {"force": True},
            "indexing.index_all_documents",
            {"indexed": 1, "errors": None, "visuals": {"pages": 2, "errors": ["it failed"]}},
        ),
        (
            "index_documents",
            {"visuals": True},
            "indexing.index_document_visuals",
            {"documents": 1, "pages": 2, "errors": ["it failed"]},
        ),
        (
            "manage_roots",
            {"action": "scan", "path": "x"},
            "roots.scan_document_root",
            {"files_new": 1, "errors": ["it failed"], "complete": False},
        ),
        (
            "manage_roots",
            {"action": "scan"},
            "roots.scan_all_roots",
            {"results": [{"errors": []}, {"errors": ["it failed"]}], "truncated": False},
        ),
        (
            "manage_roots",
            {"action": "add", "path": "x"},
            "roots.add_document_root",
            {"id": "x", "scan_result": {"files_new": 1, "errors": ["it failed"]}},
        ),
        (
            "manage_roots",
            {"action": "add", "path": "x"},
            "roots.add_document_root",
            {"id": "x", "scan_error": "it failed"},
        ),
    ],
)
async def test_incomplete_results_are_errors(
    monkeypatch, tool, arguments, operation, result
) -> None:
    """The client would otherwise take the part that was done for all of it."""
    monkeypatch.setattr(f"mcp_docs.ops.{operation}", AsyncMock(return_value=result))
    async with Client(mcp, cache=None) as client:
        error = error_of(await client.call_tool(tool, arguments))
    assert error == {"code": "incomplete", "message": "it failed", "details": result}


@pytest.mark.parametrize("path", ["", " "])
async def test_blank_root_is_not_the_current_directory(
    tmp_path, monkeypatch, sample_text, path
) -> None:
    root = sample_text.parent
    store = DocumentStore(tmp_path / "documents.db")
    monkeypatch.setattr(singletons, "get_document_store", lambda: store)
    monkeypatch.chdir(root)
    store.add_root(str(root))
    store.register(sample_text, document_root=str(root))
    try:
        async with Client(mcp, cache=None) as client:
            for arguments in (
                {"action": "remove", "delete_documents": True, "apply": True},
                {"action": "scan"},
                {"action": "add"},
            ):
                result = await client.call_tool("manage_roots", {**arguments, "path": path})
                assert error_of(result)["code"] == "invalid_input"
        assert store.get_root(str(root)) and store.count() == 1
    finally:
        store.close()


class TestCallsThatDoNotFit:
    """The SDK would drop unknown arguments, and report others that are invalid as plain text."""

    @pytest.fixture
    def operations(self, monkeypatch):
        """Every operation, none of which may be reached."""
        operations = AsyncMock()
        for name in (
            "roots.remove_document_root",
            "roots.list_document_roots",
            "documents.list_documents",
            "documents.get_document",
            "documents.update_document_tags",
            "indexing.get_status",
            "indexing.index_documents",
            "roots.add_document_root",
            "search.search_documents",
        ):
            monkeypatch.setattr(f"mcp_docs.ops.{name}", operations)
        yield operations
        operations.assert_not_awaited()

    @pytest.mark.parametrize("mode", ["auto", "legacy"])
    @pytest.mark.parametrize(
        ("tool", "arguments", "problems"),
        [
            (
                "manage_roots",
                {"action": "remove", "path": "/x", "delete_documents": True, "dryRun": True},
                ["dryRun: unknown argument"],
            ),
            (
                "manage_roots",
                {"action": "remove", "path": "/x", "delete_documents": True, "aply": True},
                ["aply: unknown argument", "it takes action, path,", " apply)"],
            ),
            *(
                (
                    "manage_roots",
                    {
                        **{"action": "remove", "path": "/x", "delete_documents": True},
                        **{"apply": True, name: value},
                    },
                    [f"{name}: Input should be a valid boolean"],
                )
                for name in ("apply", "delete_documents")
                for value in ("yes", "true", 1)
            ),
            (
                "manage_roots",
                {"action": "add", "path": "/x", "recursive": 0, "auto_scan": "no"},
                ["recursive: Input should be a valid", "auto_scan: Input should be a valid"],
            ),
            (
                "index_documents",
                {"force": "on", "visuals": 1},
                ["force: Input should be a valid boolean", "visuals: Input should be a valid"],
            ),
            ("get_status", {"verbose": True}, ["verbose: unknown argument", "it takes none"]),
            ("manage_roots", {"action": "show"}, ["action: Input should be 'list', 'add'"]),
            ("list_documents", {"status": "gone"}, ["status: Input should be 'active'"]),
            ("search_documents", {"query": "x", "doc_type": "pyhton"}, ["doc_type: Input"]),
            ("update_document_tags", {"tags": ["a"]}, ["document_id: Field required"]),
            ("update_document_tags", {"document_id": "x", "tags": ["a", 1]}, ["tags.1: Input"]),
            (
                "get_document",
                {"id": "x", "chunk_limit": "many"},
                ["id: unknown argument", "chunk_limit: Input should be a valid integer"],
            ),
            ("find_documents", {"query": "x"}, ["Unknown tool: find_documents"]),
        ],
    )
    async def test_is_refused(self, operations, mode, tool, arguments, problems) -> None:
        async with Client(mcp, mode=mode, cache=None) as client:
            error = error_of(await client.call_tool(tool, arguments))
        assert error.keys() == {"code", "message"} and error["code"] == "invalid_input"
        for problem in problems:
            assert problem in error["message"]
        assert "pydantic" not in error["message"]

    async def test_arguments_in_json_strings_still_fit(self, monkeypatch) -> None:
        """Some clients send lists that way, and the SDK reads them."""
        tag = AsyncMock(return_value={"id": "x"})
        monkeypatch.setattr("mcp_docs.ops.documents.update_document_tags", tag)
        async with Client(mcp, cache=None) as client:
            arguments = {"document_id": "x", "tags": '["a", "b"]'}
            assert not (await client.call_tool("update_document_tags", arguments)).is_error
        assert tag.await_args.args == ("x", ["a", "b"])

    async def test_combination_is_refused_by_the_operation(self) -> None:
        async with Client(mcp, cache=None) as client:
            result = await client.call_tool("index_documents", {"document_id": "x", "force": True})
        assert error_of(result)["code"] == "validation_failed"


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (EmbeddingUnavailableError("http://embed", 0.0, "offline"), "embedding_service_error"),
        (RuntimeError("broken"), "internal_error"),
    ],
)
async def test_exceptions_have_the_form_of_errors(monkeypatch, caplog, failure, code) -> None:
    search = AsyncMock(side_effect=failure)
    monkeypatch.setattr("mcp_docs.ops.search.search_documents", search)
    async with Client(mcp, cache=None) as client:
        error = error_of(await client.call_tool("search_documents", {"query": "x"}))
    assert error == {"code": code, "message": str(failure)}
    assert "search_documents failed" in caplog.text


@pytest.mark.usefixtures("embedding_generation")
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_cancelled_write_does_not_end_the_server(
    tmp_path, monkeypatch, sample_text, mode
) -> None:
    store = DocumentStore(tmp_path / "documents.db")
    indexer, storage = _make_indexer(store, GlobalVocabulary(db_path=tmp_path / "vocabulary.db"))
    indexer.ensure_collection = AsyncMock()
    document = store.register(sample_text)
    store.update(document.id, extraction_status=ExtractionStatus.EXTRACTED)
    await indexer.index_document(document.id, "text")
    monkeypatch.setattr(singletons, "get_document_store", lambda: store)
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    writing, undone = asyncio.Event(), asyncio.Event()
    upsert, revert = storage.upsert, indexer._revert_vocabulary_update

    async def slow_upsert(*args, **kwargs):
        writing.set()
        await asyncio.sleep(0.1)
        await upsert(*args, **kwargs)

    async def last_step(*args):
        await revert(*args)
        undone.set()

    storage.upsert = slow_upsert
    indexer._revert_vocabulary_update = last_step
    arguments = {"document_id": str(document.id), "tags": ["new"]}
    try:
        async with asyncio.timeout(60), Client(mcp, mode=mode, cache=None) as client:
            async with anyio.create_task_group() as requests:
                requests.start_soon(client.call_tool, "update_document_tags", arguments)
                await writing.wait()
                requests.cancel_scope.cancel()
            await undone.wait()
            for _ in range(2):
                assert not (await client.call_tool("list_documents", {})).is_error
    finally:
        store.close()


class TestStartup:
    """A server takes over what `docs add --no-wait` and interrupted processes left."""

    @pytest.fixture
    def store(self, tmp_path, monkeypatch):
        store = DocumentStore(tmp_path / "documents.db")
        monkeypatch.setattr(singletons, "get_document_store", lambda: store)
        yield store
        store.close()

    @pytest.fixture
    def indexer(self, store, monkeypatch):
        indexer = MagicMock()
        indexer.collection_operation.side_effect = lambda **_: nullcontext()
        indexed = asyncio.Event()

        async def index(document_id, text, **kwargs):
            indexed.set()
            return 1

        indexer.index_document = AsyncMock(side_effect=index)
        indexer.indexed = indexed
        monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
        return indexer

    async def test_waiting_documents_are_processed(self, store, indexer, sample_text) -> None:
        document = store.register(sample_text)
        async with Client(mcp, cache=None):
            await asyncio.wait_for(indexer.indexed.wait(), timeout=60)
        assert store.read(document.id).extraction_status == "indexed"
        # The services ended with the server.
        assert not singletons._document_processor.is_initialized

    async def test_clients_do_not_wait_for_it(self, store, monkeypatch, sample_text) -> None:
        store.register(sample_text)
        started = asyncio.Event()

        async def hang():
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(singletons, "get_document_indexer", hang)
        async with asyncio.timeout(60), Client(mcp, cache=None) as client:
            await started.wait()
            listed = await client.call_tool("list_documents", {})
            assert json.loads(listed.content[0].text)["results"][0]["path"] == str(sample_text)

    async def test_nothing_is_loaded_without_need(self, store, monkeypatch, sample_text) -> None:
        document = store.register(sample_text)
        store.update(document.id, extraction_status=ExtractionStatus.INDEXED)
        get_processor = AsyncMock()
        monkeypatch.setattr(singletons, "get_document_processor", get_processor)
        async with Client(mcp, cache=None) as client:
            await client.call_tool("list_documents", {})
        get_processor.assert_not_awaited()

    async def test_failed_recovery_does_not_end_the_server(
        self, store, monkeypatch, sample_text, caplog
    ) -> None:
        store.register(sample_text)
        monkeypatch.setattr(
            singletons, "get_document_indexer", AsyncMock(side_effect=RuntimeError("offline"))
        )
        async with Client(mcp, cache=None) as client:
            await singletons.recover_queue()
            assert not (await client.call_tool("list_documents", {})).is_error
        assert "Could not recover the document queue" in caplog.text
