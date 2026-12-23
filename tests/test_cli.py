"""Exercise the public CLI with isolated SQLite stores and no network services."""

import json
import logging
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from mcp_docs import __version__, cli, singletons
from mcp_docs.models import ExtractionStatus
from mcp_docs.ops import glossary, indexing, search
from mcp_docs.processing import DocumentProcessor
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    store = DocumentStore(tmp_path / "documents.db")
    monkeypatch.setattr(singletons, "get_document_store", lambda: store)
    monkeypatch.setattr(singletons, "get_document_processor", AsyncMock(side_effect=AssertionError))
    yield store
    store.close()
    root.handlers[:] = handlers
    root.setLevel(level)


def run(capsys, *argv):
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("argv", [["--help"], ["--version"], ["skill"], ["skill", "--path"]])
def test_cold_commands(argv):
    script = """
import sys
from mcp_docs import cli
assert cli.main(sys.argv[1:]) == 0
for name in ('mcp', 'vector_core', 'qdrant_client', 'mcp_docs.server', 'mcp_docs.settings'):
    assert name not in sys.modules, name
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *argv], check=True, text=True, capture_output=True
    )
    assert not result.stderr
    if argv == ["--version"]:
        assert result.stdout.strip() == f"docs {__version__}"
    elif argv[0] == "skill":
        source = Path(__file__).parents[1] / "skills/docs/SKILL.md"
        output = Path(result.stdout.strip()).read_text() if "--path" in argv else result.stdout
        assert output == source.read_text()
    else:
        assert "search" in result.stdout


def test_no_mcp_needed_for_backend_and_graceful_missing_sdk():
    script = """
import sys
sys.modules['mcp'] = None
from mcp_docs import cli
assert cli.main(['queue', 'ls', '--json']) == 0
assert 'mcp_docs.server' not in sys.modules
assert cli.main(['mcp']) == 2
"""
    result = subprocess.run(
        [sys.executable, "-c", script], check=True, text=True, capture_output=True
    )
    assert isinstance(json.loads(result.stdout), list)
    assert "'mcp' package" in result.stderr


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--json"],
        ["search"],
        ["grep", "x", "--name-only", "--content-only"],
        ["x", "-n", "0"],
        ["x", "--no-ch"],
        ["doc", "ls", "--stat", "active"],
        ["doc", "show"],
        ["doc", "show", "x", "--hash", "y"],
        ["root", "scan"],
        ["root", "scan", ".", "--all"],
        ["index", "id", "--force"],
        ["index"],
        ["queue", "wait", "id", "--timeout", "nan"],
        ["hash", "verify"],
        ["gloss", "update", "x", "--alias", "y", "--clear-aliases"],
        ["doc", "show", "bad-uuid"],
        ["search", " "],
        ["search", "x", "--type", "invalid"],
    ],
)
def test_usage(capsys, argv):
    code, out, err = run(capsys, *argv)
    assert code == 2 and not out and err


def test_interleaved_search_flags(monkeypatch, capsys):
    op = AsyncMock(return_value=[])
    monkeypatch.setattr(search, "search_documents", op)
    result = run(
        capsys,
        "--json",
        "tax",
        "-n",
        "3",
        "return",
        "-t",
        "pdf",
        "--tag",
        "a",
        "--no-chunks",
        "--tag",
        "b",
    )
    assert result == (0, "[]\n", "")
    op.assert_awaited_once_with(
        query="tax return",
        limit=3,
        doc_type="pdf",
        tags=["a", "b"],
        include_chunks=False,
        modality="text",
        image_path=None,
    )
    assert run(capsys, "--", "status", "--literal")[0] == 0
    assert op.await_args.kwargs["query"] == "status --literal"
    grep = AsyncMock(return_value=[{"path": "a"}, {"path": "a"}, {"path": "b"}])
    monkeypatch.setattr(search, "keyword_search", grep)
    assert run(capsys, "grep", "annual", "--files", "report", "--name-only") == (0, "a\nb\n", "")
    grep.assert_awaited_once_with(
        keyword="annual report",
        limit=100,
        doc_type=None,
        search_filename=True,
        search_content=False,
    )


def test_globals_at_all_levels(monkeypatch, capsys):
    monkeypatch.setenv("VECTOR_COLLECTION_NAME", "env")
    configure = MagicMock()
    monkeypatch.setattr(cli, "_configure_logging", configure)

    async def capture(**kwargs):
        return {"collection": settings.collection_name}

    monkeypatch.setattr(glossary, "list_glossary", capture)
    code, out, err = run(
        capsys,
        "-v",
        "--collection",
        "before",
        "gloss",
        "-v",
        "--json",
        "ls",
        "-vv",
        "-q",
        "--no-color",
        "--collection",
        "after",
    )
    assert code == 0 and not err and json.loads(out) == {"collection": "after"}
    configure.assert_called_once_with(4, True)
    assert settings.collection_name == "env"


@pytest.mark.parametrize(
    ("command", "operation"),
    [
        ("similar id", "search.find_similar_documents"),
        ("chunks id", "search.get_document_chunks"),
        ("doc", "documents.list_documents"),
        ("doc show id", "documents.get_document"),
        ("doc show --hash abc", "documents.get_document_by_hash"),
        ("doc tag id a b", "documents.update_document_tags"),
        ("doc rm id", "documents.delete_document"),
        ("root", "roots.list_document_roots"),
        ("root show path", "roots.get_document_root"),
        ("root rm path --delete-documents", "roots.remove_document_root"),
        ("root scan --all --no-wait", "roots.scan_all_roots"),
        ("fs mv missing dest", "filesystem.move_file"),
        ("fs mv . dest", "filesystem.move_directory"),
        ("fs rename path name", "filesystem.rename_directory"),
        ("fs mkdir path --parents", "filesystem.create_directory"),
        ("fs rmdir path --recursive", "filesystem.delete_directory"),
        ("index id", "indexing.index_document"),
        ("index --all --force", "indexing.index_all_documents"),
        ("gloss", "glossary.list_glossary"),
        ("gloss lookup term", "glossary.lookup_term"),
        ("gloss search some text", "glossary.search_glossary"),
        ("gloss add t e d --alias a", "glossary.add_glossary_entry"),
        ("gloss rm term", "glossary.delete_glossary_entry"),
        ("hash lookup h", "hashes.lookup_hash"),
        ("hash verify h --no-file", "hashes.verify_document_reference"),
        ("hash verify a b --no-file", "hashes.batch_verify_references"),
    ],
)
def test_dispatch(monkeypatch, capsys, command, operation):
    op = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(f"mcp_docs.ops.{operation}", op)
    code, out, err = run(capsys, *command.split(), "--json")
    assert code == 0 and json.loads(out) == {"ok": True} and not err
    op.assert_awaited_once()


def test_gloss_update_only_requested_fields(monkeypatch, capsys):
    op = AsyncMock(return_value={})
    monkeypatch.setattr(glossary, "update_glossary_entry", op)
    assert run(capsys, "gloss", "update", "t", "--clear-domain", "--clear-aliases")[0] == 0
    op.assert_awaited_once_with("t", domain=None, aliases=[])
    assert run(capsys, "gloss", "update", "t", "--definition", "new")[0] == 0
    op.assert_awaited_with("t", definition="new")


@pytest.mark.parametrize(
    ("failure", "exit_code"), [(RuntimeError("offline"), 1), (KeyboardInterrupt(), 130)]
)
def test_failure_and_cleanup(monkeypatch, capsys, failure, exit_code):
    async def fail(**kwargs):
        print("backend diagnostic")
        raise failure

    monkeypatch.setattr(search, "search_documents", fail)
    cleanup = AsyncMock()
    monkeypatch.setattr(singletons, "cleanup_async_resources", cleanup)
    code, out, err = run(capsys, "query", "--json")
    assert code == exit_code and not out and "backend diagnostic" in err
    cleanup.assert_awaited_once()


def test_error_response_and_cleanup_failure(monkeypatch, capsys):
    op = AsyncMock(return_value={"error_code": "not_found", "message": "missing"})
    monkeypatch.setattr(search, "search_documents", op)
    code, out, err = run(capsys, "test", "--json")
    assert code == 1 and not out and "missing" in err
    op.return_value = [{"path": "file"}]
    monkeypatch.setattr(
        singletons, "cleanup_async_resources", AsyncMock(side_effect=OSError("close"))
    )
    code, out, err = run(capsys, "test", "--json")
    assert code == 1 and not out and "close" in err


def test_no_wait_and_queue_use_persisted_state(monkeypatch, capsys, tmp_path):
    start = AsyncMock(side_effect=AssertionError("unexpected recovery"))
    monkeypatch.setattr(DocumentProcessor, "start", start)
    path = tmp_path / "test.txt"
    path.write_text("test")
    code, out, err = run(capsys, "doc", "add", str(path), "--no-wait", "--json")
    assert code == 0 and not err and json.loads(out)["extraction_status"] == "queued"
    doc_id = json.loads(out)["id"]
    assert json.loads(run(capsys, "queue", "ls", "--json")[1])[0]["document_id"] == doc_id
    assert json.loads(run(capsys, "queue", "status", doc_id, "--json")[1])["status"] == "queued"
    monkeypatch.setattr(
        indexing, "get_embedding_status", AsyncMock(return_value={"embedding_dim": 8})
    )
    summary = json.loads(run(capsys, "status", "--json")[1])
    assert summary == {
        "documents": 1,
        "queue": {"queued": 1},
        "embedding": {"embedding_dim": 8},
        "visuals": {"documents": 0, "pages": 0},
    }
    assert run(capsys, "queue", "wait", doc_id, "--timeout", "0.01")[0] == 1
    assert run(capsys, "queue", "cancel", doc_id)[0] == 0
    assert json.loads(run(capsys, "queue", "wait", doc_id, "--json")[1])["status"] == "cancelled"
    assert json.loads(run(capsys, "queue", "--json")[1]) == []
    start.assert_not_awaited()


def test_queue_wait_exits_nonzero_on_failed_processing_while_status_succeeds(
    capsys, isolated, tmp_path
):
    doc_file = tmp_path / "broken.txt"
    doc_file.write_text("hello", encoding="utf-8")
    code, out, _ = run(capsys, "doc", "add", str(doc_file), "--no-wait", "--json")
    assert code == 0
    doc_id = json.loads(out)["id"]
    from uuid import UUID

    from mcp_docs import singletons

    store = singletons.get_document_store()
    attempt = store.start_processing_attempt(UUID(doc_id))
    assert attempt is not None
    store.fail_processing_attempt(UUID(doc_id), attempt, "OCR backend down")

    status_code, status_out, _ = run(capsys, "queue", "status", doc_id, "--json")
    assert status_code == 0
    assert json.loads(status_out)["status"] == "failed"

    wait_code, wait_out, wait_err = run(capsys, "queue", "wait", doc_id, "--json")
    assert (wait_code, wait_out) == (1, "")
    assert "OCR backend down" in wait_err


@pytest.mark.parametrize("command", ["doc add", "root add", "root scan"])
def test_process_only_this_invocations_submissions(
    monkeypatch, capsys, isolated, tmp_path, command
):
    store = isolated
    original = {}
    for status in (ExtractionStatus.QUEUED, ExtractionStatus.PROCESSING, ExtractionStatus.FAILED):
        path = tmp_path / f"{status.value}.txt"
        path.write_text(status.value)
        doc = store.register(path)
        store.update(doc.id, extraction_status=status)
        original[doc.id] = status
    root = tmp_path / "reports"
    root.mkdir()
    path = root / "new.txt"
    path.write_text("fresh report")
    indexer = MagicMock()
    indexer.collection_operation.return_value = nullcontext()

    async def index(doc_id, text):
        store.update(doc_id, extraction_status=ExtractionStatus.INDEXED)
        return 1

    indexer.index_document = AsyncMock(side_effect=index)
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    recovery = AsyncMock(side_effect=AssertionError("must not recover"))
    monkeypatch.setattr(DocumentProcessor, "_reenqueue_orphaned_documents", recovery)
    monkeypatch.setattr(DocumentProcessor, "_index_extracted_documents", recovery)
    if command == "root scan":
        store.add_root(str(root))
    target = path if command == "doc add" else root
    code, out, err = run(capsys, *command.split(), str(target), "--json")
    assert code == 0, err
    assert "Processing" in err and json.loads(out)
    new = store.get_by_path(str(path))
    assert new.extraction_status == ExtractionStatus.INDEXED
    indexer.index_document.assert_awaited_once_with(new.id, "fresh report")
    recovery.assert_not_awaited()
    assert all(store.read(key).extraction_status == state for key, state in original.items())
    if command == "doc add":
        assert json.loads(out)["extraction_status"] == "indexed"
        assert run(capsys, "doc", "add", str(path), "--json")[0] == 0
        assert indexer.index_document.await_count == 1


def test_scan_no_wait_persists_new_and_modified_documents(monkeypatch, isolated, tmp_path, capsys):
    root = tmp_path / "reports"
    root.mkdir()
    path = root / "report.txt"
    path.write_text("first")
    indexer = MagicMock()
    indexer.collection_operation.return_value = nullcontext()
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    start = AsyncMock(side_effect=AssertionError("unexpected worker"))
    monkeypatch.setattr(DocumentProcessor, "start", start)
    assert run(capsys, "root", "add", str(root), "--no-wait")[0] == 0
    doc = isolated.get_by_path(str(path))
    assert doc.extraction_status == ExtractionStatus.QUEUED
    isolated.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
    path.write_text("modified")
    assert run(capsys, "root", "scan", "--all", "--no-wait")[0] == 0
    assert isolated.read(doc.id).extraction_status == ExtractionStatus.QUEUED
    start.assert_not_awaited()


def test_list_wrapped_backend_error(monkeypatch, capsys):
    op = AsyncMock(return_value=[{"error_code": "service_unavailable", "message": "offline"}])
    monkeypatch.setattr(glossary, "search_glossary", op)
    code, out, err = run(capsys, "gloss", "search", "term", "--json")
    assert code == 1 and not out and "offline" in err


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_legacy_entrypoint_cold(flag):
    result = subprocess.run(
        [sys.executable, "-m", "mcp_docs", flag], text=True, capture_output=True, check=True
    )
    assert "mcp-docs" in result.stdout and not result.stderr


def test_indexing_failure_preserves_extracted_document(monkeypatch, isolated, tmp_path, capsys):
    path = tmp_path / "invoice.txt"
    path.write_text("invoice")
    indexer = MagicMock()
    indexer.collection_operation.return_value = nullcontext()
    indexer.index_document = AsyncMock(side_effect=RuntimeError("index offline"))
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    fail_attempt = MagicMock(wraps=isolated.fail_processing_attempt)
    monkeypatch.setattr(isolated, "fail_processing_attempt", fail_attempt)
    code, out, err = run(capsys, "doc", "add", str(path), "--json")
    assert code == 1 and not out and "index offline" in err
    fail_attempt.assert_not_called()
    doc = isolated.get_by_path(str(path))
    assert doc.extraction_status == ExtractionStatus.EXTRACTED
    assert doc.extraction_error is None

    async def publish(doc_id, *args, **kwargs):
        isolated.update(doc_id, extraction_status=ExtractionStatus.INDEXED)
        return 1

    indexer.index_document = publish
    assert run(capsys, "index", str(doc.id))[0] == 0
    assert isolated.read(doc.id).extraction_status == ExtractionStatus.INDEXED


def test_passive_processor_never_allocates_executor(monkeypatch, tmp_path, capsys):
    pool = MagicMock()
    monkeypatch.setattr("mcp_docs.processing.queue.ThreadPoolExecutor", pool)
    path = tmp_path / "queued.txt"
    path.write_text("deferred")
    code, out, _ = run(capsys, "doc", "add", str(path), "--no-wait", "--json")
    assert code == 0
    assert run(capsys, "queue", "status", json.loads(out)["id"])[0] == 0
    pool.assert_not_called()


@pytest.mark.parametrize("suffix", [[], ["--json"]])
def test_skill_path_sanitizes_surrogates(monkeypatch, capsys, suffix):
    monkeypatch.setattr(cli, "read_skill", lambda: ("text", "caf\u00e9\udcff"))
    code, out, err = run(capsys, "skill", "--path", *suffix)
    assert code == 0 and not err and "caf\u00e9\ufffd" in out
    assert (json.loads(out) if suffix else out.strip()) == "caf\u00e9\ufffd"


@pytest.mark.parametrize(
    "argv",
    [
        ["search", "  "],
        ["add", "term", "expansion", "definition", "--domain", " "],
        ["add", "term", "expansion", "definition", "--alias", " "],
        ["update", "term", "--alias", " "],
        ["update", " ", "--clear-aliases"],
    ],
)
def test_blank_glossary_inputs_fail_before_backend(monkeypatch, capsys, argv):
    helper = AsyncMock(side_effect=AssertionError)
    monkeypatch.setattr(singletons, "get_glossary_helper", helper)
    code, out, err = run(capsys, "gloss", *argv, "--json")
    assert code == 2 and not out and err
    helper.assert_not_awaited()


def test_result_check_tolerates_nulls_and_non_dicts():
    cli._check_result([None, 3, "message", {"scan_result": None}])
    with pytest.raises(RuntimeError, match="scan failed"):
        cli._check_result({"scan_result": None, "errors": ["scan failed"]})
    with pytest.raises(RuntimeError, match="visual failed"):
        cli._check_result({"visuals": {"errors": ["visual failed"]}})


def test_both_cleanup_phases_fail(monkeypatch, capsys):
    monkeypatch.setattr(search, "search_documents", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        singletons, "cleanup_async_resources", AsyncMock(side_effect=OSError("first"))
    )
    close = MagicMock(side_effect=OSError("second"))
    monkeypatch.setattr(singletons, "cleanup_sync_resources", close)
    assert run(capsys, "search", "query", "--json") == (1, "", "docs: error: first\n")
    close.assert_called_once()


@pytest.mark.parametrize(
    ("value", "expected", "err"),
    [
        (None, 0, ""),
        (7, 7, ""),
        ("failure\udcff", 1, "failure\ufffd\n"),
    ],
)
def test_system_exit_codes(monkeypatch, capsys, value, expected, err):
    monkeypatch.setattr(cli, "_run_mcp", MagicMock(side_effect=SystemExit(value)))
    assert run(capsys, "mcp") == (expected, "", err)


@pytest.mark.parametrize(
    ("bundle", "value", "attr", "expected"),
    [
        ("-qn", "5", "limit", 5),
        ("-vn", "5", "limit", 5),
        ("-qt", "pdf", "doc_type", "pdf"),
    ],
)
def test_query_bundles(bundle, value, attr, expected):
    args = cli.build_parser().parse_args(cli.route_argv([bundle, value, "foo"]))
    assert args.command == "search" and args.query == ["foo"]
    assert getattr(args, attr) == expected
    assert args.quiet if "q" in bundle else args.verbose_1 == 1


@pytest.mark.parametrize("image_args", [["--image", "photo.png"], ["--image=photo.png"]])
def test_image_search_routing(monkeypatch, capsys, image_args):
    op = AsyncMock(return_value=[])
    monkeypatch.setattr(search, "search_documents", op)
    assert run(capsys, *image_args, "--json") == (0, "[]\n", "")
    assert op.await_args.kwargs["image_path"] == "photo.png"
    assert op.await_args.kwargs["query"] == ""
    assert run(capsys, "search", "first", "--modality", "all", "second", *image_args)[0] == 0
    assert op.await_args.kwargs["query"] == "first second"
    assert op.await_args.kwargs["modality"] == "all"


def test_image_option_value_does_not_trigger_search_routing(capsys):
    args = ["--collection", "--image"]
    assert cli.route_argv(args) == args
    assert run(capsys, *args)[:2] == (2, "")


def test_index_all_surfaces_nested_visual_errors(monkeypatch, capsys):
    result = {"indexed": 1, "errors": None, "visuals": {"errors": ["visual failed"]}}
    monkeypatch.setattr(indexing, "index_all_documents", AsyncMock(return_value=result))
    code, out, err = run(capsys, "index", "--all", "--json")
    assert code == 1 and not out and "visual failed" in err


def test_visual_index_and_page_image(monkeypatch, capsys, tmp_path):
    from mcp_docs.ops import documents

    op = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(indexing, "index_document_visuals", op)
    assert run(capsys, "index", "abc", "--visuals", "--force")[0] == 0
    op.assert_awaited_with("abc", force=True)
    assert run(capsys, "index", "--all", "--visuals")[0] == 0
    op.assert_awaited_with(None, force=False)
    monkeypatch.setattr(
        documents,
        "get_document_page_image",
        AsyncMock(
            return_value={
                "document_id": "abc",
                "page_number": 2,
                "data_base64": "aGVsbG8=",
                "mime": "image/png",
                "width": 12,
                "height": 8,
            }
        ),
    )
    path = tmp_path / "page.png"
    code, out, err = run(
        capsys, "doc", "page-image", "abc", "--page", "2", "--out", str(path), "--json"
    )
    assert code == 0 and not err and path.read_bytes() == b"hello"
    assert "data_base64" not in json.loads(out) and "aGVsbG8=" not in out
    assert run(capsys, "doc", "page-image", "abc", "--page", "2") == (
        0, "Page 2: image/png, 12x8, 5 bytes\n", ""
    )
    result = run(capsys, "doc", "page-image", "abc", "--json")
    documents.get_document_page_image.assert_awaited_with("abc", 1)
    assert result[0] == 0 and "out" not in json.loads(result[1])
    assert "aGVsbG8=" not in result[1]
    assert run(capsys, "doc", "page-image", "abc", "--page", "0")[0] == 2
