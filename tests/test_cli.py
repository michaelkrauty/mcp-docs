"""Exercise the public CLI with isolated SQLite stores and no network services."""

import json
import logging
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import EmbeddingUnavailableError

from mcp_docs import __version__, cli, singletons
from mcp_docs.models import DocumentStatus, ExtractionStatus, IndexDeletionError
from mcp_docs.ops import documents, indexing, roots, search
from mcp_docs.ops._common import check_complete
from mcp_docs.processing import DocumentProcessor
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore, compute_file_hash

EMPTY = make_list_envelope([])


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


@pytest.fixture
def indexer(monkeypatch, isolated):
    """An indexer that marks documents indexed without a vector database."""
    fake = MagicMock()
    fake.collection_operation.return_value = nullcontext()

    async def index(document_id, text, *, mark_indexed=True, **kwargs):
        if mark_indexed:
            isolated.update(document_id, extraction_status=ExtractionStatus.INDEXED)
        return 1

    fake.index_document = AsyncMock(side_effect=index)
    for name in (
        "delete_document_index",
        "update_document_tags_in_index",
        "relocate_document",
    ):
        setattr(fake, name, AsyncMock())
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=fake))
    return fake


def run(capsys, *argv):
    try:
        code = cli.main(argv)
    except SystemExit as exc:  # argparse
        code = exc.code
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def run_json(capsys, *argv):
    code, out, err = run(capsys, *argv, "--json")
    return code, json.loads(out), err


def python(script, *argv, check=False, env=None):
    return subprocess.run(
        [sys.executable, "-c", script, *argv], text=True, capture_output=True, check=check, env=env
    )


COLD = """
import sys
from mcp_docs import cli
try:
    code = cli.main(sys.argv[1:])
except SystemExit as exc:
    code = exc.code
assert code == 0
for name in ('mcp', 'pydantic', 'httpx', 'qdrant_client', 'mcp_docs.settings'):
    assert name not in sys.modules, name
"""


@pytest.mark.parametrize(
    "argv", [["--help"], ["help"], ["help", "root"], ["--version"], ["skill"], ["skill", "--path"]]
)
def test_cold_commands(argv):
    result = python(COLD, *argv, check=True)
    assert not result.stderr
    if argv == ["--version"]:
        assert result.stdout.strip() == f"docs {__version__}"
    elif argv[0] == "skill":
        source = Path(__file__).parents[1] / "skills/docs/SKILL.md"
        output = Path(result.stdout.strip()).read_text() if "--path" in argv else result.stdout
        assert output == source.read_text()
    else:
        assert result.stdout.startswith(" ".join(["usage: docs", *argv[1:], "[-h]"]))


SLOW_IMPORTS = "qdrant_client markitdown pypdf docx pptx PIL pdf2image"


def test_registry_commands_load_no_backend(tmp_path):
    path = tmp_path / "report.txt"
    path.write_text("report")
    script = f"""
import sys
from mcp_docs import cli
for argv in (["add", sys.argv[1], "--no-wait"], ["ls"], ["show", sys.argv[1]], ["root"]):
    assert cli.main([*argv, "--json"]) == 0, argv
loaded = [name for name in "{SLOW_IMPORTS}".split() if name in sys.modules]
assert not loaded, loaded
"""
    python(
        script, str(path), check=True, env={**os.environ, "VECTOR_SHARED_DATA_DIR": str(tmp_path)}
    )


def test_services_load_no_extraction_libraries():
    script = f"""
import sys
import mcp_docs.indexing.visuals, mcp_docs.processing, mcp_docs.search
loaded = [name for name in "{SLOW_IMPORTS}".split()[1:] if name in sys.modules]
assert not loaded, loaded
"""
    python(script, check=True)


def test_no_mcp_needed_for_backend_and_graceful_missing_sdk():
    script = """
import sys
sys.modules['mcp'] = None
from mcp_docs import cli
assert cli.main(['ls', '--json']) == 0
assert 'mcp_docs.server' not in sys.modules
assert cli.main(['mcp']) == 2
"""
    result = python(script, check=True)
    assert isinstance(json.loads(result.stdout)["results"], list)
    assert "'mcp' package" in result.stderr


@pytest.mark.parametrize("argv", [["skill"], ["ls", "--json"]])
def test_closed_pipe_is_no_error(argv, tmp_path):
    reader, writer = os.pipe()
    os.close(reader)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "mcp_docs.cli", *argv],
            stdout=writer,
            stderr=subprocess.PIPE,
            check=False,
            text=True,
            env={**os.environ, "VECTOR_SHARED_DATA_DIR": str(tmp_path)},
        )
    finally:
        os.close(writer)
    assert (result.returncode, result.stderr) == (0, "")


# A blank value would stand for the current directory, or for no filter at all.
BLANK = [
    *("root add", "root scan", "root rm", "root rm --delete-documents --apply"),
    *("add", "show", "rm", "tag x", "index", "ls --root", "ls --status", "ls -T"),
]
USAGE_ERRORS = [
    ["--quiet"],
    ["search"],
    ["grep", "x", "--name-only", "--content-only"],
    ["x", "-n", "0"],
    ["x", "--no-ch"],
    ["ls", "--stat", "active"],
    ["show"],
    ["show", "x", "--hash", "y"],
    ["show", "x", "--chunks", "--page", "1"],
    ["show", "x", "--out", "page.png"],
    ["show", "x", "y", "--page", "1", "--out", "page.png"],
    ["show", "x", "--page", "0"],
    ["show", "x", "--full"],
    ["show", "x", "--chunk-offset", "3"],
    ["show", "x", "--chunks", "--chunk-offset", "-1"],
    ["show", "x", "--chunks", "--chunk-limit", "0"],
    ["add"],
    ["rm"],
    ["tag", "x"],
    ["tag", "x", "a", "--clear"],
    *([*command.split(), blank] for command in BLANK for blank in ("", " ")),
    ["--json=false", "help", "show"],
    ["--collection", "--quiet", "help", "show"],
    ["root", "scan"],
    ["root", "show", "."],
    ["root", "scan", ".", "--all"],
    ["index", "id", "--force"],
    ["index", "id", "--all"],
    ["show", "x", "--from", "-1"],
    ["show", "x", "--from", "0", "--chunks"],
    ["index"],
    ["search", "--similar", " "],
    ["--similar", "id", "query"],
    ["--similar", "id", "--image", "photo.png"],
    ["--similar", "id", "-T", "pdf"],
    ["--similar", "id", "-t", "a"],
    ["--similar", "id", "--modality", "visual"],
    ["search", " "],
    ["search", "x", "--type", "invalid"],
    ["ls", "--status", "invalid"],
]


@pytest.mark.parametrize("argv", USAGE_ERRORS)
def test_usage(capsys, argv):
    code, out, err = run(capsys, *argv)
    assert code == 2 and not out and err
    code, payload, err = run_json(capsys, *argv)
    assert code == 2 and not err
    assert payload["error"]["code"] in {"invalid_input", "validation_failed"}
    assert payload["error"]["message"]


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        ("help", "docs"),
        ("help show", "docs show"),
        ("help root scan", "docs root scan"),
        ("help list", "docs ls"),
        ("--json help show", "docs show"),
        ("-qv --collection scan help --no-color root --json list", "docs root ls"),
    ],
)
def test_help_topics(capsys, argv, command):
    code, out, err = run(capsys, *argv.split())
    assert code == 0 and not err and out.startswith(f"usage: {command} [-h]")


@pytest.mark.parametrize(
    ("argv", "query"),
    [
        ("help desk", "help desk"),
        ("help root cause", "help root cause"),
        ("help show scan", "help show scan"),
        ("-n 3 help", "help"),
        ("search help", "help"),
        ("-- help", "help"),
        ("desk help", "desk help"),
    ],
)
def test_help_can_be_searched_for(monkeypatch, capsys, argv, query):
    op = AsyncMock(return_value=EMPTY)
    monkeypatch.setattr(search, "search_documents", op)
    assert run(capsys, *argv.split())[0] == 0
    assert op.await_args.kwargs["query"] == query


def test_no_arguments_print_short_usage(capsys):
    code, out, err = run(capsys)
    assert code == 2 and not out and err.startswith("usage: docs")


def test_interleaved_search_flags(monkeypatch, capsys):
    op = AsyncMock(return_value=EMPTY)
    monkeypatch.setattr(search, "search_documents", op)
    argv = "--json tax -n 3 return -T pdf -t a --no-chunks --tag b --full".split()
    assert run(capsys, *argv)[0] == 0
    op.assert_awaited_once_with(
        query="tax return",
        limit=3,
        doc_type="pdf",
        tags=["a", "b"],
        include_chunks=False,
        modality="text",
        image_path=None,
        similar_to=None,
        include_full_content=True,
    )
    assert run(capsys, "--", "status", "--literal")[0] == 0
    assert op.await_args.kwargs["query"] == "status --literal"
    rows = [{"path": "a"}, {"path": "a"}, {"path": "b"}]
    grep = AsyncMock(return_value=make_list_envelope(rows))
    monkeypatch.setattr(search, "keyword_search", grep)
    assert run(capsys, "grep", "annual", "--files", "report", "--name-only") == (0, "a\nb\n", "")
    grep.assert_awaited_once_with(
        keyword="annual report",
        limit=20,
        doc_type=None,
        search_filename=True,
        search_content=False,
        include_full_content=False,
    )


def test_globals_at_all_levels(monkeypatch, capsys):
    monkeypatch.setenv("VECTOR_COLLECTION_NAME", "env")
    configure = MagicMock()
    monkeypatch.setattr(cli, "_configure_logging", configure)

    async def capture():
        return {"collection": settings.collection_name}

    monkeypatch.setattr(roots, "list_document_roots", capture)
    argv = "-v --collection before root -v --json ls -vv -q --no-color --collection after".split()
    code, out, err = run(capsys, *argv)
    assert code == 0 and not err and json.loads(out) == {"collection": "after"}
    configure.assert_called_once_with(4, True)
    assert settings.collection_name == "env"


@pytest.mark.parametrize(
    ("command", "operation"),
    [
        ("--similar id -n 3 --files", "search.search_documents"),
        ("ls", "documents.list_documents"),
        ("list -t a -T pdf", "documents.list_documents"),
        ("show id", "documents.get_document"),
        ("show --hash abc --chunks", "documents.get_document"),
        ("tag id a b", "documents.update_document_tags"),
        ("rm id", "documents.delete_document"),
        ("root", "roots.list_document_roots"),
        ("root ls", "roots.list_document_roots"),
        ("root list", "roots.list_document_roots"),
        ("root rm path --delete-documents", "roots.remove_document_root"),
        ("root scan --all --no-wait", "roots.scan_all_roots"),
        ("index id", "indexing.index_document"),
        ("index --all --force", "indexing.index_all_documents"),
        ("status", "indexing.get_status"),
    ],
)
def test_dispatch(monkeypatch, capsys, command, operation):
    op = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(f"mcp_docs.ops.{operation}", op)
    assert run_json(capsys, *command.split()) == (0, {"ok": True}, "")
    op.assert_awaited_once()


def test_unknown_commands_start_a_search(monkeypatch, capsys):
    op = AsyncMock(return_value=EMPTY)
    monkeypatch.setattr(search, "search_documents", op)
    for name in ("doc", "similar", "chunks", "fs", "queue", "gloss", "hash"):
        assert run(capsys, name, "ls")[0] == 0
        assert op.await_args.kwargs["query"] == f"{name} ls"


def test_mistyped_command_is_pointed_out(monkeypatch, capsys):
    monkeypatch.setattr(search, "search_documents", AsyncMock(return_value=EMPTY))
    assert "did you mean 'docs status'?" in run(capsys, "statsu")[2]
    assert "did you mean 'docs grep'?" in run_json(capsys, "gerp", "invoice")[2]
    for argv in (["statsu", "-q"], ["search", "statsu"], ["--", "statsu"], ["invoice"]):
        assert "did you mean" not in run(capsys, *argv)[2]


@pytest.mark.parametrize(
    "argv", [["--similar", "id"], ["--similar=id"], ["search", "--similar", "id"]]
)
def test_similar_routing(monkeypatch, capsys, argv):
    op = AsyncMock(return_value=EMPTY)
    monkeypatch.setattr(search, "find_similar_documents", op)
    assert run_json(capsys, *argv, "-n", "3") == (0, EMPTY, "")
    op.assert_awaited_once()
    assert op.await_args.args == ("id",) and op.await_args.kwargs["limit"] == 3


@pytest.mark.parametrize(
    ("failure", "exit_code", "error_code"),
    [
        (RuntimeError("offline"), 1, "internal_error"),
        (EmbeddingUnavailableError("http://embed", 0.0, "offline"), 1, "embedding_service_error"),
        (KeyboardInterrupt(), 130, None),
    ],
)
def test_failure_and_cleanup(monkeypatch, capsys, failure, exit_code, error_code):
    async def fail(**kwargs):
        print("backend diagnostic")
        raise failure

    monkeypatch.setattr(search, "search_documents", fail)
    cleanup = AsyncMock()
    monkeypatch.setattr(singletons, "cleanup_async_resources", cleanup)
    code, out, err = run(capsys, "query", "--json")
    assert code == exit_code and err == "backend diagnostic\n"
    if error_code:
        assert json.loads(out) == {"error": {"code": error_code, "message": "offline"}}
        assert run(capsys, "query") == (1, "", "backend diagnostic\nError: offline\n")
    else:
        assert not out
    cleanup.assert_awaited()


def test_error_response_and_cleanup_failure(monkeypatch, capsys):
    op = AsyncMock(return_value={"error_code": "not_found", "message": "missing"})
    monkeypatch.setattr(search, "search_documents", op)
    error = {"error": {"code": "not_found", "message": "missing"}}
    assert run_json(capsys, "test") == (1, error, "")
    assert run(capsys, "test") == (1, "", "Error: missing\n")
    op.return_value = make_list_envelope([{"path": "file"}])
    monkeypatch.setattr(
        singletons, "cleanup_async_resources", AsyncMock(side_effect=OSError("close"))
    )
    assert run_json(capsys, "test")[1]["error"]["message"] == "close"


def test_wrong_configuration_is_a_usage_error(tmp_path):
    config = tmp_path / "config.toml"
    script = "import sys; from mcp_docs import cli; sys.exit(cli.main(['ls', '--json']))"
    for text, expected in (("not toml", "Invalid TOML"), ("visual_dpi = 9999", "visual_dpi")):
        config.write_text(text)
        result = python(script, env={**os.environ, "DOCS_CONFIG": str(config)})
        error = json.loads(result.stdout)["error"]
        assert result.returncode == 2 and error["code"] == "config_error"
        assert expected in error["message"] and "9999" not in error["message"]


def test_keyword_fallback_notice(monkeypatch, capsys):
    result = make_list_envelope([{"path": "report"}], notes=["Searched by keyword only."])
    monkeypatch.setattr(search, "search_documents", AsyncMock(return_value=result))
    assert run(capsys, "search", "report", "--files") == (
        0,
        "report\n",
        "docs: Searched by keyword only.\n",
    )
    assert run(capsys, "search", "report", "--files", "-q") == (0, "report\n", "")
    assert run_json(capsys, "search", "report") == (0, result, "")


def test_empty_and_truncated_lists_say_so(monkeypatch, capsys, isolated, tmp_path):
    assert run(capsys, "ls") == (0, "", "docs: no results\n")
    assert run(capsys, "ls", "-q") == (0, "", "")
    assert run_json(capsys, "ls") == (0, EMPTY, "")
    monkeypatch.setattr(search, "keyword_search", AsyncMock(return_value=EMPTY))
    assert run(capsys, "grep", "nothing") == (0, "", "docs: no results\n")
    assert run(capsys, "root") == (0, "", "docs: no results\n")

    paths = [tmp_path / f"{name}.txt" for name in "abc"]
    for path in paths:
        path.write_text(path.name)
        isolated.register(path)
    code, out, err = run(capsys, "ls", "--files")
    assert (code, sorted(out.split()), err) == (0, [str(path) for path in paths], "")
    code, out, err = run(capsys, "ls", "-n", "2", "--files")
    assert len(out.split()) == 2 and "only the first 2 documents" in err
    assert run_json(capsys, "ls", "-n", "2")[1]["truncated"] is True
    assert run_json(capsys, "ls", "-n", "3")[1]["truncated"] is False


def test_deleted_documents_are_listed_on_request(monkeypatch, capsys, isolated, tmp_path):
    documents = []
    for name in ("gone.txt", "here.txt"):
        path = tmp_path / name
        path.write_text(name)
        documents.append(isolated.register(path))
    assert isolated.mark_deleted(documents[0])
    assert run(capsys, "ls", "--files") == (0, documents[1].path + "\n", "")
    assert run(capsys, "ls", "--files", "--status", "deleted")[1] == documents[0].path + "\n"
    monkeypatch.setattr(indexing, "get_embedding_status", AsyncMock(return_value={}))
    status = run_json(capsys, "status")[1]
    assert (status["documents"], status["deleted_documents"]) == (1, 1)
    assert status["queue"] == {"queued": 1}


def test_excerpts_tell_how_to_read_on(monkeypatch, capsys):
    result = make_list_envelope([{"path": "a", "char_start": 5, "truncated": True}])
    monkeypatch.setattr(search, "keyword_search", AsyncMock(return_value=result))
    assert "--from" in run(capsys, "grep", "x")[2]
    assert run(capsys, "grep", "x", "--files")[2] == ""
    read = AsyncMock(return_value={"content": "text", "notes": ["continue with --from 9"]})
    monkeypatch.setattr(documents, "get_document", read)
    assert run(capsys, "show", "a", "--from", "5") == (
        0,
        "content: text\n",
        "docs: continue with --from 9\n",
    )
    assert read.await_args.kwargs["start_char"] == 5


def test_root_filter_takes_a_relative_path(monkeypatch, capsys, isolated, tmp_path):
    for name in ("in", "out"):
        path = tmp_path / name / "report.txt"
        path.parent.mkdir()
        path.write_text(name)
        isolated.register(path, document_root=str(path.parent))
    monkeypatch.chdir(tmp_path)
    assert run(capsys, "ls", "--root", "in", "--files") == (0, f"{tmp_path}/in/report.txt\n", "")


def test_no_wait_and_status_use_persisted_state(monkeypatch, capsys, tmp_path):
    start = AsyncMock(side_effect=AssertionError("unexpected worker"))
    monkeypatch.setattr(DocumentProcessor, "start", start)
    path = tmp_path / "test.txt"
    path.write_text("test")
    code, added, err = run_json(capsys, "add", str(path), "--no-wait")
    assert code == 0 and not err and added["extraction_status"] == "queued"
    rows = run_json(capsys, "ls", "--extraction-status", "queued")[1]["results"]
    assert [row["id"] for row in rows] == [added["id"]]
    monkeypatch.setattr(
        indexing, "get_embedding_status", AsyncMock(return_value={"embedding_dim": 8})
    )
    assert run_json(capsys, "status")[1] == {
        "documents": 1,
        "deleted_documents": 0,
        "queue": {"queued": 1},
        "embedding": {"embedding_dim": 8},
        "visuals": {"documents": 0, "pages": 0},
        "unindexed": {"count": 0, "ids": []},
    }
    start.assert_not_awaited()


@pytest.mark.parametrize("command", ["add", "root add", "root scan"])
def test_process_only_this_invocations_submissions(
    monkeypatch, capsys, isolated, indexer, tmp_path, command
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
    recovery = AsyncMock(side_effect=AssertionError("must not recover"))
    monkeypatch.setattr(DocumentProcessor, "recover", recovery)
    if command == "root scan":
        store.add_root(str(root))
    target = path if command == "add" else root
    code, out, err = run_json(capsys, *command.split(), str(target))
    assert code == 0, err
    assert "Processing" in err and out
    new = store.get_by_path(str(path))
    assert new.extraction_status == ExtractionStatus.INDEXED
    indexer.index_document.assert_awaited_once()
    assert indexer.index_document.await_args.args == (new.id, "fresh report")
    recovery.assert_not_awaited()
    assert all(store.read(key).extraction_status == state for key, state in original.items())
    if command == "add":
        assert out["extraction_status"] == "indexed"
        code, out, _ = run_json(capsys, "add", str(path))
        assert code == 0 and out["already_registered"] is True
        assert indexer.index_document.await_count == 1


def test_scan_no_wait_persists_new_and_modified_documents(
    monkeypatch, isolated, indexer, tmp_path, capsys
):
    root = tmp_path / "reports"
    root.mkdir()
    path = root / "report.txt"
    path.write_text("first")
    start = AsyncMock(side_effect=AssertionError("unexpected worker"))
    monkeypatch.setattr(DocumentProcessor, "start", start)
    assert run(capsys, "root", "add", str(root), "--no-wait")[0] == 0
    doc = isolated.get_by_path(str(path))
    assert doc.extraction_status == ExtractionStatus.QUEUED
    isolated.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
    path.write_text("modified")
    code, scan, _ = run_json(capsys, "root", "scan", "--all", "--no-wait")
    assert code == 0 and scan["results"][0]["files_modified"] == 1
    modified = isolated.read(doc.id)
    assert modified.extraction_status == ExtractionStatus.QUEUED
    assert modified.size_bytes == len("modified")
    start.assert_not_awaited()


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_legacy_entrypoint_cold(flag):
    result = subprocess.run(
        [sys.executable, "-m", "mcp_docs", flag], text=True, capture_output=True, check=True
    )
    assert "mcp-docs" in result.stdout and not result.stderr


class TestAddAgain:
    """Adding a registered file again must do what is still to do, or say what failed."""

    def test_failed_extraction_is_retried(self, isolated, indexer, tmp_path, capsys):
        path = tmp_path / "report.docx"
        path.write_bytes(b"not a document")
        code, out, _ = run_json(capsys, "add", str(path))
        assert code == 1 and out["error"]["code"] == "processing_failed"
        document = isolated.get_by_path(str(path))
        assert document.extraction_status == ExtractionStatus.FAILED
        # The same file fails again, loudly.
        assert run_json(capsys, "add", str(path))[0] == 1

        code, out, _ = run_json(capsys, "index", str(path))
        message = out["error"]["message"]
        assert code == 1 and message.startswith(
            f"Extraction failed: {document.extraction_error.rstrip('.')}."
        )
        assert f"docs add {path}" in message and "Wait for" not in message

    @pytest.mark.parametrize("status", ["queued", "processing", "extracted", "failed", "cancelled"])
    def test_unindexed_document_is_processed(self, isolated, indexer, tmp_path, capsys, status):
        path = tmp_path / "report.txt"
        path.write_text("report")
        document = isolated.register(path)
        isolated.update(document.id, extraction_status=ExtractionStatus(status))
        code, out, _ = run_json(capsys, "add", str(path))
        assert (code, out["id"], out["extraction_status"]) == (0, str(document.id), "indexed")

    def test_changed_file_keeps_its_document(self, isolated, indexer, tmp_path, capsys):
        path = tmp_path / "report.txt"
        path.write_text("first")
        first = run_json(capsys, "add", str(path), "-t", "finance")[1]
        path.write_text("second version")
        second = run_json(capsys, "add", str(path))[1]
        assert (second["id"], second["tags"]) == (first["id"], ["finance"])
        assert second["content_hash"] != first["content_hash"]
        assert second["size_bytes"] == len("second version")
        assert isolated.count() == 1
        assert indexer.index_document.await_args.args[1] == "second version"

    def test_file_that_takes_over_another_documents_content(
        self, isolated, indexer, tmp_path, capsys
    ):
        latest, december = tmp_path / "latest.txt", tmp_path / "december.txt"
        latest.write_text("november")
        december.write_text("december")
        former = isolated.read(UUID(run_json(capsys, "add", str(latest))[1]["id"]))
        other = run_json(capsys, "add", str(december))[1]["id"]

        latest.write_text("december")
        code, out, _ = run_json(capsys, "add", str(latest))
        assert (code, out["id"], out["path"]) == (0, other, str(latest))
        indexer.delete_document_index.assert_awaited_once_with(former.id)
        assert isolated.read(former.id).status == DocumentStatus.DELETED
        assert run_json(capsys, "show", str(latest))[1]["id"] == other
        # It returns with its content.
        latest.write_text("november")
        out = run_json(capsys, "add", str(latest))[1]
        assert (out["id"], out["status"], out["extraction_status"]) == (
            str(former.id),
            "active",
            "indexed",
        )
        assert run_json(capsys, "show", str(latest))[1]["id"] == out["id"]

    @pytest.mark.parametrize("failure", [None, "index offline"])
    def test_file_that_gets_former_content_while_it_waits(
        self, monkeypatch, isolated, indexer, tmp_path, capsys, failure
    ):
        """The answer is about the document that the file has in the end."""
        former, path = tmp_path / "former.txt", tmp_path / "report.txt"
        former.write_text("former")
        document = isolated.register(former)
        isolated.update(document.id, status=DocumentStatus.DELETED)
        path.write_text("report")
        start = DocumentProcessor.start

        async def change_first(processor):
            former.rename(path)
            await start(processor)

        monkeypatch.setattr(DocumentProcessor, "start", change_first)
        if failure:
            indexer.index_document.side_effect = RuntimeError(failure)
        code, out, _ = run_json(capsys, "add", str(path))
        current = isolated.get_by_path(str(path))
        assert (current.id, current.status) == (document.id, "active")
        if failure:
            assert code == 1 and out["error"] == {"code": "processing_failed", "message": failure}
        else:
            assert (code, out["id"], out["extraction_status"]) == (0, str(current.id), "indexed")

    def test_failure_with_another_file_is_reported(self, isolated, indexer, tmp_path, capsys):
        """It has changed since its content was copied, which makes it part of the work."""
        report, backup = tmp_path / "report.txt", tmp_path / "backup.txt"
        for path in (report, backup):
            path.write_text(path.name)
            assert run_json(capsys, "add", str(path))[0] == 0
        backup.write_text(report.read_text())
        report.write_text("changed")

        async def index(document_id, text, **kwargs):
            if text == "changed":
                raise RuntimeError("index offline")

        indexer.index_document.side_effect = index
        code, out, _ = run_json(capsys, "add", str(backup), str(tmp_path / "missing.txt"))
        done, missing, other = out["results"]
        assert code == 1 and (done["path"], done["extraction_status"]) == (str(backup), "indexed")
        assert missing["error"]["code"] == "file_not_found"
        assert other == {
            "target": str(report),
            "error": {"code": "processing_failed", "message": "index offline"},
        }

    def test_restored_file_is_indexed_again(self, isolated, indexer, tmp_path, capsys):
        path = tmp_path / "report.txt"
        path.write_text("report")
        document = run_json(capsys, "add", str(path))[1]
        # A scan that missed the file has removed it from the index.
        isolated.update(isolated.get_by_path(str(path)).id, status=DocumentStatus.DELETED)
        restored = run_json(capsys, "add", str(path))[1]
        assert (restored["id"], restored["status"]) == (document["id"], "active")
        assert indexer.index_document.await_count == 2


def test_indexing_failure_preserves_extracted_document(isolated, indexer, tmp_path, capsys):
    path = tmp_path / "invoice.txt"
    path.write_text("invoice")
    index = indexer.index_document.side_effect
    indexer.index_document.side_effect = RuntimeError("index offline")
    code, out, _ = run_json(capsys, "add", str(path))
    assert code == 1 and "index offline" in out["error"]["message"]
    doc = isolated.get_by_path(str(path))
    assert doc.extraction_status == ExtractionStatus.EXTRACTED
    assert doc.extraction_error == "index offline"
    indexer.index_document.side_effect = index
    assert run(capsys, "add", str(path))[0] == 0
    doc = isolated.read(doc.id)
    assert (doc.extraction_status, doc.extraction_error) == ("indexed", None)


def test_passive_processor_never_allocates_executor(monkeypatch, tmp_path, capsys):
    pool = MagicMock()
    monkeypatch.setattr("mcp_docs.processing.queue.ThreadPoolExecutor", pool)
    path = tmp_path / "queued.txt"
    path.write_text("deferred")
    code, out, _ = run_json(capsys, "add", str(path), "--no-wait")
    assert code == 0
    assert run(capsys, "show", out["id"])[0] == 0
    pool.assert_not_called()


class TestTargets:
    """Documents are named by ID or path, and most commands take several."""

    @pytest.fixture
    def files(self, isolated, tmp_path):
        paths = [tmp_path / f"{name}.txt" for name in ("one", "two")]
        for path in paths:
            path.write_text(path.name)
        return paths

    def test_paths_name_documents(self, monkeypatch, isolated, indexer, files, tmp_path, capsys):
        document = isolated.register(files[0])
        isolated.update(document.id, extraction_status=ExtractionStatus.INDEXED)
        monkeypatch.chdir(tmp_path)
        link = tmp_path / "link"
        link.symlink_to(tmp_path)
        by_id = run_json(capsys, "show", str(document.id))
        for target in ("one.txt", "./link/one.txt", str(files[0])):
            assert run_json(capsys, "show", target) == by_id
        assert run_json(capsys, "tag", "one.txt", "a")[1]["tags"] == ["a"]
        assert run_json(capsys, "index", "one.txt")[1]["document_id"] == str(document.id)
        assert run_json(capsys, "rm", "one.txt")[1]["deleted_id"] == str(document.id)
        assert isolated.count() == 0

    def test_unknown_target(self, capsys):
        for command in ("show", "rm", "index"):
            code, out, _ = run_json(capsys, command, "missing.pdf")
            assert code == 1 and out["error"]["code"] == "not_found"
            assert "missing.pdf" in out["error"]["message"]

    def test_several_targets(self, isolated, indexer, files, capsys):
        first, second = map(str, files)
        code, added, _ = run_json(capsys, "add", first, second, "-t", "a")
        assert code == 0 and not added["truncated"]
        assert [row["path"] for row in added["results"]] == [first, second]
        assert {row["extraction_status"] for row in added["results"]} == {"indexed"}
        shown = run_json(capsys, "show", first, second)[1]["results"]
        assert [row["id"] for row in shown] == [row["id"] for row in added["results"]]

        code, indexed, _ = run_json(capsys, "index", first, "missing", second)
        assert code == 1 and indexed["results"][1]["error"]["code"] == "not_found"
        assert [row.get("document_id") for row in indexed["results"]] == [
            added["results"][0]["id"],
            None,
            added["results"][1]["id"],
        ]

        # One failure does not keep the command from the rest, and is reported.
        code, removed, _ = run_json(capsys, "rm", first, "missing", second)
        assert code == 1 and isolated.count() == 0
        assert [row.get("deleted_path") for row in removed["results"]] == [first, None, second]
        assert removed["results"][1]["target"] == "missing"
        assert removed["results"][1]["error"]["code"] == "not_found"

    def test_several_files_with_a_broken_one(self, isolated, indexer, files, tmp_path, capsys):
        broken = tmp_path / "broken.docx"
        broken.write_bytes(b"not a document")
        argv = ("add", str(files[0]), str(broken), str(tmp_path / "absent.txt"))
        code, out, _ = run_json(capsys, *argv)
        good, failed, absent = out["results"]
        assert code == 1 and good["extraction_status"] == "indexed"
        assert failed["target"] == str(broken)
        assert failed["error"]["code"] == "processing_failed"
        assert absent["error"]["code"] == "file_not_found"
        code, out, err = run(capsys, *argv)
        assert code == 1 and str(files[0]) in out and "broken" not in out
        assert f"Error: {broken}: " in err and "absent.txt" in err

    def test_what_stays_in_the_index_stays_registered(self, isolated, indexer, files, capsys):
        for path in files:
            isolated.register(path)
        removal = [IndexDeletionError("index offline"), None]
        indexer.delete_document_index.side_effect = removal
        code, out, _ = run_json(capsys, "rm", *map(str, files))
        kept, removed = out["results"]
        assert code == 1 and removed["success"] is True
        assert kept["error"]["code"] == "qdrant_error"
        assert "index offline" in kept["error"]["message"]
        assert isolated.count() == 1 and isolated.get_by_path(str(files[0]))
        indexer.delete_document_index.side_effect = None
        assert run_json(capsys, "rm", str(files[0]))[0] == 0 and isolated.count() == 0

    def test_an_exception_is_one_targets_failure(
        self, monkeypatch, isolated, indexer, files, capsys
    ):
        for path in files:
            isolated.register(path)
        delete = documents.delete_document
        outcomes = [RuntimeError("busy"), None]

        async def flaky(target):
            if outcome := outcomes.pop(0):
                raise outcome
            return await delete(target)

        monkeypatch.setattr(documents, "delete_document", flaky)
        code, out, _ = run_json(capsys, "rm", *map(str, files))
        assert code == 1 and out["results"][0]["error"]["message"] == "busy"
        assert out["results"][1]["success"] is True


class TestTags:
    def test_added_to_a_registered_file(self, isolated, indexer, tmp_path, capsys):
        path = tmp_path / "report.txt"
        path.write_text("report")
        # Once while it waits to be processed, and then when it is indexed.
        isolated.register(path, tags=["keep"])
        for tag, synced in (("one", 0), ("Two", 1), ("two", 2)):
            code, out, _ = run_json(capsys, "add", str(path), "-t", tag)
            assert code == 0 and tag.lower() in out["tags"]
            assert indexer.update_document_tags_in_index.await_count == synced
        assert sorted(isolated.get_by_path(str(path)).tags) == ["keep", "one", "two"]

    @pytest.mark.parametrize("command", ["add", "tag"])
    def test_retry_after_tag_sync_failure(self, isolated, indexer, tmp_path, capsys, command):
        path = tmp_path / "report.txt"
        path.write_text("report")
        doc = isolated.register(path, tags=["old"])
        isolated.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
        sync = indexer.update_document_tags_in_index
        sync.side_effect = [ConnectionResetError("offline"), None]
        argv = [command, str(path), *(["-t"] if command == "add" else []), "new"]
        code, out, _ = run_json(capsys, *argv)
        assert code == 1 and out["error"]["code"] == "incomplete"
        assert "offline" in out["error"]["message"]
        expected = ["new", "old"] if command == "add" else ["new"]
        assert isolated.read(doc.id).tags == expected
        assert run_json(capsys, *argv)[0] == 0
        assert sync.await_count == 2 and sync.await_args.args[0].tags == expected
        indexer.index_document.assert_not_awaited()

    def test_no_tags_do_not_erase_tags(self, isolated, indexer, tmp_path, capsys):
        path = tmp_path / "report.txt"
        path.write_text("report")
        document = isolated.register(path, tags=["keep"])
        code, out, err = run(capsys, "tag", str(document.id))
        assert code == 2 and not out and "--clear" in err
        assert isolated.read(document.id).tags == ["keep"]
        assert run_json(capsys, "tag", str(document.id), "--clear")[1]["tags"] == []
        assert isolated.read(document.id).tags == []

    def test_limits(self, monkeypatch, isolated, indexer, tmp_path, capsys):
        path = tmp_path / "report.txt"
        path.write_text("report")
        document = isolated.register(path, tags=["keep"])
        monkeypatch.setattr(settings, "max_tags_per_document", 2)
        monkeypatch.setattr(settings, "max_tag_length", 5)
        for tags, limit in ((["a", "b", "c"], "limit of 2"), (["toolong"], "limit of 5")):
            for argv in (["tag", str(document.id), *tags], ["add", str(path), "-t", tags[-1]]):
                code, out, _ = run_json(capsys, *argv)
                if argv[0] == "add" and tags[-1] == "c":
                    continue  # A single short tag is fine.
                assert code == 2 and out["error"]["code"] == "validation_failed"
                assert limit in out["error"]["message"]
        assert isolated.read(document.id).tags == ["c", "keep"]
        # Adding one too many leaves the document as it is.
        code, out, _ = run_json(capsys, "add", str(path), "-t", "d")
        assert code == 1 and "limit of 2" in out["error"]["message"]
        assert isolated.read(document.id).tags == ["c", "keep"]
        # Duplicates count once.
        assert run_json(capsys, "tag", str(document.id), "a", "A", "b")[1]["tags"] == ["a", "b"]


class TestRemoveRoot:
    @pytest.fixture
    def root(self, isolated, tmp_path):
        root = tmp_path / "reports"
        root.mkdir()
        for name in "ab":
            path = root / f"{name}.txt"
            path.write_text(name)
            isolated.register(path, document_root=str(root))
        isolated.add_root(str(root))
        return str(root)

    def test_documents_are_only_removed_with_apply(self, isolated, indexer, root, capsys):
        code, out, err = run_json(capsys, "root", "rm", root, "--delete-documents")
        assert code == 0 and not err
        assert out["dry_run"] is True and out["affected_count"] == 2 and not out["truncated"]
        assert {row["path"] for row in out["affected_documents"]} == {
            f"{root}/a.txt",
            f"{root}/b.txt",
        }
        code, out, err = run(capsys, "root", "rm", root, "--delete-documents")
        assert "a.txt" in out and "--apply" in err
        assert isolated.count() == 2 and isolated.get_root(root)
        indexer.delete_document_index.assert_not_awaited()

        code, out, _ = run_json(capsys, "root", "rm", root, "--delete-documents", "--apply")
        assert code == 0 and out["documents_deleted"] == 2
        assert isolated.count() == 0 and isolated.get_root(root) is None
        assert Path(root, "a.txt").exists()

    def test_what_stays_in_the_index_stays_registered(self, isolated, indexer, root, capsys):
        argv = ("root", "rm", root, "--delete-documents", "--apply")
        removal = [None, IndexDeletionError("index offline")]
        indexer.delete_document_index.side_effect = removal
        code, out, _ = run_json(capsys, *argv)
        assert code == 1 and out["error"]["code"] == "qdrant_error"
        assert "index offline" in out["error"]["message"]
        assert out["error"]["details"]["documents_deleted"] == 1
        assert isolated.count() == 1 and isolated.get_root(root)
        indexer.delete_document_index.side_effect = None
        assert run_json(capsys, *argv)[1]["documents_deleted"] == 1
        assert isolated.count() == 0 and isolated.get_root(root) is None

    @pytest.mark.parametrize("blank", ["", " "])
    async def test_blank_path_is_not_the_current_directory(
        self, monkeypatch, isolated, indexer, root, capsys, blank
    ):
        monkeypatch.chdir(root)
        for refused in (
            await roots.add_document_root(blank),
            await roots.scan_document_root(blank),
            await roots.remove_document_root(blank, delete_documents=True, apply=True),
        ):
            assert refused["error_code"] == "invalid_input"
        assert isolated.count() == 2 and isolated.get_root(root)

    def test_preview_is_bounded(self, monkeypatch, isolated, indexer, root, capsys):
        monkeypatch.setattr(roots, "PREVIEW_LIMIT", 1)
        out = run_json(capsys, "root", "rm", root, "--delete-documents")[1]
        assert (len(out["affected_documents"]), out["affected_count"]) == (1, 2)
        assert out["truncated"] is True

    def test_root_alone_needs_no_apply(self, isolated, indexer, root, capsys):
        assert run_json(capsys, "root", "rm", root)[1]["success"] is True
        assert isolated.get_root(root) is None and isolated.count() == 2


@pytest.mark.parametrize("suffix", [[], ["--json"]])
def test_skill_path_sanitizes_surrogates(monkeypatch, capsys, suffix):
    monkeypatch.setattr(cli, "read_skill", lambda: ("text", "caf\u00e9\udcff"))
    code, out, err = run(capsys, "skill", "--path", *suffix)
    assert code == 0 and not err and "caf\u00e9\ufffd" in out
    assert (json.loads(out) if suffix else out.strip()) == "caf\u00e9\ufffd"


@pytest.mark.parametrize(
    ("command", "operation", "result"),
    [
        ("index --all", "indexing.index_all_documents", {"indexed": 1, "errors": ["it failed"]}),
        ("index x --visuals", "indexing.index_document_visuals", {"errors": ["it failed"]}),
        (
            "index --all",
            "indexing.index_all_documents",
            {"indexed": 1, "errors": None, "visuals": {"errors": ["it failed"]}},
        ),
        ("root scan x", "roots.scan_document_root", {"errors": ["it failed"], "complete": False}),
        (
            "root scan --all",
            "roots.scan_all_roots",
            make_list_envelope([{"errors": []}, {"errors": ["it failed"]}]),
        ),
        ("root add x", "roots.add_document_root", {"id": "x", "scan_error": "it failed"}),
        ("root add x", "roots.add_document_root", {"scan_result": {"errors": ["it failed"]}}),
    ],
)
def test_incomplete_results_are_errors(monkeypatch, capsys, command, operation, result):
    monkeypatch.setattr(f"mcp_docs.ops.{operation}", AsyncMock(return_value=result))
    code, out, err = run_json(capsys, *command.split())
    error = {"code": "incomplete", "message": "it failed", "details": result}
    assert (code, out, err) == (1, {"error": error}, "")
    assert run(capsys, *command.split()) == (1, "", "Error: it failed\n")


def test_scan_processes_the_rest_of_a_root(monkeypatch, isolated, indexer, tmp_path, capsys):
    """Neither a file that cannot be read nor one that cannot be extracted is in its way."""
    root = tmp_path / "reports"
    root.mkdir()
    (root / "good.txt").write_text("good")
    (root / "broken.docx").write_bytes(b"not a document")
    (root / "secret.txt").write_text("secret")
    isolated.add_root(str(root))

    def refuse(path):
        if path.name == "secret.txt":
            raise PermissionError(13, "Permission denied")
        return compute_file_hash(path)

    monkeypatch.setattr("mcp_docs.scanning.scanner.compute_file_hash", refuse)
    code, out, _ = run_json(capsys, "root", "scan", str(root))
    assert code == 1 and out["error"]["code"] == "incomplete"
    details = out["error"]["details"]
    assert details["complete"] is False
    assert details["files_new"] == 2 and len(details["errors"]) == 1
    (broken,) = details["processing_errors"]
    assert str(root / "broken.docx") in broken and str(root / "secret.txt") in details["errors"][0]
    assert out["error"]["message"] == f"{details['errors'][0]}\n{broken}"
    assert isolated.get_by_path(str(root / "good.txt")).extraction_status == "indexed"


def test_long_lists_of_failures_are_cut():
    result = {"errors": [f"error {number}" for number in range(25)]}
    error = check_complete(result, ["one more"])
    assert error["message"].splitlines() == [*result["errors"][:20], "and 6 more"]
    assert error["details"] == {**result, "processing_errors": ["one more"]}
    assert check_complete({"errors": None}) == {"errors": None}


def test_both_cleanup_phases_fail(monkeypatch, capsys):
    monkeypatch.setattr(search, "search_documents", AsyncMock(return_value=EMPTY))
    monkeypatch.setattr(
        singletons, "cleanup_async_resources", AsyncMock(side_effect=OSError("first"))
    )
    close = MagicMock(side_effect=OSError("second"))
    monkeypatch.setattr(singletons, "cleanup_sync_resources", close)
    assert run(capsys, "search", "query") == (1, "", "Error: first\n")
    close.assert_called_once()


@pytest.mark.parametrize(
    ("bundle", "value", "attr", "expected"),
    [
        ("-qn", "5", "limit", 5),
        ("-vn", "5", "limit", 5),
        ("-qt", "finance", "tags", ["finance"]),
        ("-qT", "pdf", "doc_type", "pdf"),
    ],
)
def test_query_bundles(bundle, value, attr, expected):
    args = cli.build_parser().parse_args(cli.route_argv([bundle, value, "foo"]))
    assert args.command == "search" and args.query == ["foo"]
    assert getattr(args, attr) == expected
    assert args.quiet if "q" in bundle else args.verbose_1 == 1


@pytest.mark.parametrize("image_args", [["--image", "photo.png"], ["--image=photo.png"]])
def test_image_search_routing(monkeypatch, capsys, image_args):
    op = AsyncMock(return_value=EMPTY)
    monkeypatch.setattr(search, "search_documents", op)
    assert run_json(capsys, *image_args) == (0, EMPTY, "")
    assert op.await_args.kwargs["image_path"] == "photo.png"
    assert op.await_args.kwargs["query"] == ""
    assert run(capsys, "search", "first", "--modality", "all", "second", *image_args)[0] == 0
    assert op.await_args.kwargs["query"] == "first second"
    assert op.await_args.kwargs["modality"] == "all"


def test_image_option_value_does_not_trigger_search_routing(capsys):
    args = ["--collection", "--image"]
    assert cli.route_argv(args) == args
    assert run(capsys, *args)[:2] == (2, "")


def test_visual_index(monkeypatch, capsys):
    op = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(indexing, "index_document_visuals", op)
    assert run(capsys, "index", "abc", "--visuals", "--force")[0] == 0
    assert op.await_args.args == ("abc",) and op.await_args.kwargs["force"] is True
    assert run(capsys, "index", "--all", "--visuals")[0] == 0
    assert op.await_args.args == (None,) and op.await_args.kwargs["force"] is False


class TestPageImage:
    @pytest.fixture(autouse=True)
    def page(self, monkeypatch):
        monkeypatch.setattr(documents, "get_document", AsyncMock(return_value={"id": "abc"}))
        page = {
            "document_id": "abc",
            "page_number": 2,
            "data_base64": "aGVsbG8=",
            "mime": "image/jpeg",
            "width": 12,
            "height": 8,
        }
        monkeypatch.setattr(documents, "get_document_page_image", AsyncMock(return_value=page))
        return page

    def test_saved_where_told(self, capsys, tmp_path):
        path = tmp_path / "page.png"
        code, out, err = run(capsys, "show", "abc", "--page", "2", "--out", str(path), "--json")
        assert code == 0 and not err and path.read_bytes() == b"hello"
        assert json.loads(out)["out"] == str(path) and json.loads(out)["bytes"] == 5
        assert "data_base64" not in out and "aGVsbG8=" not in out

    @pytest.mark.parametrize(("mime", "extension"), [("jpeg", "jpg"), ("png", "png")])
    def test_saved_in_the_cache_by_default(self, capsys, page, mime, extension):
        page["mime"] = f"image/{mime}"
        code, out, err = run(capsys, "show", "abc", "--page", "2")
        path = Path(os.environ["VECTOR_CACHE_DIR"], "docs-pages", f"abc-p2.{extension}")
        assert (code, err) == (0, "") and path.read_bytes() == b"hello"
        assert out == f"Page 2: image/{mime}, 12x8, 5 bytes -> {path}\n"

    def test_document_found_by_hash(self, capsys):
        code, out, _ = run_json(capsys, "show", "--hash", "sha", "--page", "2")
        assert code == 0 and Path(out["out"]).read_bytes() == b"hello"
        assert documents.get_document.await_args.kwargs["content_hash"] == "sha"
        documents.get_document_page_image.assert_awaited_with("abc", 2)
