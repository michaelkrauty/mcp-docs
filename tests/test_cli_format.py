"""Tests for CLI output formatting."""

import io
import json

from vector_core.cli_utils import make_list_envelope

from mcp_docs.cli_format import Printer, use_color


def test_json_preserves_payload_and_sanitizes_values(capsys) -> None:
    rows = [{"path": "a\udcff", "score": float("nan"), "nested": [float("inf")]}]
    Printer(json_output=True, files_only=True).result(make_list_envelope(rows))
    assert json.loads(capsys.readouterr().out) == {
        "results": [{"path": "a\ufffd", "score": None, "nested": [None]}],
        "truncated": False,
        "notes": [],
    }


def test_text_and_files(capsys) -> None:
    hits = [{"path": "a", "content": "first\nsecond"}, {"path": "a", "content": "other"}]
    Printer().result(make_list_envelope(hits))
    out = capsys.readouterr().out
    assert "path: a" in out and "first\n  second" in out
    Printer(files_only=True).result(make_list_envelope(hits))
    assert capsys.readouterr().out == "a\n"


def test_empty_and_notes(capsys) -> None:
    printer = Printer()
    printer.result(make_list_envelope([]))
    printer.result({})
    printer.note("one\ntwo")
    Printer(quiet=True).note("hidden")
    assert capsys.readouterr() == ("", "docs: one two\n")


def test_failed_items_go_to_stderr(capsys) -> None:
    failed = {"target": "x.pdf", "error": {"code": "not_found", "message": "missing"}}
    Printer().result(make_list_envelope([{"id": "a"}, failed]))
    assert capsys.readouterr() == ("id: a\n", "Error: x.pdf: missing\n")


def test_untrusted_text_cannot_control_the_terminal(capsys) -> None:
    Printer(color=True).result({"content": "a\x1b[31mred\x1b]0;title\x07\u202eb"})
    assert capsys.readouterr().out == "\x1b[1mcontent\x1b[0m: aredb\n"
    assert not use_color(False, io.StringIO())


def test_visual_hit_label_and_json(capsys) -> None:
    hits = [
        {"point_type": "doc_page", "page_number": 3, "path": "a"},
        {"point_type": "doc_image", "page_number": 1, "path": "b"},
    ]
    Printer().result(make_list_envelope(hits))
    out = capsys.readouterr().out
    assert "[visual p.3]" in out and "[visual p.1]" in out
    Printer(json_output=True).result(make_list_envelope(hits))
    assert json.loads(capsys.readouterr().out)["results"] == hits
