"""Tests for CLI output formatting."""

import io
import json

from mcp_docs.cli_format import Printer, clean_text, use_color


def test_json_preserves_payload_and_sanitizes_values() -> None:
    out = io.StringIO()
    Printer(fmt="json", files_only=True, out=out).result(
        [{"path": "a\udcff", "score": float("nan"), "nested": [float("inf")]}]
    )
    assert json.loads(out.getvalue()) == [{"path": "a\ufffd", "score": None, "nested": [None]}]


def test_text_and_files() -> None:
    hits = [{"path": "a", "content": "first\nsecond"}, {"path": "a", "content": "other"}]
    out = io.StringIO()
    Printer(out=out).result(hits)
    assert "path: a" in out.getvalue()
    assert "first\n  second" in out.getvalue()
    out = io.StringIO()
    Printer(files_only=True, out=out).result(hits)
    assert out.getvalue() == "a\n"


def test_empty_and_notes() -> None:
    out, err = io.StringIO(), io.StringIO()
    printer = Printer(out=out, err=err)
    printer.result([])
    printer.result({})
    printer.note("one\ntwo")
    assert out.getvalue() == ""
    assert err.getvalue() == "docs: one two\n"
    Printer(quiet=True, err=err).note("hidden")
    assert "hidden" not in err.getvalue()


def test_color_and_cleaning() -> None:
    assert clean_text("x\udcff") == "x\ufffd"
    assert not use_color(False, io.StringIO())


def test_visual_hit_label_and_json():
    hits = [
        {"point_type": "doc_page", "page_number": 3, "path": "a"},
        {"point_type": "doc_image", "page_number": 1, "path": "b"},
    ]
    out = io.StringIO()
    Printer(out=out).result(hits)
    assert "[visual p.3]" in out.getvalue() and "[visual p.1]" in out.getvalue()
    out = io.StringIO()
    Printer(fmt="json", out=out).result(hits)
    assert json.loads(out.getvalue()) == hits
