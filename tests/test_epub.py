"""EPUB extraction through the public document dispatcher."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from mcp_docs.extraction import extract_content
from mcp_docs.models import ExtractionError


def _book(path: Path, href: str, member: str | None = None, end: str = "Last chapter") -> None:
    with ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr(
            "META-INF/container.xml",
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>',
        )
        archive.writestr(
            "OPS/book.opf",
            f"""<package xmlns="http://www.idpf.org/2007/opf">
              <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
                <dc:title>A book</dc:title><dc:creator>Alice</dc:creator>
                <dc:creator>Bob</dc:creator><dc:language>en</dc:language>
              </metadata>
              <manifest>
                <item id="end" href="end.xhtml" media-type="application/xhtml+xml"/>
                <item id="start" href="{href}" media-type="application/xhtml+xml"/>
              </manifest>
              <spine><itemref idref="start"/><itemref idref="end"/></spine>
            </package>""",
        )
        archive.writestr("OPS/end.xhtml", f"<html><body><p>{end}</p></body></html>")
        if member:
            archive.writestr(member, "<html><body><h1>First chapter</h1></body></html>")


@pytest.mark.parametrize(
    ("href", "member"),
    [
        ("ch1.xhtml", "OPS/ch1.xhtml"),
        ("./ch1.xhtml", "OPS/ch1.xhtml"),
        ("Chapter%201.xhtml", "OPS/Chapter 1.xhtml"),
        ("Chapter%201.xhtml", "OPS/Chapter%201.xhtml"),
        ("/OPS/ch1.xhtml", "OPS/ch1.xhtml"),
        ("../Text/Caf%C3%A9%23a.xhtml#start", "Text/Café#a.xhtml"),
    ],
)
def test_epub_reads_local_chapters_in_spine_order(tmp_path: Path, href: str, member: str) -> None:
    path = tmp_path / "book.epub"
    _book(path, href, member)
    content = extract_content(path)
    assert "**Title:** A book" in content.text
    assert "**Authors:** Alice, Bob" in content.text
    assert "**Language:** en" in content.text
    assert content.text.index("# First chapter") < content.text.index("Last chapter")
    assert content.word_count == len(content.text.split())


@pytest.mark.parametrize("href", ["missing.xhtml", "../../outside.xhtml", ""])
def test_epub_keeps_other_chapters_if_one_is_missing(tmp_path: Path, href: str, caplog) -> None:
    path = tmp_path / "book.epub"
    _book(path, href)
    text = extract_content(path).text
    assert "First chapter" not in text and "Last chapter" in text
    assert f"Missing EPUB chapters: {href or 'start'}" in caplog.text


def test_epub_reports_missing_chapters_without_other_text(tmp_path: Path) -> None:
    path = tmp_path / "book.epub"
    _book(path, "missing.xhtml", end="")
    with pytest.raises(ExtractionError, match="missing.xhtml"):
        extract_content(path)


def test_epub_skips_external_chapter(tmp_path: Path) -> None:
    path = tmp_path / "book.epub"
    _book(path, "https://example.org/ch1.xhtml", "OPS/https://example.org/ch1.xhtml")
    text = extract_content(path).text
    assert "First chapter" not in text
    assert "Last chapter" in text


def test_epub_without_text_keeps_metadata(tmp_path: Path) -> None:
    path = tmp_path / "book.epub"
    _book(path, "//example.org/ch1.xhtml", end="")
    assert extract_content(path).text.startswith("**Title:** A book")
