from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pypdf import PdfWriter
from pypdf.errors import FileNotDecryptedError, PdfReadError

from mcp_docs.indexing import visuals
from mcp_docs.models import DocumentType


@pytest.fixture
def config(monkeypatch):
    config = SimpleNamespace(
        visual_pages="all",
        visual_max_pages=10,
        scanned_pdf_mode="ocr",
        visual_dpi=72,
        ocr_timeout=1,
    )
    monkeypatch.setattr(visuals, "settings", config)
    return config


def doc(count):
    return SimpleNamespace(
        page_count=count, word_count=100, path="test.pdf", doc_type=DocumentType.PDF
    )


@pytest.mark.parametrize(
    "policy,cap,method,count",
    [("off", 10, "", None), ("all", 0, "", None), ("all", 10, "ocr", None), ("all", 10, "", 0)],
)
def test_empty_selection_never_reads(monkeypatch, config, policy, cap, method, count):
    config.visual_pages, config.visual_max_pages = policy, cap
    monkeypatch.setattr("pypdf.PdfReader", MagicMock(side_effect=AssertionError("disk read")))
    assert visuals.select_pdf_pages(Path("missing"), doc(count), method) == []


def test_unknown_page_count_and_clamp(monkeypatch, config):
    pages = [SimpleNamespace(extract_text=lambda: "word " * 10)]
    monkeypatch.setattr(
        "pypdf.PdfReader", lambda _: SimpleNamespace(is_encrypted=False, flattened_pages=pages)
    )
    assert visuals.select_pdf_pages(Path("x"), doc(None)) == [1]
    assert visuals.select_pdf_pages(Path("x"), doc(5)) == [1]
    pages[0].extract_text = lambda: None
    assert visuals.select_pdf_pages(Path("x"), doc(5)) == []


@pytest.mark.parametrize("error", [PdfReadError("broken"), FileNotDecryptedError("locked")])
def test_pdf_read_failure(monkeypatch, config, error):
    monkeypatch.setattr("pypdf.PdfReader", MagicMock(side_effect=error))
    with pytest.raises(ValueError, match="Cannot read PDF"):
        visuals.select_pdf_pages(Path("x"), doc(None))


@pytest.mark.parametrize(
    "password,outcome",
    [("", nullcontext()), ("secret", pytest.raises(ValueError, match="needs a password"))],
)
def test_encrypted_pdf(tmp_path, password, outcome):
    """Without a user password, encryption only restricts printing or editing."""
    path = tmp_path / "test.pdf"
    writer = PdfWriter()
    writer.add_blank_page(72, 72)
    writer.encrypt(password, owner_password="owner")
    writer.write(path)
    with outcome:
        assert visuals.pdf_page_count(path) == 1


def test_batch_failure_closes_images_and_retries(monkeypatch, config):
    images = []

    def convert(_path, *, first_page, last_page, **kwargs):
        batch = [MagicMock() for _ in range(last_page - first_page + 1)]
        images.extend(batch)
        if first_page == 1 and last_page == 3:
            batch[1].save.side_effect = ValueError("bad page")
        elif first_page == 2:
            batch[0].save.side_effect = ValueError("bad page")
        return batch

    monkeypatch.setattr(visuals, "_pdf2image", lambda: SimpleNamespace(convert_from_path=convert))
    monkeypatch.setattr(visuals, "normalize", lambda _: "image")
    assert visuals.render_pdf_pages(Path("x"), [1, 2, 3]) == [(1, "image"), (3, "image")]
    assert len(images) == 6
    assert all(image.close.call_count == 1 for image in images)


def test_short_batch_retries(monkeypatch, config):
    images = []

    def convert(_path, *, first_page, last_page, **kwargs):
        image = MagicMock()
        images.append(image)
        return [image]

    monkeypatch.setattr(visuals, "_pdf2image", lambda: SimpleNamespace(convert_from_path=convert))
    monkeypatch.setattr(visuals, "normalize", lambda _: "image")
    assert visuals.render_pdf_pages(Path("x"), [1, 2]) == [(1, "image"), (2, "image")]
    assert all(image.close.call_count == 1 for image in images)


def test_render_page_errors(monkeypatch):
    with pytest.raises(ValueError, match="at least 1"):
        visuals.render_page(doc(1), 0)
    monkeypatch.setattr(visuals, "pdf_page_count", lambda _: 1)
    monkeypatch.setattr(visuals, "render_pdf_pages", lambda *_: [])
    with pytest.raises(ValueError, match="Failed to render page 1"):
        visuals.render_page(doc(1), 1)
    assert visuals.render_page(doc(1), 2) is None
