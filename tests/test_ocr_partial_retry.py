"""Partially failed OCR is retried instead of being cached as the document text.

A page that fails OCR (timeout, endpoint outage, open circuit breaker) used to
become a permanent "[OCR failed for page N]" placeholder: the partial result
was cached by file path/size/mtime and indexed. Completed pages are now kept as
progress, failed pages are retried on the next extraction attempt, and a page
is only given up on after repeated failures attributable to that page.

The vision endpoint and PDF rendering are faked; nothing touches the network.
"""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from mcp_docs.extraction import extractor as extractor_mod
from mcp_docs.extraction import ocr as ocr_mod
from mcp_docs.extraction.extractor import ContentExtractor
from mcp_docs.extraction.ocr import IncompleteOCRError
from mcp_docs.extraction.vision_client import (
    VisionOCRClient,
    VisionOCRError,
    VisionOCRUnavailableError,
)
from mcp_docs.models import ExtractedContent, ExtractionError
from mcp_docs.processing.queue import _is_permanent_failure
from mcp_docs.settings import DocsSettings

PDF = Path("scanned.pdf")
ORIGINAL_COUNT_PAGES = ocr_mod._count_pages
ORIGINAL_RENDER_PAGES = ocr_mod._render_pages


@pytest.fixture(autouse=True)
def reset_circuit_breaker():
    VisionOCRClient._failure_count = 0
    VisionOCRClient._circuit_open_until = None
    yield
    VisionOCRClient._failure_count = 0
    VisionOCRClient._circuit_open_until = None


class FakeVision:
    """Scripted per-page OCR outcomes; records every page sent to the endpoint."""

    def __init__(self, page_count: int):
        self.page_count = page_count
        self.outcomes: dict[int, list] = {}
        self.rendered: list[list[int]] = []
        self.sent: list[int] = []
        self.texts: dict[int, str] = {}

    def fail(self, page: int, *errors: Exception) -> None:
        self.outcomes.setdefault(page, []).extend(errors)

    async def ocr_image(self, image_bytes, page_num=1, image_format="png"):
        self.sent.append(page_num)
        queued = self.outcomes.get(page_num)
        if queued:
            raise queued.pop(0)
        return self.texts.get(page_num, f"text of page {page_num}")


@pytest.fixture
def vision(tmp_path, monkeypatch):
    fake = FakeVision(page_count=3)
    monkeypatch.setattr(ocr_mod.settings, "ocr_cache_enabled", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", False)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_page_attempts", 3)
    monkeypatch.setattr(ocr_mod, "_get_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(ocr_mod, "_get_cache_key", lambda path: "key")
    monkeypatch.setattr(ocr_mod, "_count_pages", lambda path: fake.page_count)

    def render(path, pages, *, profile):
        fake.rendered.append(list(pages))
        return {page: f"image {page}".encode() for page in pages}

    async def ocr_image(self, image_bytes, page_num=1, image_format="png"):
        return await fake.ocr_image(image_bytes, page_num, image_format)

    async def close(self):
        return None

    monkeypatch.setattr(ocr_mod, "_render_pages", render)
    monkeypatch.setattr(VisionOCRClient, "ocr_image", ocr_image)
    monkeypatch.setattr(VisionOCRClient, "close", close)
    return fake


def extract() -> ExtractedContent:
    return asyncio.run(ocr_mod._extract_with_cache(PDF))


def timeout(page: int) -> VisionOCRError:
    return VisionOCRError(f"Vision OCR timeout for page {page}")


def outage() -> VisionOCRUnavailableError:
    return VisionOCRUnavailableError("Vision OCR circuit breaker open")


def full_cache(tmp_path: Path) -> Path:
    return tmp_path / "key.json"


def progress_file(tmp_path: Path) -> Path:
    return tmp_path / "key.progress.json"


@pytest.fixture
def profile(monkeypatch):
    inputs = {
        "vision_model": "first",
        "dpi": 180,
        "image_format": "jpeg",
        "image_max_dimension": 1200,
        "jpeg_quality": 80,
    }
    for name, value in inputs.items():
        monkeypatch.setattr(ocr_mod.settings, f"ocr_{name}", value)
    return inputs


def test_refresh_is_opt_in(monkeypatch):
    monkeypatch.delenv("DOCS_OCR_REFRESH_ON_SETTINGS_CHANGE", raising=False)
    assert not DocsSettings().ocr_refresh_on_settings_change
    monkeypatch.setenv("DOCS_OCR_REFRESH_ON_SETTINGS_CHANGE", "true")
    assert DocsSettings().ocr_refresh_on_settings_change


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("vision_model", "second"),
        ("dpi", 240),
        ("image_format", "png"),
        ("image_max_dimension", 1600),
        ("jpeg_quality", 95),
    ],
)
def test_cache_reuses_original_settings_unless_refresh_requested(
    vision, profile, monkeypatch, name, value
):
    original = extract()
    assert original.metadata["ocr_settings"] == profile
    assert original.metadata["ocr_dpi"] == 180
    assert original.metadata["ocr_model"] == "first"
    assert "ocr_page_settings" not in original.metadata

    monkeypatch.setattr(ocr_mod.settings, f"ocr_{name}", value)
    vision.sent.clear()
    assert extract() == original
    assert vision.sent == []

    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    updated = extract()
    expected = {**profile, name: value}
    if name == "image_format":
        expected["jpeg_quality"] = None
    assert updated.metadata["ocr_settings"] == expected
    assert vision.sent == [1, 2, 3]
    vision.sent.clear()
    assert extract() == updated
    assert vision.sent == []


def test_refresh_compares_effective_inputs_not_operational_settings(vision, monkeypatch):
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_image_format", "PNG")
    monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", "")
    original = extract()
    assert original.metadata["ocr_settings"]["image_format"] == "png"
    assert original.metadata["ocr_settings"]["jpeg_quality"] is None
    assert "ocr_model" not in original.metadata
    monkeypatch.setattr(ocr_mod.settings, "ocr_image_format", "png")
    monkeypatch.setattr(ocr_mod.settings, "ocr_jpeg_quality", 10)
    monkeypatch.setattr(ocr_mod.settings, "ocr_timeout", 450)
    monkeypatch.setattr(ocr_mod.settings, "ocr_concurrency", 2)
    vision.sent.clear()
    assert extract() == original
    assert vision.sent == []


def test_resume_records_per_page_settings_without_endpoint_details(
    vision, profile, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        ocr_mod.settings, "ocr_vision_url", "https://user:example@vision.invalid/?key=example"
    )
    vision.fail(2, timeout(2))
    vision.fail(3, outage(), outage())
    with pytest.raises(IncompleteOCRError):
        extract()
    saved = progress_file(tmp_path).read_text()
    assert json.loads(saved)["ocr_settings"] == profile
    assert "example" not in saved and "vision.invalid" not in saved

    monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", "second")
    monkeypatch.setattr(ocr_mod.settings, "ocr_dpi", 240)
    second = {**profile, "vision_model": "second", "dpi": 240}
    with pytest.raises(IncompleteOCRError):
        extract()
    saved = json.loads(progress_file(tmp_path).read_text())
    assert saved["ocr_page_settings"]["1"] == profile
    assert saved["ocr_page_settings"]["2"] == second
    result = extract()
    assert vision.rendered == [[1, 2, 3], [2, 3], [3]]
    assert result.metadata["ocr_settings"] is None
    assert result.metadata["ocr_page_settings"] == {"1": profile, "2": second, "3": second}
    assert "ocr_dpi" not in result.metadata and "ocr_model" not in result.metadata
    cached = full_cache(tmp_path).read_text()
    assert "example" not in cached and "vision.invalid" not in cached
    assert extract() == result
    assert len(vision.rendered) == 3

    # Mixed results written before selection and boundary data were added.
    old = json.loads(cached)
    del old["page_limit"], old["page_starts"]
    full_cache(tmp_path).write_text(json.dumps(old))
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    assert extract().metadata["ocr_settings"] == second
    assert vision.rendered[-1] == [1]


@pytest.mark.parametrize("text", ["saved text", "", "a quote\n\n--- Page 1 ---\n\nmore text"])
def test_refresh_retries_only_stale_pages_of_a_completed_mixed_cache(
    vision, profile, tmp_path, monkeypatch, text
):
    vision.page_count = 2
    vision.fail(2, timeout(2))
    with pytest.raises(IncompleteOCRError):
        extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", "second")
    vision.texts[2] = text
    mixed = extract()
    assert not progress_file(tmp_path).exists()

    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    vision.fail(1, timeout(1))
    vision.texts[2] = "unexpected replacement"
    with pytest.raises(IncompleteOCRError):
        extract()
    assert vision.rendered[-1] == [1]
    assert json.loads(full_cache(tmp_path).read_text())["text"] == mixed.text

    vision.texts[1] = "updated"
    result = extract()
    assert vision.rendered == [[1, 2], [2], [1], [1]]
    assert result.text == mixed.text.replace("text of page 1", "updated")
    assert result.metadata["ocr_settings"] == {**profile, "vision_model": "second"}
    assert not progress_file(tmp_path).exists()


@pytest.fixture
def pdfinfo(vision, monkeypatch):
    calls = []

    class FakePdf2image:
        @staticmethod
        def pdfinfo_from_path(path, timeout):
            calls.append(path)
            return {"Pages": vision.page_count}

    monkeypatch.setattr(ocr_mod, "_count_pages", ORIGINAL_COUNT_PAGES)
    monkeypatch.setattr(ocr_mod, "_pdf2image", lambda: FakePdf2image)
    return calls


def test_refresh_changes_page_selection_without_repeating_ocr(
    vision, profile, pdfinfo, monkeypatch
):
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 1)
    first = extract()
    assert first.text == "text of page 1"
    assert extract() == first
    assert len(pdfinfo) == 1

    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 3)
    full = extract()
    assert full.page_count == 3
    assert full.metadata["ocr_settings"] == first.metadata["ocr_settings"] == profile
    assert full.text.count("text of page") == 3
    assert vision.rendered == [[1], [2, 3]]
    counted = len(pdfinfo)
    assert extract() == full
    assert len(pdfinfo) == counted

    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 1)
    assert extract().text == first.text
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 3)
    assert extract() == full
    assert vision.rendered == [[1], [2, 3]]


def test_page_limit_refresh_is_opt_in_and_resumes_failed_expansion(vision, pdfinfo, monkeypatch):
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 1)
    original = extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 3)
    assert extract() == original
    assert len(pdfinfo) == 1

    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    vision.fail(2, timeout(2))
    with pytest.raises(IncompleteOCRError):
        extract()
    assert extract().page_count == 3
    assert vision.rendered == [[1], [2, 3], [2]]


def test_raising_page_limit_keeps_matching_progress(vision, pdfinfo, monkeypatch):
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 2)
    vision.fail(2, timeout(2))
    with pytest.raises(IncompleteOCRError):
        extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 3)
    assert extract().page_count == 3
    assert vision.rendered == [[1, 2], [2, 3]]


def test_temporary_page_limit_does_not_discard_later_progress(vision, pdfinfo, monkeypatch):
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 3)
    vision.fail(2, timeout(2))
    with pytest.raises(IncompleteOCRError):
        extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 1)
    assert extract().text == "text of page 1"
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 3)
    assert extract().page_count == 3
    assert vision.rendered == [[1, 2, 3], [2]]


def test_smaller_selection_cannot_permanently_cache_only_failures(vision, pdfinfo, monkeypatch):
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_page_attempts", 1)
    vision.fail(1, timeout(1))
    assert extract().metadata["ocr_failed_pages"] == [1]
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 1)
    assert extract().text == "text of page 1"
    assert vision.rendered == [[1, 2, 3], [1]]


def test_stale_refresh_progress_does_not_hide_matching_cached_pages(
    vision, profile, pdfinfo, monkeypatch
):
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 2)
    extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", "second")
    vision.fail(2, timeout(2))
    with pytest.raises(IncompleteOCRError):
        extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", profile["vision_model"])
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 3)
    assert extract().page_count == 3
    assert vision.rendered == [[1, 2], [1, 2], [3]]


def test_refresh_resumes_matching_progress_despite_an_older_complete_cache(
    vision, profile, tmp_path, monkeypatch
):
    extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_dpi", 240)
    vision.fail(2, timeout(2))
    with pytest.raises(IncompleteOCRError):
        extract()
    assert json.loads(full_cache(tmp_path).read_text())["metadata"]["ocr_settings"] == profile
    assert extract().metadata["ocr_settings"] == {**profile, "dpi": 240}
    assert vision.rendered == [[1, 2, 3], [1, 2, 3], [2]]


def test_refresh_keeps_the_former_text_of_a_page_that_keeps_failing(
    vision, profile, tmp_path, monkeypatch
):
    extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", "second")
    second = {**profile, "vision_model": "second"}
    vision.texts = {page: f"new text of page {page}" for page in (1, 2, 3)}
    vision.fail(2, *[timeout(2)] * 3)
    for _ in range(2):
        with pytest.raises(IncompleteOCRError):
            extract()
    result = extract()
    assert result.text == (
        "--- Page 1 ---\n\nnew text of page 1\n\n"
        "--- Page 2 ---\n\ntext of page 2\n\n"
        "--- Page 3 ---\n\nnew text of page 3"
    )
    assert "ocr_failed_pages" not in result.metadata
    assert result.metadata["ocr_page_settings"] == {"1": second, "2": profile, "3": second}

    # The page is out of attempts, with the refresh and without it.
    vision.sent.clear()
    assert extract() == result
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", False)
    assert extract() == result
    assert vision.sent == []

    # As for a page without any text, a raised limit gives it another try.
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_page_attempts", 4)
    updated = extract()
    assert vision.sent == [2]
    assert "new text of page 2" in updated.text
    assert updated.metadata["ocr_settings"] == second
    assert not progress_file(tmp_path).exists()


def test_refresh_that_fails_for_every_page_keeps_the_former_text(vision, profile, monkeypatch):
    original = extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_page_attempts", 1)
    monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", "second")
    for page in (1, 2, 3):
        vision.fail(page, timeout(page))
    assert extract() == original
    # The pages are hardly to blame if none can be read, so they are not given up on.
    vision.sent.clear()
    assert extract().metadata["ocr_model"] == "second"
    assert vision.sent == [1, 2, 3]


@pytest.fixture
def refresh(vision, profile, pdfinfo, monkeypatch):
    """Extract again with another model and page limit."""
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_page_attempts", 1)

    def run(model: str, limit: int = 3) -> str:
        monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", model)
        monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", limit)
        vision.texts = {page: f"{model} {page}" for page in (1, 2, 3)}
        vision.sent.clear()
        return extract().text

    return run


def pages(*texts: str) -> str:
    return "\n\n".join(f"--- Page {n} ---\n\n{text}" for n, text in enumerate(texts, 1))


def test_refresh_under_a_lower_page_limit_keeps_the_former_text_of_later_pages(vision, refresh):
    assert refresh("a") == pages("a 1", "a 2", "a 3")
    assert refresh("b", limit=1) == "b 1"
    vision.fail(2, timeout(2))
    assert refresh("b") == pages("b 1", "a 2", "b 3")
    assert refresh("b") == pages("b 1", "a 2", "b 3")
    assert vision.sent == []
    assert refresh("c") == pages("c 1", "c 2", "c 3")


def test_refresh_keeps_the_former_text_of_unfinished_progress(vision, refresh, monkeypatch):
    vision.fail(3, outage())
    with pytest.raises(IncompleteOCRError):
        refresh("a")
    # Neither an interruption nor failures of all pages lose what only the progress has.
    vision.fail(1, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        refresh("b")
    for page in (1, 2, 3):
        vision.fail(page, *[timeout(page)] * 2)
    for _ in range(2):
        assert refresh("b") == pages("a 1", "a 2", "[OCR failed for page 3]")
        assert vision.sent == [1, 2, 3]
    vision.fail(1, timeout(1))
    assert refresh("b") == pages("a 1", "b 2", "b 3")


def test_former_text_is_reused_once_no_refresh_is_wanted(vision, refresh, monkeypatch):
    vision.fail(3, outage())
    with pytest.raises(IncompleteOCRError):
        refresh("a")
    for page in (1, 2, 3):
        vision.fail(page, outage())
    with pytest.raises(IncompleteOCRError):
        refresh("b")
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", False)
    assert refresh("b") == pages("a 1", "a 2", "b 3")
    assert vision.sent == [3]


def test_refresh_keeps_matching_pages_and_resets_stale_attempts(vision, profile, monkeypatch):
    vision.fail(2, timeout(2))
    vision.fail(3, timeout(3), timeout(3), timeout(3))
    with pytest.raises(IncompleteOCRError):
        extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_dpi", 240)
    with pytest.raises(IncompleteOCRError):
        extract()
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    with pytest.raises(IncompleteOCRError):
        extract()
    assert extract().metadata["ocr_settings"] == {**profile, "dpi": 240}
    assert vision.rendered == [[1, 2, 3], [2, 3], [1, 3], [3]]


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_one_pass_uses_the_same_settings_for_render_request_and_result(
    vision, profile, monkeypatch, cache_enabled
):
    monkeypatch.setattr(ocr_mod.settings, "ocr_cache_enabled", cache_enabled)

    def render(path, pages, *, profile):
        monkeypatch.setattr(ocr_mod.settings, "ocr_vision_model", "second")
        monkeypatch.setattr(ocr_mod.settings, "ocr_image_format", "png")
        monkeypatch.setattr(ocr_mod.settings, "ocr_dpi", 240)
        return {page: str(profile.dpi).encode() for page in pages}

    async def read(self, image_bytes, page_num, image_format):
        assert (image_bytes, self.model, image_format) == (b"180", "first", "jpeg")
        return "page text"

    monkeypatch.setattr(ocr_mod, "_render_pages", render)
    monkeypatch.setattr(VisionOCRClient, "ocr_image", read)
    assert extract().metadata["ocr_settings"] == profile


def test_partial_failure_raises_retryable_error_and_is_not_cached(vision, tmp_path):
    vision.fail(2, timeout(2))

    with pytest.raises(IncompleteOCRError) as raised:
        extract()

    assert raised.value.failed_pages == [2]
    assert isinstance(raised.value, ExtractionError)
    assert not _is_permanent_failure(str(raised.value))
    assert not full_cache(tmp_path).exists()
    progress = json.loads(progress_file(tmp_path).read_text())
    assert progress["pages"] == {"1": "text of page 1", "3": "text of page 3"}
    assert progress["attempts"] == {"2": 1}


def test_retry_only_sends_failed_pages_and_caches_the_complete_result(vision, tmp_path):
    vision.fail(2, timeout(2))
    with pytest.raises(IncompleteOCRError):
        extract()
    vision.sent.clear()

    result = extract()

    assert vision.sent == [2]
    assert vision.rendered[-1] == [2]
    assert result.text == (
        "--- Page 1 ---\n\ntext of page 1\n\n"
        "--- Page 2 ---\n\ntext of page 2\n\n"
        "--- Page 3 ---\n\ntext of page 3"
    )
    assert "ocr_failed_pages" not in result.metadata
    assert full_cache(tmp_path).exists()
    assert not progress_file(tmp_path).exists()

    vision.sent.clear()
    assert extract().text == result.text
    assert vision.sent == []


@pytest.mark.parametrize("concurrency", [1, 4])
def test_interrupted_ocr_keeps_every_finished_page(vision, tmp_path, monkeypatch, concurrency):
    """Also in the first batch, as a slow scan may not get further before a timeout."""
    monkeypatch.setattr(ocr_mod.settings, "ocr_concurrency", concurrency)
    vision.page_count = 45
    vision.fail(3, timeout(3))
    vision.fail(30, RuntimeError("interrupted"))
    with pytest.raises(RuntimeError, match="interrupted"):
        extract()
    # Pages are rendered as they are needed, so rendering does not hold up the first ones.
    assert vision.rendered == [list(range(1, 21)), list(range(21, 41))]
    progress = json.loads(progress_file(tmp_path).read_text())
    kept = {int(page) for page in progress["pages"]}
    assert kept == set(vision.sent) - {3, 30} and kept >= {1, 2, 20, 26}
    assert progress["attempts"] == {"3": 1}

    vision.sent.clear()
    assert extract().text.count("text of page") == 45
    assert sorted(vision.sent) == sorted(set(range(1, 46)) - kept)
    assert not progress_file(tmp_path).exists()


def test_endpoint_outages_do_not_use_up_page_attempts(vision, tmp_path):
    for _ in range(5):
        vision.fail(2, outage())
        with pytest.raises(IncompleteOCRError):
            extract()

    progress = json.loads(progress_file(tmp_path).read_text())
    assert progress["attempts"] == {}
    assert extract().text.count("text of page") == 3


def test_page_attempts_are_bounded(vision, tmp_path):
    vision.fail(2, timeout(2), timeout(2), timeout(2))
    for _ in range(2):
        with pytest.raises(IncompleteOCRError):
            extract()

    result = extract()

    assert "[OCR failed for page 2]" in result.text
    assert "text of page 1" in result.text and "text of page 3" in result.text
    assert result.metadata["ocr_failed_pages"] == [2]
    assert result.metadata["ocr_failed_page_attempts"] == 3
    assert full_cache(tmp_path).exists()
    # Kept so that raising the attempt limit can resume page 2.
    assert progress_file(tmp_path).exists()

    vision.sent.clear()
    assert extract().text == result.text
    assert vision.sent == []


def test_progress_that_cannot_be_saved_is_reported(vision, tmp_path, monkeypatch):
    vision.fail(2, timeout(2))

    def disk_full(path, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ocr_mod, "_write_json_atomic", disk_full)

    with pytest.raises(IncompleteOCRError, match="Progress could not be saved") as raised:
        extract()

    assert raised.value.failed_pages == [2]
    assert isinstance(raised.value.progress_error, OSError)
    assert not progress_file(tmp_path).exists()


def test_progress_is_kept_when_the_finished_result_cannot_be_cached(vision, tmp_path, monkeypatch):
    vision.fail(2, timeout(2))
    with pytest.raises(IncompleteOCRError):
        extract()
    write = ocr_mod._write_json_atomic

    def cache_disk_full(path, data):
        if path == full_cache(tmp_path):
            raise OSError(28, "No space left on device")
        write(path, data)

    monkeypatch.setattr(ocr_mod, "_write_json_atomic", cache_disk_full)
    result = extract()
    assert "ocr_failed_pages" not in result.metadata
    assert not full_cache(tmp_path).exists()

    monkeypatch.setattr(ocr_mod, "_write_json_atomic", write)
    vision.sent.clear()

    assert extract().text == result.text
    assert vision.sent == []
    assert full_cache(tmp_path).exists()
    assert not progress_file(tmp_path).exists()


def test_concurrent_extractions_of_the_same_file_take_turns(vision, tmp_path, monkeypatch):
    first_ocr_started, release = threading.Event(), threading.Event()
    send = vision.ocr_image

    async def held_until_released(image_bytes, page_num=1, image_format="png"):
        first_ocr_started.set()
        assert release.wait(5), "Test did not release the first extraction"
        return await send(image_bytes, page_num, image_format)

    monkeypatch.setattr(vision, "ocr_image", held_until_released)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(extract)
        try:
            assert first_ocr_started.wait(5)
            second = pool.submit(extract)
            # Give an unserialized second extraction time to start its own OCR.
            time.sleep(0.3)
            assert vision.rendered == [[1, 2, 3]]
        finally:
            release.set()
        results = first.result(5), second.result(5)

    # The second extraction waited, then read the first one's cached result.
    assert vision.rendered == [[1, 2, 3]]
    assert sorted(vision.sent) == [1, 2, 3]
    assert results[0].text == results[1].text


def test_a_page_the_renderer_skips_is_charged(vision, tmp_path, monkeypatch):
    def render_without_page_2(path, pages, *, profile):
        vision.rendered.append(list(pages))
        return {page: f"image {page}".encode() for page in pages if page != 2}

    monkeypatch.setattr(ocr_mod, "_render_pages", render_without_page_2)
    for _ in range(2):
        with pytest.raises(IncompleteOCRError):
            extract()

    result = extract()

    assert result.metadata["ocr_failed_pages"] == [2]
    assert 2 not in vision.sent


@pytest.mark.parametrize("progress_kept", [True, False])
def test_raising_the_attempt_limit_resumes_pages_that_were_given_up_on(
    vision, tmp_path, monkeypatch, progress_kept, profile
):
    vision.fail(2, *[timeout(2)] * 4)
    for _ in range(2):
        with pytest.raises(IncompleteOCRError):
            extract()
    assert extract().metadata["ocr_failed_pages"] == [2]
    if not progress_kept:
        # Recovered from the cached text and its attempt count instead.
        progress_file(tmp_path).unlink()

    vision.sent.clear()
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_page_attempts", 2)
    assert extract().metadata["ocr_failed_pages"] == [2]
    assert vision.sent == []

    # Page 2 has used 3 attempts, so a limit of 5 leaves it two more.
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_page_attempts", 5)
    monkeypatch.setattr(ocr_mod.settings, "ocr_dpi", 240)
    with pytest.raises(IncompleteOCRError):
        extract()
    result = extract()

    assert vision.sent == [2, 2]
    assert "ocr_failed_pages" not in result.metadata
    assert result.metadata["ocr_page_settings"] == {
        "1": profile,
        "2": {**profile, "dpi": 240},
        "3": profile,
    }
    assert "text of page 1" in result.text and "text of page 2" in result.text
    assert not progress_file(tmp_path).exists()


def test_a_raised_limit_resumes_pages_whose_text_looks_like_a_page_header(
    vision, tmp_path, monkeypatch
):
    vision.texts[1] = "Contents\n\n--- Page 3 ---\n\nquoted from the index"
    vision.fail(2, *[timeout(2)] * 3)
    for _ in range(2):
        with pytest.raises(IncompleteOCRError):
            extract()
    assert extract().metadata["ocr_failed_pages"] == [2]

    vision.sent.clear()
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_page_attempts", 4)
    result = extract()

    assert vision.sent == [2]
    assert "quoted from the index" in result.text and "text of page 2" in result.text


def test_every_page_exhausted_is_returned_but_not_cached(vision, tmp_path):
    vision.page_count = 2
    for page in (1, 2):
        vision.fail(page, timeout(page), timeout(page), timeout(page))
    for _ in range(2):
        with pytest.raises(IncompleteOCRError):
            extract()

    result = extract()

    assert ocr_mod._all_pages_failed(result)
    assert not full_cache(tmp_path).exists()


def legacy_entry(tmp_path: Path, text: str, failed: list[int], page_count: int = 3) -> None:
    """A cache entry as written by versions that cached partial results."""
    full_cache(tmp_path).write_text(
        json.dumps(
            {
                "text": text,
                "title": None,
                "page_count": page_count,
                "word_count": len(text.split()),
                "metadata": {"ocr_method": "vision_llm", "ocr_failed_pages": failed},
            }
        )
    )


def test_legacy_partial_cache_entry_keeps_its_completed_pages(vision, tmp_path, profile):
    legacy_entry(
        tmp_path,
        "--- Page 1 ---\n\nold page one\n\n"
        "--- Page 2 ---\n\n[OCR failed for page 2]\n\n"
        "--- Page 3 ---\n\nold page three",
        failed=[2],
    )

    result = extract()

    assert vision.sent == [2]
    assert result.text == (
        "--- Page 1 ---\n\nold page one\n\n"
        "--- Page 2 ---\n\ntext of page 2\n\n"
        "--- Page 3 ---\n\nold page three"
    )
    assert "ocr_failed_pages" not in json.loads(full_cache(tmp_path).read_text())["metadata"]
    assert result.metadata["ocr_page_settings"] == {"1": None, "2": profile, "3": None}
    assert "ocr_dpi" not in result.metadata and "ocr_model" not in result.metadata


def test_legacy_entry_keeps_pages_whose_ocr_text_was_empty(vision, tmp_path):
    legacy_entry(
        tmp_path,
        "--- Page 1 ---\n\n[OCR failed for page 1]\n\n--- Page 3 ---\n\nold page three",
        failed=[1],
    )

    result = extract()

    assert vision.sent == [1]
    assert result.text == "--- Page 1 ---\n\ntext of page 1\n\n--- Page 3 ---\n\nold page three"


@pytest.mark.parametrize(
    "text",
    [
        "--- Page 2 ---\n\n[OCR failed for page 2]\n\n--- Page 1 ---\n\nout of order",
        "preamble\n\n--- Page 1 ---\n\none\n\n--- Page 2 ---\n\n[OCR failed for page 2]",
        "--- Page 1 ---\n\none\n\n--- Page 2 ---\n\nnot the placeholder",
    ],
)
def test_unrecognized_legacy_entry_is_ocred_again_in_full(vision, tmp_path, text):
    legacy_entry(tmp_path, text, failed=[2])

    result = extract()

    assert sorted(vision.sent) == [1, 2, 3]
    assert result.text.count("text of page") == 3


def test_legacy_all_failed_entry_is_ocred_again(vision, tmp_path):
    legacy_entry(
        tmp_path,
        "--- Page 1 ---\n\n[OCR failed for page 1]\n\n"
        "--- Page 2 ---\n\n[OCR failed for page 2]\n\n"
        "--- Page 3 ---\n\n[OCR failed for page 3]",
        failed=[1, 2, 3],
    )

    result = extract()

    assert sorted(vision.sent) == [1, 2, 3]
    assert "[OCR failed for page" not in result.text
    assert json.loads(full_cache(tmp_path).read_text())["text"] == result.text


def test_complete_legacy_entry_is_reused_as_unknown_until_refresh(
    vision, tmp_path, profile, monkeypatch
):
    legacy_entry(tmp_path, "--- Page 1 ---\n\ndone", failed=[])
    data = json.loads(full_cache(tmp_path).read_text())
    data["metadata"].update(ocr_model="first", ocr_dpi=180)
    full_cache(tmp_path).write_text(json.dumps(data))

    result = extract()
    assert result.text == "--- Page 1 ---\n\ndone"
    assert result.metadata["ocr_settings"] is None
    assert "ocr_dpi" not in result.metadata and "ocr_model" not in result.metadata
    assert vision.sent == []
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", True)
    assert extract().metadata["ocr_settings"] == profile
    assert vision.sent == [1, 2, 3]


@pytest.mark.parametrize("refresh", [False, True])
def test_legacy_progress_has_unknown_settings(vision, tmp_path, profile, monkeypatch, refresh):
    legacy = {
        "version": 1,
        "page_count": 3,
        "pages": {"1": "old", "3": ""},
        "attempts": {"2": 1},
    }
    progress_file(tmp_path).write_text(json.dumps(legacy))
    monkeypatch.setattr(ocr_mod.settings, "ocr_refresh_on_settings_change", refresh)
    result = extract()
    if refresh:
        assert vision.sent == [1, 2, 3]
        assert result.metadata["ocr_settings"] == profile
    else:
        assert vision.sent == [2]
        assert "old" in result.text
        assert result.metadata["ocr_page_settings"] == {"1": None, "2": profile, "3": None}
        assert "ocr_dpi" not in result.metadata and "ocr_model" not in result.metadata


def test_without_a_cache_one_pass_keeps_failed_page_placeholders(vision, monkeypatch):
    monkeypatch.setattr(ocr_mod.settings, "ocr_cache_enabled", False)
    vision.fail(2, timeout(2))

    result = extract()

    assert result.metadata["ocr_failed_pages"] == [2]
    assert "[OCR failed for page 2]" in result.text


@pytest.mark.parametrize("failed", [[2], [1, 2, 3]])
def test_without_a_cache_an_outage_is_no_result(vision, monkeypatch, failed):
    """It would replace the text that an earlier pass has read."""
    monkeypatch.setattr(ocr_mod.settings, "ocr_cache_enabled", False)
    for page in failed:
        vision.fail(page, outage())
    with pytest.raises(IncompleteOCRError) as raised:
        extract()
    assert raised.value.failed_pages == failed
    assert "Completed pages are kept" not in str(raised.value)
    assert extract().text.count("text of page") == 3


def test_extractor_does_not_settle_for_thin_text_while_pages_can_be_retried(monkeypatch):
    thin = ExtractedContent(
        text="a little text", title=None, page_count=3, word_count=3, unread_pages=[1, 2, 3]
    )
    monkeypatch.setattr(extractor_mod, "extract_pdf", lambda path: thin)
    monkeypatch.setattr(extractor_mod.settings, "ocr_vision_url", "http://vision.invalid")

    def incomplete(path):
        raise IncompleteOCRError(path.name, [2], 3)

    monkeypatch.setattr(ocr_mod, "extract_scanned_pdf_sync", incomplete)

    with pytest.raises(IncompleteOCRError):
        ContentExtractor()._extract_pdf(PDF)


def respond(monkeypatch, client: VisionOCRClient, handler) -> None:
    async def get_client():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(client, "_get_client", get_client)


@pytest.mark.parametrize("status", [408, 429, 502, 503, 504])
def test_unavailable_http_statuses_are_endpoint_outages(monkeypatch, status):
    client = VisionOCRClient(base_url="http://vision.invalid", model="m")
    respond(monkeypatch, client, lambda request: httpx.Response(status, text="busy"))

    with pytest.raises(VisionOCRUnavailableError):
        asyncio.run(client.ocr_image(b"img"))


@pytest.mark.parametrize("status", [400, 413, 500])
def test_other_http_errors_count_against_the_page(monkeypatch, status):
    client = VisionOCRClient(base_url="http://vision.invalid", model="m")
    respond(monkeypatch, client, lambda request: httpx.Response(status, text="bad"))

    with pytest.raises(VisionOCRError) as raised:
        asyncio.run(client.ocr_image(b"img"))
    assert not isinstance(raised.value, VisionOCRUnavailableError)


def test_connection_failure_and_open_breaker_are_endpoint_outages(monkeypatch):
    client = VisionOCRClient(base_url="http://vision.invalid", model="m")

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    respond(monkeypatch, client, refuse)
    for _ in range(VisionOCRClient._max_failures):
        with pytest.raises(VisionOCRUnavailableError):
            asyncio.run(client.ocr_image(b"img"))

    with pytest.raises(VisionOCRUnavailableError, match="circuit breaker open"):
        asyncio.run(client.ocr_image(b"img"))


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectTimeout,
        httpx.PoolTimeout,
        httpx.WriteTimeout,
        httpx.WriteError,
        httpx.ReadError,
        httpx.RemoteProtocolError,
    ],
)
def test_lost_connections_are_endpoint_outages(monkeypatch, error):
    client = VisionOCRClient(base_url="http://vision.invalid", model="m")

    def unreachable(request):
        raise error("lost", request=request)

    respond(monkeypatch, client, unreachable)

    with pytest.raises(VisionOCRUnavailableError):
        asyncio.run(client.ocr_image(b"img"))


def test_a_page_that_takes_too_long_runs_out_of_attempts(monkeypatch):
    client = VisionOCRClient(base_url="http://vision.invalid", model="m")

    def stall(request):
        raise httpx.ReadTimeout("no response", request=request)

    respond(monkeypatch, client, stall)

    with pytest.raises(VisionOCRError) as raised:
        asyncio.run(client.ocr_image(b"img"))
    assert not isinstance(raised.value, VisionOCRUnavailableError)


def test_render_pages_maps_each_requested_page_to_its_image(monkeypatch):
    calls = []

    class FakePdf2image:
        @staticmethod
        def convert_from_path(path, dpi, first_page, last_page, fmt, timeout):
            calls.append((first_page, last_page, timeout))
            return [f"image {page}" for page in range(first_page, last_page + 1)]

    monkeypatch.setattr(ocr_mod, "_pdf2image", lambda: FakePdf2image)
    monkeypatch.setattr(ocr_mod, "_prepare_image", lambda img, *args: img.encode())
    monkeypatch.setattr(ocr_mod.settings, "ocr_timeout", 10)

    images = ocr_mod._render_pages(PDF, [9, 1, 2, 5, 6, 7], batch_size=2)

    assert images == {page: f"image {page}".encode() for page in (1, 2, 5, 6, 7, 9)}
    # Each call is bounded by the per-page timeout for every page it renders.
    assert calls == [(1, 2, 20), (5, 6, 20), (7, 7, 10), (9, 9, 10)]


def test_render_pages_matches_a_short_batch_page_by_page(monkeypatch):
    calls = []

    class FakePdf2image:
        @staticmethod
        def convert_from_path(path, dpi, first_page, last_page, fmt, timeout):
            calls.append((first_page, last_page))
            # Poppler skips page 2, so a batch comes back one image short.
            return [f"image {page}" for page in range(first_page, last_page + 1) if page != 2]

    monkeypatch.setattr(ocr_mod, "_pdf2image", lambda: FakePdf2image)
    monkeypatch.setattr(ocr_mod, "_prepare_image", lambda img, *args: img.encode())

    images = ocr_mod._render_pages(PDF, [1, 2, 3, 4], batch_size=4)

    assert images == {page: f"image {page}".encode() for page in (1, 3, 4)}
    assert calls == [(1, 4), (1, 1), (2, 2), (3, 3), (4, 4)]


def test_render_pages_leaves_out_pages_poppler_fails_on(monkeypatch):
    calls = []

    class FakePdf2image:
        @staticmethod
        def convert_from_path(path, dpi, first_page, last_page, fmt, timeout):
            calls.append((first_page, last_page))
            if first_page <= 2 <= last_page:
                raise RuntimeError("pdftoppm timed out")
            return [f"image {page}" for page in range(first_page, last_page + 1)]

    monkeypatch.setattr(ocr_mod, "_pdf2image", lambda: FakePdf2image)
    monkeypatch.setattr(ocr_mod, "_prepare_image", lambda img, *args: img.encode())

    images = ocr_mod._render_pages(PDF, [1, 2, 3, 4, 6], batch_size=4)

    assert images == {page: f"image {page}".encode() for page in (1, 3, 4, 6)}
    assert calls == [(1, 4), (1, 1), (2, 2), (3, 3), (4, 4), (6, 6)]


def test_a_page_poppler_keeps_failing_on_runs_out_of_attempts(vision, tmp_path, monkeypatch):
    class FakePdf2image:
        @staticmethod
        def convert_from_path(path, dpi, first_page, last_page, fmt, timeout):
            if first_page <= 2 <= last_page:
                raise RuntimeError("pdftoppm timed out")
            return [f"image {page}" for page in range(first_page, last_page + 1)]

    monkeypatch.setattr(ocr_mod, "_render_pages", ORIGINAL_RENDER_PAGES)
    monkeypatch.setattr(ocr_mod, "_pdf2image", lambda: FakePdf2image)
    monkeypatch.setattr(ocr_mod, "_prepare_image", lambda img, *args: img.encode())
    for _ in range(2):
        with pytest.raises(IncompleteOCRError):
            extract()

    result = extract()

    assert result.metadata["ocr_failed_pages"] == [2]
    assert sorted(set(vision.sent)) == [1, 3]


@pytest.mark.parametrize(("pages", "expected"), [(3, 3), (250, 200)])
def test_count_pages_caps_at_the_configured_maximum(monkeypatch, pages, expected):
    timeouts = []

    class FakePdf2image:
        @staticmethod
        def pdfinfo_from_path(path, timeout):
            timeouts.append(timeout)
            return {"Pages": pages}

    monkeypatch.setattr(ocr_mod, "_pdf2image", lambda: FakePdf2image)
    monkeypatch.setattr(ocr_mod.settings, "ocr_max_pages", 200)
    monkeypatch.setattr(ocr_mod.settings, "ocr_timeout", 10)

    assert ocr_mod._count_pages(PDF) == expected
    assert timeouts == [10]


def test_count_pages_rejects_an_empty_pdf(monkeypatch):
    class FakePdf2image:
        @staticmethod
        def pdfinfo_from_path(path, timeout):
            return {"Pages": 0}

    monkeypatch.setattr(ocr_mod, "_pdf2image", lambda: FakePdf2image)

    with pytest.raises(ExtractionError, match="No pages found"):
        ocr_mod._count_pages(PDF)
