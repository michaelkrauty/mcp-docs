"""The text of PDFs: complete, and with the beginning of each page."""

import gc
import re
import threading
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NumberObject,
    TextStringObject,
)

from mcp_docs.extraction import extract_content, ocr, pdf
from mcp_docs.extraction.markitdown_extractor import (
    extract_pdf_text_markitdown,
    extract_text_markitdown,
)
from mcp_docs.extraction.pdf import extract_pdf, update_text
from mcp_docs.indexing.visuals import pdf_page_count
from mcp_docs.settings import settings

FONT = DictionaryObject(
    {
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    }
)
FONTS = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): FONT})})
Words = list[tuple[int, int, str]]


def draw(words: Words | bytes) -> DecodedStreamObject:
    """Page content with words at these places, or as given."""
    content = DecodedStreamObject()
    if not isinstance(words, bytes):
        shown = (f"BT /F1 9 Tf {x} {y} Td ({text}) Tj ET\n" for x, y, text in words)
        words = "".join(shown).encode()
    content.set_data(words)
    return content


def write_pdf(path: Path, *pages: Words | bytes) -> Path:
    writer = PdfWriter()
    for words in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = FONTS
        page[NameObject("/Contents")] = writer._add_object(draw(words))
    writer.write(path)
    return path


def annotate(path: Path, number: int, *annotations: dict) -> Path:
    """Give a page of a PDF these annotations. Their values are PDF objects or strings."""

    def convert(value):
        if isinstance(value, dict):
            return DictionaryObject({NameObject(k): convert(v) for k, v in value.items()})
        if isinstance(value, list):
            return ArrayObject(map(convert, value))
        if isinstance(value, int):
            return NumberObject(value)
        return NameObject(value) if value.startswith("/") else TextStringObject(value)

    writer = PdfWriter(clone_from=path)
    added = ArrayObject(writer._add_object(convert(annotation)) for annotation in annotations)
    for reference in added:
        rectangle = ArrayObject(map(FloatObject, (50, 50, 200, 70)))
        reference.get_object()[NameObject("/Rect")] = rectangle
    writer.pages[number - 1][NameObject("/Annots")] = added
    writer.write(path)
    return path


def field(label: str, value, **more) -> dict:
    """A form field for annotate()."""
    return {"/Subtype": "/Widget", "/FT": "/Tx", "/T": label, "/V": value} | {
        f"/{key}": item for key, item in more.items()
    }


def comment(text: str) -> dict:
    return {"/Subtype": "/Text", "/Contents": text}


def prose(name: str) -> Words:
    return [
        (50, 740 - 20 * line, f"{name} line {line} has enough words to count as text here.")
        for line in range(8)
    ]


def table(name: str) -> Words:
    rows = [("Name", "Amount", "Date", "Place")]
    rows += [(f"{name}{i}", f"{i}00", f"2026-0{i}-01", f"town{i}") for i in range(1, 8)]
    return [
        (50 + 130 * column, 740 - 20 * row, cell)
        for row, cells in enumerate(rows)
        for column, cell in enumerate(cells)
    ]


def pages_of(content) -> list[str]:
    """The text of each page, as told by the beginnings."""
    assert content.page_starts
    return [page.strip() for page in pdf.cut_pages(content.text, content.page_starts)]


def hide_page(path: Path, number: int) -> None:
    """Take a page out of a PDF's table of references, though it is still in the file."""
    data = path.read_bytes()
    reference = PdfReader(BytesIO(data)).pages[number - 1].indirect_reference
    assert reference is not None
    hidden = reference.idnum
    match = re.search(rb"\nxref\n0 (\d+)\s+((?:\d{10} \d{5} [nf]\s*\n)+)trailer", data)
    assert match is not None
    entries = match[2].splitlines(keepends=True)
    assert len(entries) == int(match[1])
    parts = b"0 %d\n" % hidden, b"%d %d\n" % (hidden + 1, len(entries) - hidden - 1)
    references = parts[0] + b"".join(entries[:hidden]) + parts[1] + b"".join(entries[hidden + 1 :])
    path.write_bytes(
        data[: match.start()] + b"\nxref\n" + references + data[match.end() - len(b"trailer") :]
    )


@pytest.mark.parametrize("layout", [prose, table])
def test_pages(tmp_path, layout):
    path = write_pdf(tmp_path / "a.pdf", layout("Apple"), [], layout("Cherry"), layout("Date"))
    content = extract_content(path)
    assert content.text == extract_text_markitdown(path)
    with path.open("rb") as file:
        # Form feeds separate pages only without tables.
        assert bool(extract_pdf_text_markitdown(file)[1]) == (layout is prose)
    first, empty, third, fourth = pages_of(content)
    assert not empty
    for page, name in ((first, "Apple"), (third, "Cherry"), (fourth, "Date")):
        assert page.startswith("| Name" if layout is table else name) and f"{name}" in page
        assert not {"Apple", "Cherry"} - {name} & set(re.findall("[A-Z][a-z]+", page))
    assert update_text(path, content.text, 4) == (content.text, content.page_starts)


def test_a_page_begins_after_a_number_that_markitdown_joins_with_it(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", [(50, 700, "Margin"), (50, 675, ".125")], prose("History"))
    content = extract_pdf(path)
    assert ".125 History" in content.text
    first, second = pages_of(content)
    assert first.endswith(".125") and second.startswith("History")
    assert update_text(path, content.text, 2) == (content.text, content.page_starts)


@pytest.mark.parametrize("layout", [prose, table])
def test_pages_missing_from_the_table_of_references(tmp_path, layout):
    path = write_pdf(tmp_path / "a.pdf", layout("Apple"), layout("Banana"), layout("Cherry"))
    expected = extract_content(path)
    hide_page(path, 2)
    older = extract_text_markitdown(path)
    assert "Banana" not in older
    content = extract_content(path)
    assert (content.text, content.page_starts) == (expected.text, expected.page_starts)
    assert content.page_count == 3
    assert update_text(path, older, 3) is None  # It has to be extracted again.


def test_a_pdf_that_cannot_be_repaired_keeps_the_text_that_was_found(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"), prose("Cherry"))
    hide_page(path, 2)
    monkeypatch.setattr(PdfWriter, "write", MagicMock(side_effect=ValueError("no")))
    content = extract_content(path)
    assert (content.text, content.page_starts) == (extract_text_markitdown(path), [])


@pytest.mark.parametrize("count", [1, 2, 4])
def test_wrong_number_of_pages_in_an_encrypted_pdf(tmp_path, count):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"), prose("Cherry"))
    writer = PdfWriter(clone_from=path)
    writer.encrypt("", owner_password="owner")
    writer.write(path)
    data = path.read_bytes()
    assert data.count(b"/Count 3") == 1
    path.write_bytes(data.replace(b"/Count 3", b"/Count %d" % count))
    content = extract_content(path)
    assert content.page_count == pdf_page_count(path) == 3
    assert [page.split()[0] for page in pages_of(content)] == ["Apple", "Banana", "Cherry"]
    older = extract_text_markitdown(path)
    assert update_text(path, older, count) == (content.text, content.page_starts)


def test_text_in_a_figure(tmp_path):
    """MarkItDown runs the words of a figure together."""
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), b"/X1 Do", prose("Cherry"))
    writer = PdfWriter(clone_from=path)
    figure = draw([(x, y, text.rstrip(".")) for x, y, text in prose("Banana")])
    figure |= {
        NameObject("/Type"): NameObject("/XObject"),
        NameObject("/Subtype"): NameObject("/Form"),
        NameObject("/BBox"): ArrayObject(map(NumberObject, (0, 0, 612, 792))),
        NameObject("/Resources"): FONTS,
    }
    objects = DictionaryObject({NameObject("/X1"): writer._add_object(figure)})
    writer.pages[1][NameObject("/Resources")] = DictionaryObject({NameObject("/XObject"): objects})
    writer.write(path)

    older = extract_text_markitdown(path)
    assert "hereBanana line" in older
    content = extract_content(path)
    assert [page.count("\nBanana line") for page in pages_of(content)] == [0, 7, 0]
    assert "hereBanana" not in content.text
    assert update_text(path, older, 3) == (content.text, content.page_starts)


def test_words_that_only_pdfium_finds_are_added(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"), prose("Cherry"))
    plain = extract_content(path)
    printed = pdf._printed_pages(path)
    assert len(printed) == 3 and "Banana line 0" in printed[1]
    printed[0] = printed[0].replace("Apple line", "Appleline")  # Not a missing word
    printed[1] = "\n".join(["Banana line 1", *(f"Only pdfium{i} found it" for i in range(30))])
    monkeypatch.setattr(pdf, "_printed_pages", lambda path: printed)
    content = extract_content(path)
    first, second, third = pages_of(plain)
    assert pages_of(content) == [first, f"{second}\n\n{printed[1]}", third]


@pytest.mark.parametrize(
    "words",
    [
        b"BT /F1 12 Tf 50 650 Td [(12) -120 (35) -120 (16) -120 (32) -120 (44)] TJ ET",
        b"BT /F1 12 Tf 1.6 Tc 50 700 Td (ACCOUNTS AND INCOME FOR THE FIRST QUARTER) Tj ET\n"
        b"BT /F1 12 Tf 0 Tc 50 650 Td [(Routing) -120 (number) -120 (556123)] TJ ET",
    ],
)
def test_words_that_pdfium_joins_stay_apart(tmp_path, words):
    path = write_pdf(tmp_path / "a.pdf", words)
    text = extract_pdf(path).text
    assert "12 35 16 32 44" in text or "Routing number 556123" in text
    assert "INCOME" in text or "ACCOUNTS" not in text


def test_undecoded_letters_are_left_out(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"))
    clean = extract_pdf(path)
    garbage = "(cid:52)(cid:71) (cid:3)"

    def convert(file):
        text, pages = extract_pdf_text_markitdown(file)
        return text.replace("Banana line 3", garbage), [
            page.replace("Banana line 3", garbage) for page in pages
        ]

    monkeypatch.setattr(pdf, "extract_pdf_text_markitdown", convert)
    monkeypatch.setattr(pdf, "_printed_pages", lambda path: [])
    content = extract_pdf(path)
    assert content.text == clean.text.replace("Banana line 3", " ")
    garbled = "(cid:9) 123(cid:7)(cid:8)456 (cid:9)\n(cid:5)Item"
    assert pdf._decode(garbled, set()) == " 123 456 \nItem"
    assert content.page_starts == clean.page_starts
    # An older release kept them. That is no reason to embed a text again if there are few.
    older = clean.text.replace("Banana line 3", garbage)
    updated = update_text(path, older, 2)
    assert updated is not None and updated[0] == older
    assert update_text(path, older + garbage * 9, 2) is None


def test_text_that_looks_like_undecoded_letters(tmp_path):
    path = write_pdf(
        tmp_path / "a.pdf", prose("Apple"), [(50, 740, r"\(cid:12345\)")], prose("Pear")
    )
    content = extract_pdf(path)
    assert content.text == extract_text_markitdown(path)
    assert pages_of(content)[1] == "(cid:12345)"
    assert update_text(path, content.text, 3) == (content.text, content.page_starts)


def test_ligatures_do_not_hide_a_word(tmp_path):
    path = write_pdf(
        tmp_path / "a.pdf", prose("Apple"), [(50, 700, r"Con\256rmation of a \257ight")]
    )
    older = extract_text_markitdown(path)
    assert "Con\ufb01rmation of a \ufb02ight" in older
    content = extract_pdf(path)
    assert pages_of(content)[1] == "Confirmation of a flight"
    assert update_text(path, older, 2) == (content.text, content.page_starts)


def test_what_was_entered_on_a_page_follows_its_text(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"))
    plain = extract_content(path)
    signature = {"/Type": "/Sig", "/Name": "ROE.JANE", "/M": "D:20240105120000-07'00'"}
    annotate(
        path,
        1,
        field("bad", "", Parent="not a field"),
        field("name", "Jane Roe", TU="Full name"),
        {"/Subtype": "/Widget", "/Parent": field("City", "Springfield")},
        field("Colors", ["red", "blue"]),
        field("Place", "/Office", FT="/Btn", AS="/Office"),
        field("Employed", "/Off", FT="/Btn", AS="/Off"),
        field("Remarks", "Confirmed", AS="/N"),
        field("Fax", ""),
        field("Total", "secret", F=2),
        field("Signature", signature),
        comment("Received in the mail"),
        {"/Subtype": "/Link", "/Contents": "elsewhere"},
    )
    entries = """Full name: Jane Roe
City: Springfield
Colors: red, blue
Place: Office
Remarks: Confirmed
Signed by ROE.JANE on 2024-01-05
Received in the mail"""
    content = extract_content(path)
    first, second = pages_of(plain)
    assert pages_of(content) == [f"{first}\n\n{entries}", second]
    assert content.word_count == plain.word_count
    # An older release left it out.
    assert update_text(path, plain.text, 2) == (content.text, content.page_starts)
    assert update_text(path, content.text, 2) == (content.text, content.page_starts)


@pytest.mark.parametrize(
    ("button", "entry"),
    [
        ({"V": "/Yes", "AS": "/Yes"}, "Plan: Yes"),
        ({"V": "/Gold"}, "Plan: Gold"),
        ({"V": "/Gold", "AS": "/Silver"}, "Plan: Gold"),
        ({"V": "/Off", "AS": "/Off"}, ""),
        ({"AS": "/Off"}, ""),
        ({"AS": "/On"}, "Plan: On"),
    ],
)
def test_buttons(tmp_path, button, entry):
    values = {f"/{key}": value for key, value in button.items()}
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"))
    annotate(path, 1, {"/Subtype": "/Widget", "/FT": "/Btn", "/T": "Plan"} | values)

    assert extract_content(path).text.rpartition("here.")[2].strip() == entry


def test_only_the_chosen_one_of_several_buttons_counts(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"))
    group = {"/FT": "/Btn", "/T": "Status", "/V": "/2", "/Kids": ["/a", "/b", "/c"]}
    buttons = [
        {"/Subtype": "/Widget", "/Parent": group, "/TU": label, "/AS": state}
        for label, state in (("Single", "/Off"), ("Married", "/2"), ("Widowed", "/Off"))
    ]
    annotate(path, 1, *buttons)
    assert extract_content(path).text.rpartition("here.")[2].strip() == "Married: 2"
    single = {"/FT": "/Btn", "/T": "Terms", "/V": "/Accepted", "/Kids": ["/a"]}
    annotate(path, 1, {"/Subtype": "/Widget", "/Parent": single})
    assert extract_content(path).text.rpartition("here.")[2].strip() == "Terms: Accepted"


def test_entries_and_text_stay_apart(tmp_path):
    """Nothing separated these pages, as one of them was empty."""
    path = write_pdf(
        tmp_path / "a.pdf", [(50, 700, "Former ID: 123456"), (50, 675, ".678")], [], []
    )
    annotate(path, 1, field("ID", "123"))
    annotate(path, 3, field("Paid", "yes"))
    assert pages_of(extract_content(path)) == [
        "Former ID: 123456\n\n.678\n\nID: 123",
        "",
        "Paid: yes",
    ]
    path = write_pdf(
        tmp_path / "b.pdf", [(50, 700, "Margin"), (50, 675, ".678")], [], prose("Apple")
    )
    annotate(path, 2, field("Office", "Berlin"))
    first, second, third = pages_of(extract_content(path))
    assert (first, second) == ("Margin\n\n.678", "Office: Berlin")
    assert third.startswith("Apple line 0")


def ocr_result(*pages: str) -> ocr._OCRResult:
    return ocr._OCRProgress(len(pages), pages=dict(enumerate(pages, 1))).to_result(exhausted=False)


@pytest.mark.parametrize("pages", [["A scanned statement"], ["A scanned statement", "", "Its end"]])
def test_scan_with_a_comment(tmp_path, monkeypatch, pages):
    path = write_pdf(tmp_path / "scan.pdf", *[[]] * (len(pages) + 1))
    note = "Confirm this before releasing it, pending a review with the warehouse and the managers."
    annotate(path, 1, comment(note))
    annotate(path, len(pages) + 1, comment("Beyond the limit of OCR"))
    result = ocr_result(*pages).content
    older = result.text
    monkeypatch.setattr(settings, "ocr_vision_url", "offline://test")
    monkeypatch.setattr(ocr, "extract_scanned_pdf_sync", lambda path: result)
    content = extract_content(path)
    found = pages_of(content)
    assert found[0].endswith(f"{pages[0]}\n\n{note}") and pages[-1] in found[len(pages) - 1]
    assert found[-1] == "Beyond the limit of OCR"
    # A text of an older release is completed without OCR.
    monkeypatch.setattr(settings, "ocr_vision_url", "")
    assert update_text(path, older, len(pages)) == (content.text, content.page_starts)


def test_an_entry_that_ocr_has_read_is_not_repeated(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "form.pdf", [(50, 700, "Recipient")])
    annotate(path, 1, field("Recipient", "Jane Roe"), field("Sender", "John Doe"))
    read = "Recipient Jane Roe\nSender: JohnDoe"
    monkeypatch.setattr(ocr, "_load_from_cache", lambda key: ocr_result(read))
    assert extract_content(path).text == f"{read}\n\nSender: John Doe"
    assert update_text(path, read, 1) == (f"{read}\n\nSender: John Doe", [0])


@pytest.mark.parametrize("second", ["", "Second"])
def test_ocr_text_that_quotes_a_page_header(tmp_path, monkeypatch, second):
    entry = ocr_result("Example:\n\n--- Page 2 ---\n\nQuotation", second, "Last")
    found = pages_of(entry.content)
    assert found[0].endswith("Quotation") and found[1].endswith(second)
    assert found[2].endswith("Last")
    # The text of an older release is kept, though it does not tell the pages apart.
    path = write_pdf(tmp_path / "scan.pdf", [], [], [])
    updated = update_text(path, entry.content.text, 3)
    assert updated is not None and updated[0] == entry.content.text
    # The cache of OCR knows them.
    monkeypatch.setattr(ocr, "_load_from_cache", lambda key: entry)
    assert update_text(path, entry.content.text, 3) == (
        entry.content.text,
        entry.content.page_starts,
    )


def test_finished_ocr_is_used_without_an_endpoint(tmp_path, monkeypatch):
    label = "Put this label on the outside of the parcel"
    path = write_pdf(tmp_path / "scan.pdf", [(50, 700, label)])
    assert extract_content(path).text.strip() == label
    # A single number can be all that matters.
    monkeypatch.setattr(ocr, "_load_from_cache", lambda key: ocr_result(f"{label}\nAP489102"))
    content = extract_content(path)
    assert (content.text, content.extraction_method) == (f"{label}\nAP489102", "ocr")
    failed = ocr._OCRProgress(1, attempts={1: 9}).to_result(exhausted=True)
    monkeypatch.setattr(ocr, "_load_from_cache", lambda key: failed)
    assert extract_content(path).text.strip() == label


@pytest.fixture
def scanned(tmp_path, monkeypatch):
    """Extract a scan with what PDFium finds on its pages, and what OCR reads there, or fails."""
    path = write_pdf(tmp_path / "scan.pdf", [(50, 700, "Received")], [])

    def extract(printed: list[str], read: list[str] | None):
        monkeypatch.setattr(pdf, "_printed_pages", lambda path: printed)
        monkeypatch.setattr(settings, "ocr_vision_url", "offline://test")
        recognize = MagicMock(side_effect=OSError("down"))
        if read is not None:
            recognize = MagicMock(side_effect=lambda path: ocr_result(*read).content)
        monkeypatch.setattr(ocr, "extract_scanned_pdf_sync", recognize)
        content = extract_content(path)
        recognize.assert_called_once()
        return content

    return extract


LABELS = "\n".join(f"label{number}" for number in range(20))


def test_text_that_only_pdfium_reads_is_enough_without_ocr(scanned):
    content = scanned([f"Received\n{LABELS}", LABELS], None)
    assert pages_of(content) == [f"Received\n{LABELS}", LABELS]
    assert (content.word_count, content.unread_pages) == (41, [1, 2])


def test_exact_text_is_better_than_ocr_that_adds_nothing(scanned):
    printed = [f"Received\n{LABELS}", LABELS]
    content = scanned(printed, [f"Received {LABELS}".replace("\n", " "), LABELS])
    assert pages_of(content) == printed
    assert (content.extraction_method, content.unread_pages) == ("", [])


@pytest.mark.parametrize("second", [["and more"], [""], []])
def test_ocr_and_the_file_complete_each_other(scanned, second):
    """OCR can leave out what is printed on a form, or end before the last page."""
    content = scanned([f"Received\n{LABELS}", "Last page"], ["Written by hand", *second])
    first, last = pages_of(content)
    assert first.endswith(f"Received\n{LABELS}\n\nWritten by hand")
    assert last.endswith("Last page\n\nand more" if "and more" in second else "Last page")
    assert (content.extraction_method, content.page_count) == ("ocr", 2)
    assert content.unread_pages == ([] if any(second) else [2])


def test_ocr_tells_what_it_has_read_even_if_the_pages_of_the_file_are_unknown(scanned, monkeypatch):
    monkeypatch.setattr(pdf, "_page_starts", lambda text, letters: [])
    content = scanned([], ["Written by hand", ""])
    assert content.text == "--- Page 1 ---\n\nReceived\n\nWritten by hand"
    assert (content.page_starts, content.unread_pages) == ([], [2])


def test_undecoded_letters_do_not_make_a_scan_a_text(scanned, monkeypatch):
    """What takes their place separates words, which are one too few for two pages here."""
    garbled = LABELS.replace("label1\n", "label1(cid:4):") + "\n\n\f"
    monkeypatch.setattr(
        pdf, "extract_pdf_text_markitdown", lambda file: (garbled, garbled.split("\f"))
    )
    content = scanned([], ["Forty chairs", ""])
    words = LABELS.replace("label1\n", "label1 :")
    assert pages_of(content)[0].endswith(f"{words}\n\nForty chairs")
    assert content.extraction_method == "ocr"


def test_ocr_text_tells_where_pages_begin():
    text = ocr_result("one", "", "three", "").content.text
    starts = ocr.merged_page_starts(text, 4)
    headers = [text[start:][:14] for start in starts]
    assert headers == ["--- Page 1 ---", "--- Page 3 ---", "--- Page 3 ---", ""]
    assert ocr.merged_page_starts("only", 1) == [0] and ocr.merged_page_starts("", 3) == [0, 0, 0]
    assert ocr.merged_page_starts("something else", 2) == []
    assert ocr.merged_page_starts(text.replace("Page 3", "Page 1"), 4) == []


def test_text_of_an_older_release(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"))
    content = extract_content(path)
    # Its order can differ within a page, as pdfminer sorts some lines by chance.
    lines = content.text.replace("\f", "").split("\n")
    lines[0], lines[2] = lines[2], lines[0]
    updated = update_text(path, "\n".join(lines), 2)
    assert updated is not None and updated[0] == "\n".join(lines)
    assert updated[0][updated[1][1] :].startswith("Banana line 0")


def test_pdfium_objects_are_closed_by_the_thread_that_uses_them(tmp_path, monkeypatch):
    """PDFium must not be used by two threads at once, not even by a garbage collector."""
    import pypdfium2.raw

    path = write_pdf(tmp_path / "a.pdf", *[prose("Apple")] * 5)
    closed = []
    for name in ("FPDFText_ClosePage", "FPDF_ClosePage"):
        original = getattr(pypdfium2.raw, name)

        def close(handle, original=original, name=name):
            closed.append((name, threading.get_ident(), pdf._PDFIUM.locked()))
            return original(handle)

        monkeypatch.setattr(pypdfium2.raw, name, close)
    gc.disable()
    try:
        assert len(pdf._printed_pages(path)) == 5
        assert closed.count(("FPDFText_ClosePage", threading.get_ident(), True)) == 5
        assert len(closed) == 10
    finally:
        gc.enable()
