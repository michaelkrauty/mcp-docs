"""Table budgets apply to rendered characters, independently for each sheet."""

from datetime import datetime
from pathlib import Path

import pytest
import xlwt
from openpyxl import Workbook

from mcp_docs.extraction.office import extract_xlsx
from mcp_docs.extraction.text import extract_csv
from mcp_docs.settings import settings


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-16-be", "utf-32", "cp1252"])
def test_exact_table_limit(tmp_path, monkeypatch, encoding):
    path = tmp_path / "ledger.csv"
    path.write_bytes('a,b\r"x|y","hi,\rJosé"\r,,,\r1\r,,,,\r'.encode(encoding))
    expected = (
        "| a | b |  |  |\n| --- | --- | --- | --- |\n"
        "| x\\|y | hi, José |  |  |\n|  |  |  |  |\n| 1 |  |  |  |"
    )
    monkeypatch.setattr(settings, "table_max_chars", len(expected))
    assert extract_csv(path).text == expected
    monkeypatch.setattr(settings, "table_max_chars", len(expected) - 1)
    text = extract_csv(path).text
    assert "ledger.csv (3 data rows, 4 columns)" in text
    assert "hi, José" in text and "not searchable" in text


def test_streamed_profile(tmp_path, monkeypatch):
    path = tmp_path / "sales.csv"
    with path.open("w") as f:
        f.write("Day,Amount,Account Number,Region,Name,Notes\n")
        for i in range(200):
            name = f"Unique{i}" if i < 100 else "Central"
            f.write(f"2025-02-{1 + i % 28:02},{i - 50}.50,123456,001,{name}\n")
        f.write("2026-01-01,,,,," + "a" * 200_000 + "\n")
    monkeypatch.setattr(settings, "table_max_chars", 500)

    def no_read(*args):
        pytest.fail("CSV extraction must not read the entire file")

    monkeypatch.setattr(Path, "read_bytes", no_read)
    monkeypatch.setattr(Path, "read_text", no_read)
    content = extract_csv(path)
    assert content.profiled_tables == 1
    text = content.text
    assert "Day: date 2025-02-01 to 2026-01-01" in text
    assert "Amount: number -50.50 to 149.50; 1 empty" in text
    assert "Account Number: text: 123456 (200)" in text
    assert "Region: text: 001 (200)" in text
    assert "Name: text: Central (100)" in text
    assert "200 empty" in text and len(text) < 2000
    assert "Unique0" in text and "Unique59" not in text and "149.50" in text


def test_sheet_budget(tmp_path, monkeypatch):
    path = tmp_path / "regions.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "West"
    sheet.append(["Location", "Cost"])
    for i in range(100):
        sheet.append(["Montreal", i])
    small = book.create_sheet("East")
    small.append(["Code"])
    small.append(["00123"])
    book.save(path)
    monkeypatch.setattr(settings, "table_max_chars", 100)
    content = extract_xlsx(path)
    assert content.profiled_tables == 1
    assert "regions.xlsx / West (100 data rows, 2 columns)" in content.text
    assert "Montreal (100)" in content.text
    assert content.text.endswith("\n\n## East\n| Code |\n| --- |\n| 00123 |")


def test_old_workbook(tmp_path, monkeypatch, capfd):
    path = tmp_path / "stock.xls"
    book = xlwt.Workbook()
    sheet = book.add_sheet("Stock")
    for i, name in enumerate(["Code", "Count", "Price", "Day", "Hour", "Open", "Note"]):
        sheet.write(0, i, name)
    sheet.write(1, 0, "00123")
    sheet.write(1, 1, 7)
    sheet.write(1, 2, 0.25)
    sheet.write(1, 3, datetime(2026, 2, 3), xlwt.easyxf(num_format_str="YYYY-MM-DD"))
    sheet.write(1, 4, 0.5, xlwt.easyxf(num_format_str="HH:MM"))
    sheet.write(1, 5, True)
    sheet.write(2, 0, "NA")
    sheet.write(2, 1, 12345678901)
    sheet.write(2, 6, "a|b")
    log = book.add_sheet("Log")
    for i in range(101):
        log.write(i, 0, "Montreal" if i else "City")
    book.save(str(path))
    stock = (
        "## Stock\n"
        "| Code | Count | Price | Day | Hour | Open | Note |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| 00123 | 7 | 0.25 | 2026-02-03 00:00:00 | 12:00:00 | True |  |\n"
        "| NA | 12345678901 |  |  |  |  | a\\|b |\n\n"
        "## Log\n"
    )
    content = extract_xlsx(path)
    assert content.text == stock + "| City |\n| --- |" + "\n| Montreal |" * 100
    assert content.profiled_tables == 0
    monkeypatch.setattr(settings, "table_max_chars", 250)
    content = extract_xlsx(path)
    profile = "Table profile: stock.xls / Log (100 data rows, 1 columns)"
    assert content.text.startswith(stock + profile)
    assert "Montreal (100)" in content.text and content.profiled_tables == 1
    assert not capfd.readouterr().out
