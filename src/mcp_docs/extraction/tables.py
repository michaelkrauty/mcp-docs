"""Render small tables verbatim and describe large ones in bounded space."""

import re
from collections import Counter, deque
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from mcp_docs.settings import settings

Row = list[str]
ReadRows = Callable[[Callable[[Row], None]], None]
_COLUMNS = 64
_CANDIDATES = 64
_SAMPLE = 3
_IDENTIFIER = re.compile(
    r"\b(id|code|account|acct|zip|postal|phone|sku|isbn|serial|identifier)(number|no)?\b", re.I
)
_NUMBER = re.compile(r"[+-]?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d{1,4})?")


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def markdown(rows: list[list[str]]) -> str:
    """Render a table with the first row as headers, padding ragged rows."""
    while rows and not any(cell.strip() for cell in rows[-1]):
        rows.pop()
    if not rows:
        return ""
    width = max(map(len, rows))

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(_cell(c) for c in cells + [""] * (width - len(cells))) + " |"

    lines = [line(rows[0]), line(["---"] * width)]
    lines.extend(line(row) for row in rows[1:])
    return "\n".join(lines)


def _clip(value: str, size: int) -> str:
    return value if len(value) <= size else value[: size - 3] + "..."


def _xls_size(value: str) -> int:
    """Allow for type inference and whitespace folding in the legacy converter."""
    value = value.strip()
    if value.isdigit():
        return len(value.lstrip("0") or "0")
    if _NUMBER.fullmatch(value):
        return len(value.split(".", 1)[0]) if "e" not in value.lower() else 1
    if value.endswith(" 00:00:00"):
        return len(value) - 9
    return len(" ".join(value.split()))


class _Column:
    def __init__(self, name: str) -> None:
        self.name = name
        self.filled = 0
        words = re.sub(r"([a-z])([A-Z])", r"\1 \2", name.replace("_", " "))
        self.kind = "text" if _IDENTIFIER.search(words) else ""
        self.counts: Counter[str] = Counter()
        self.recount = False
        self.low: Decimal | str
        self.high: Decimal | str

    def add(self, value: str) -> None:
        if not value:
            return
        self.filled += 1
        # Misra-Gries: retain frequent candidates even if the column starts
        # with millions of unique values. Count survivors exactly on replay.
        key = _clip(value, 96)
        self.counts[key] += 1
        if len(self.counts) > _CANDIDATES:
            self.recount = True
            self.counts = Counter({k: n - 1 for k, n in self.counts.items() if n > 1})
        if self.kind == "text":
            return
        item: Decimal | str
        if (
            len(value) <= 48
            and _NUMBER.fullmatch(value)
            and not (value.isdigit() and len(value) >= 10)
        ):
            kind, item = "number", Decimal(value)
        elif len(value) <= 35 and value[4:5] == "-":
            try:
                item = datetime.fromisoformat(value).date().isoformat()
            except ValueError:
                self.kind = "text"
                return
            kind = "date"
        else:
            self.kind = "text"
            return
        if not self.kind:
            self.kind, self.low, self.high = kind, item, item
        elif kind != self.kind:
            self.kind = "text"
        else:
            self.low, self.high = min(self.low, item), max(self.high, item)

    def describe(self, rows: int) -> str:
        if self.kind in {"date", "number"}:
            detail = f"{self.kind} {self.low} to {self.high}"
        else:
            top = ", ".join(f"{_clip(_cell(k), 48)} ({n})" for k, n in self.counts.most_common(4))
            detail = f"text: {top}" if top else self.kind or "empty"
        return f"- {self.name}: {detail}; {rows - self.filled} empty"


class _Table:
    """Track the exact Markdown length, including retroactive padding of ragged rows."""

    def __init__(self, legacy: bool) -> None:
        self.legacy = legacy
        self.buffer: list[Row] | None = None if legacy else []
        self.columns: list[_Column] = []
        self.first: list[Row] = []
        self.last: deque[Row] = deque(maxlen=_SAMPLE)
        self.width = self.widest = self.blanks = self.chars = self.count = 0

    def add(self, row: Row) -> None:
        self.widest = max(self.widest, len(row))
        if not any(value.strip() for value in row):
            self.blanks += 1
            return
        self.width = self.widest
        if self.legacy:
            # The XLS converter can shorten numbers and dates. Estimate
            # conservatively, then check its output near the limit.
            self.chars += sum(map(_xls_size, row))
        elif self.buffer is not None:
            row = [value.strip() for value in row]
            self.chars += sum(len(_cell(value)) for value in row)
            if self.size(len(self.buffer) + self.blanks + 1) <= settings.table_max_chars:
                self.buffer.extend([[]] * self.blanks)
                self.blanks = 0
                self.buffer.append(row)
                return
            for previous in self.buffer:
                self._sample(previous)
            self.buffer = None
        for _ in range(self.blanks):
            self._sample([])
        self.blanks = 0
        self._sample(row)

    def size(self, rows: int) -> int:
        # Each padded line adds 3 * width + 2 including its newline. The
        # separator adds another three characters per cell; no final LF.
        return self.chars + (rows + 1) * (3 * self.width + 2) + 3 * self.width - 1

    def _sample(self, row: Row) -> None:
        while len(self.columns) < min(self.width, _COLUMNS):
            j = len(self.columns)
            label = _cell(row[j]) if not self.count and j < len(row) else ""
            self.columns.append(_Column(_clip(label, 80) or f"Column {j + 1}"))
        if self.count:
            for column, value in zip(self.columns, row, strict=False):
                column.add(value.strip())
        sample = [_clip(v.strip(), 48) for v in row[:12]]
        if self.count <= _SAMPLE:
            self.first.append(sample)
        else:
            self.last.append(sample)
        self.count += 1

    def profile(self, read: ReadRows, name: str) -> str:
        recount = [
            (i, c.counts) for i, c in enumerate(self.columns) if c.kind == "text" and c.recount
        ]
        if recount:
            for _, counts in recount:
                for key in counts:
                    counts[key] = 0
            header = True

            def visit(row: Row) -> None:
                nonlocal header
                if header:
                    header = False
                    return
                for i, counts in recount:
                    if i < len(row) and (value := _clip(row[i].strip(), 96)) in counts:
                        counts[value] += 1

            read(visit)
        rows = self.count - 1
        lines = [
            f"Table profile: {name} ({rows} data rows, {self.width} columns)",
            "The other rows are not searchable; open the original file to read them.",
        ]
        lines.extend(c.describe(rows) for c in self.columns)
        if self.width > _COLUMNS:
            lines.append(f"Showing the first {_COLUMNS} columns only.")
        lines.extend(["First and last rows:", markdown([*self.first, *self.last])])
        return "\n".join(lines)


def render_table(
    path: Path, read: ReadRows, sheet: str = "", legacy: Callable[[], str] | None = None
) -> tuple[str, bool]:
    table = _Table(legacy is not None)
    read(table.add)
    if table.buffer is not None:
        if table.buffer:
            # A blank interior row can be the widest one.
            table.buffer[0].extend([""] * (table.width - len(table.buffer[0])))
        return markdown(table.buffer), False
    if legacy and (not table.count or table.size(table.count) <= settings.table_max_chars):
        text = legacy()
        if len(text) <= settings.table_max_chars:
            return text, False
    return table.profile(read, f"{path.name} / {sheet}" if sheet else path.name), True
