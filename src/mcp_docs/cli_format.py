"""Text and JSON output of the docs command."""

from __future__ import annotations

import os
import sys
from typing import Any, TextIO

from vector_core.cli_utils import emit_error, emit_json, sanitize_terminal_text


def use_color(no_color_flag: bool, stream: TextIO) -> bool:
    """Use color on terminals unless disabled by the user or environment."""
    return not no_color_flag and not os.environ.get("NO_COLOR") and stream.isatty()


def _render(value: Any, color: bool, indent: int = 0) -> list[str]:
    """Render arbitrary operation payloads without hiding their fields."""
    prefix = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        if {"page_number", "bytes", "mime", "out"} <= value.keys():
            size = f"{value['width']}x{value['height']}, " if "width" in value else ""
            summary = f"Page {value['page_number']}: {value['mime']}, {size}{value['bytes']} bytes"
            return [f"{prefix}{summary} -> {sanitize_terminal_text(value['out'])}"]
        if value.get("point_type") in {"doc_image", "doc_page"}:
            page = value.get("page_number")
            lines.append(f"{prefix}[visual p.{page}]" if page is not None else f"{prefix}[visual]")
        for key, raw in value.items():
            item = raw
            label = f"\033[1m{key}\033[0m" if color else key
            if isinstance(item, list) and all(isinstance(x, str) for x in item):
                item = ", ".join(item)
            if isinstance(item, dict | list | tuple):
                if item:
                    lines.append(f"{prefix}{label}:")
                    lines.extend(_render(item, color, indent + 2))
            elif item is not None:
                parts = sanitize_terminal_text(str(item)).splitlines() or [""]
                lines.append(f"{prefix}{label}: {parts[0]}")
                lines.extend(f"{prefix}  {part}" for part in parts[1:])
        return lines
    if isinstance(value, list | tuple):
        lines = []
        for item in value:
            rendered = _render(item, color, indent)
            if rendered:
                if lines:
                    lines.append("")
                lines.extend(rendered)
        return lines
    return [f"{prefix}{sanitize_terminal_text(str(value))}"] if value is not None else []


class Printer:
    """Write operation results to stdout and optional status notes to stderr."""

    def __init__(
        self,
        *,
        json_output: bool = False,
        quiet: bool = False,
        color: bool = False,
        files_only: bool = False,
    ) -> None:
        self.json_output = json_output
        self.quiet = quiet
        self.color = color
        self.files_only = files_only

    def note(self, message: str) -> None:
        if not self.quiet:
            text = sanitize_terminal_text(" ".join(message.split()))
            print(f"docs: {text}", file=sys.stderr, flush=True)

    def result(self, payload: dict) -> None:
        """Print a result, or the items of a list of results, with failed ones on stderr."""
        if self.json_output:
            emit_json(payload)
            return
        rows = payload["results"] if "results" in payload else [payload]
        for part in [payload, *rows] if "results" in payload else rows:
            for message in part.get("notes", []):
                self.note(message)
        failed = [row for row in rows if "error" in row]
        done = [
            {key: value for key, value in row.items() if key != "notes"}
            for row in rows
            if "error" not in row
        ]
        if self.files_only:
            lines = list(dict.fromkeys(sanitize_terminal_text(row["path"]) for row in done))
        else:
            lines = _render(done, self.color)
        if lines:
            print("\n".join(lines))
        for row in failed:
            emit_error(row["error"]["code"], f"{row['target']}: {row['error']['message']}")
