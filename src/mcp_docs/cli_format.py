"""Output formatting for the docs command line interface."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from typing import Any, TextIO


def use_color(no_color_flag: bool, stream: TextIO) -> bool:
    """Use color on terminals unless disabled by the user or environment."""
    return not no_color_flag and not os.environ.get("NO_COLOR") and stream.isatty()


def clean_text(text: str) -> str:
    """Replace lone surrogates so output can be encoded as UTF-8."""
    return re.sub(r"[\ud800-\udfff]", "\ufffd", text)


def _safe(value: Any) -> Any:
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {_safe(key): _safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_safe(item) for item in value]
    return value


def _render(value: Any, color: bool, indent: int = 0) -> list[str]:
    """Render arbitrary operation payloads without hiding their fields."""
    prefix = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        if {"page_number", "bytes", "mime"} <= value.keys():
            size = ""
            if "width" in value and "height" in value:
                size = f"{value['width']}x{value['height']}, "
            destination = f" -> {value['out']}" if value.get("out") else ""
            return [
                f"{prefix}Page {value['page_number']}: {value['mime']}, "
                f"{size}{value['bytes']} bytes{destination}"
            ]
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
                text = str(item)
                parts = text.splitlines() or [""]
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
    return [f"{prefix}{value}"] if value is not None else []


class Printer:
    """Write operation results to stdout and optional status notes to stderr."""

    def __init__(
        self,
        *,
        fmt: str = "text",
        quiet: bool = False,
        color: bool = False,
        files_only: bool = False,
        out: TextIO | None = None,
        err: TextIO | None = None,
    ) -> None:
        self.fmt = fmt
        self.quiet = quiet
        self.color = color
        self.files_only = files_only
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr

    @property
    def is_json(self) -> bool:
        return self.fmt == "json"

    def note(self, message: str) -> None:
        if message and not self.quiet:
            self.err.write(clean_text(f"docs: {' '.join(message.split())}\n"))

    def json(self, payload: Any) -> None:
        text = json.dumps(
            _safe(payload), indent=2, ensure_ascii=False, allow_nan=False, default=str
        )
        self.out.write(clean_text(text) + "\n")

    def result(self, payload: Any) -> None:
        if self.is_json:
            self.json(payload)
            return
        if self.files_only:
            items = payload if isinstance(payload, list) else [payload]
            paths = dict.fromkeys(
                item["path"]
                for item in items
                if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]
            )
            for path in paths:
                self.out.write(clean_text(path) + "\n")
            return
        lines = _render(payload, self.color)
        if lines:
            self.out.write(clean_text("\n".join(lines)) + "\n")
