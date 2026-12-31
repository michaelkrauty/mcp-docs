"""Compare what two readers find in the same text, and merge it.

Readers of PDFs, and OCR, differ in the words they find and in where they divide them.
"""

import re
import unicodedata
from bisect import bisect_left
from collections import Counter

# What pdfminer writes for the letters of a font that does not tell what they are
UNDECODED = re.compile(r"\(cid:\d+\)")


def _split(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", UNDECODED.sub(" ", text)).casefold()
    return re.findall(r"[^\W_]+", text)


def compare(text: str, other: str) -> tuple[Counter[str], Counter[str]]:
    """The words that only the one text has, and those that only the other one has.

    If a text has a word in parts, such as "e-mail" for "email", it does not lack it.
    It does the other way around, as nobody finds "mail" in "email".
    """
    first, second = _split(text), _split(other)
    only_first = Counter(first) - Counter(second)
    only_second = Counter(second) - Counter(first)
    return (
        only_first - _in_parts(only_first, second, only_second),
        only_second - _in_parts(only_second, first, only_first),
    )


def _in_parts(words: Counter[str], text: list[str], free: Counter[str]) -> Counter[str]:
    """Those words that a text has in parts next to each other, which must be free for that."""
    targets = sorted(words)
    divided: dict[tuple[str, ...], str] = {}
    for start in range(len(text)):
        joined = ""
        for end in range(start, len(text)):
            joined += text[end]
            place = bisect_left(targets, joined)
            nearest = targets[place] if place < len(targets) else ""
            if not free[text[end]] or not nearest.startswith(joined):
                break
            if nearest == joined:
                divided[tuple(text[start : end + 1])] = joined
    free = free.copy()
    found: Counter[str] = Counter()
    for division, word in divided.items():
        parts = Counter(division)
        times = min(words[word] - found[word], *(free[part] // parts[part] for part in parts))
        found[word] += times
        for part in parts:
            free[part] -= times * parts[part]
    return found


def _add_lines(text: str, words: Counter[str], other: str) -> str:
    """A text with the lines of another one that have these words."""
    lines, missing = [], words.copy()
    for line in other.split("\n"):
        present = _split(line)
        if any(missing[word] > 0 for word in present):
            lines.append(line)
            missing.subtract(present)
    return "\n\n".join(filter(None, [text, "\n".join(lines)]))


def merge(text: str, other: str) -> str:
    """Every word of two readings: that with more of its own, and lines of the other one."""
    only_text, only_other = compare(text, other)
    if not only_other:
        return text
    if only_other.total() > only_text.total():
        return _add_lines(other, only_text, text)
    return _add_lines(text, only_other, other)


def complete(text: str, other: str) -> str:
    """A text with the words of another reading, if it lacks many.

    A few always differ, for example where a font does not tell all of its letters.
    """

    def count(words: Counter[str]) -> int:
        return sum(number for word, number in words.items() if len(word) > 2)

    only_text, only_other = compare(text, other)
    few = max(5, count(Counter(_split(other))) // 10)
    if not only_other or (text.strip() and count(only_other) <= few):
        return text
    return _add_lines(text, only_other, other) if only_text else other
