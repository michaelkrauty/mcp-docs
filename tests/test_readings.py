"""Comparing what two readers find in the same text, and joining it."""

import random
from collections import Counter

import pytest

from mcp_docs.extraction.readings import compare, complete, join


@pytest.mark.parametrize(
    ("text", "other", "only_text", "only_other"),
    [
        ("Unpaid invoice", "UNPAID\ninvoice", "", ""),
        ("Unpaid invoice", "Unpaid invoice PAID", "", "paid"),
        ("Total: 12. Total: 12.", "Total: 12", "total 12", ""),
        # Who looks for a part does not find the whole word.
        ("Ship AB-15000", "Ship AB15000", "ab 15000", ""),
        ("one two", "onetwo onetwo", "one two", "onetwo"),
        ("one two one two", "onetwo onetwo", "one one two two", ""),
        ("12 34 56", "123 456", "12 34 56", "123 456"),
        ("Bank no. Bank fee. Tax no.", "Bankno bankno", "bank bank fee no no tax", "bankno"),
        ("\ufb01le (cid:12)name", "file name", "", ""),
        ("", "", "", ""),
    ],
)
def test_compare(text, other, only_text, only_other):
    expected = Counter(only_text.split()), Counter(only_other.split())
    assert compare(text, other) == expected
    assert compare(other, text) == expected[::-1]


def test_joined_texts_lack_nothing():
    draw = random.Random(1)
    words = "paid unpaid e mail email 12 34 1234 ab ab12 to tal total a b c abc bc due".split()

    def text() -> str:
        lines = (draw.choices(words, k=draw.randrange(6)) for _ in range(draw.randrange(5)))
        return "\n".join(map(" ".join, lines))

    for _ in range(3000):
        one, two = text(), text()
        joined, completed = join(one, two), complete(one, two)
        for source in (one, two):
            assert not compare(joined, source)[1]
            assert join(joined, source) == joined
        assert not compare(completed, one)[1]
        assert complete(completed, two) == completed


def test_one_reading_is_enough_if_it_has_all_words():
    assert join("Unpaid invoice", "Unpaid invoice\nPAID") == "Unpaid invoice\nPAID"
    assert join("Unpaid invoice\nPAID", "Unpaid invoice") == "Unpaid invoice\nPAID"
    exact, joined = "Payment AB-15000 received", "Payment AB15000 received"
    assert join(exact, joined) == join(joined, exact) == exact
    # Otherwise each row keeps its context.
    exact = "Invoice AB-15000 PAID\nInvoice AB-15001"
    read = "Invoice AB15000 PAID\nInvoice AB15001 PAID"
    assert join(exact, read) == f"{exact}\n\n{read}"


def test_a_text_is_only_replaced_by_one_with_all_of_its_words():
    page = "Shippingauthorizationapprovaldatetimeaccount ID:123456\n\n123 456"
    other = "Shipping\nauthorization\napproval\ndate\ntime\naccount\nID:12\n34\n56\n123456"
    assert complete(page, other) == f"{page}\n\n{other}"
    assert complete(page.replace("123 456", ""), other) == other
    # Nor may it lack a repetition.
    page = "Important clause. Important clause."
    other = "Important clause. The supplier delivers every item before the agreed date in writing."
    assert complete(page, other) == f"{page}\n\n{other}"
    page, other = "onetwo onetwo", "one two three four five six seven eight nine ten"
    assert complete(page, other) == f"{page}\n\n{other}"
    assert complete(page, f"one two {other}") == f"one two {other}"


def test_a_text_that_lacks_few_words_is_complete():
    page = " ".join(f"word{number}" for number in range(100))
    few, many = (" ".join(f"more{number}" for number in range(count)) for count in (11, 12))
    assert complete(page, f"{page} {few}") == page
    assert complete(page, f"{page}\n{many}") == f"{page}\n{many}"
    assert complete(page, f"{page} {'a b c ' * 50}") == page
    assert complete("", few) == few
