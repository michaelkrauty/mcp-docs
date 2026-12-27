"""Check how metadata and passage matches share search results."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mcp_docs.search.engine import NO_SPARSE, TEXT_FILTERS, DocumentSearchEngine


@pytest.mark.asyncio
@pytest.mark.parametrize("summary_first", [True, False])
async def test_metadata_and_passage_share_one_rank(summary_first):
    doc, other = uuid4(), uuid4()

    def hit(doc_id, point_type, text, score, tags=None):
        return SimpleNamespace(
            score=score,
            payload={
                "document_id": str(doc_id),
                "type": point_type,
                "content": text,
                "tags": tags or [],
            },
        )

    summary = hit(doc, "document", "filename", 0.9 if summary_first else 0.8)
    body = hit(doc, "doc_chunk", "first", 0.8 if summary_first else 0.9)
    engine = DocumentSearchEngine(collection_name="test")
    engine._searcher = AsyncMock()
    engine._searcher.search.return_value = [
        *([summary, body] if summary_first else [body, summary]),
        hit(doc, "doc_chunk", "second", 0.7),
        hit(other, "document", "filename only", 0.6),
        hit(doc, "document", "filename retagged", 0.5, ["new"]),
        hit(other, "document", "filename extra", 0.4),
    ]
    hits = await engine._query([1.0], NO_SPARSE, TEXT_FILTERS, 4, True, "filename", False)
    assert [(r.content, r.score) for r in hits] == [
        ("first", 0.9),
        ("second", 0.7),
        ("filename only", 0.6),
        ("filename retagged", 0.5),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "names"),
    [
        ("how does wing flutter begin", ["body", "wing-flutter.pdf"]),
        ("Flutter wing", ["wing-flutter.pdf", "body"]),
    ],
)
async def test_passage_precedes_a_partial_name_match(query, names):
    def hit(point_type, text, score):
        payload = {"document_id": str(uuid4()), "type": point_type, "content": text}
        return SimpleNamespace(id=text, score=score, payload=payload)

    engine = DocumentSearchEngine(collection_name="test")
    engine._searcher = AsyncMock()
    engine._searcher.search.return_value = [
        hit("document", "wing-flutter.pdf", 1.0),
        hit("doc_chunk", "body", 0.9),
    ]
    hits = await engine._query([1.0], NO_SPARSE, TEXT_FILTERS, 4, True, query, False)
    assert [r.content for r in hits] == names
    assert hits[0].score >= hits[1].score
