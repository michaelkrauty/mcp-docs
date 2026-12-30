"""Tests for the docs contribution to the shared sparse vocabulary.

The sparse half of hybrid search is only as good as the vocabulary: a token
that was never registered is silently dropped from every sparse vector
(``GlobalVocabulary.vectorize_document`` ignores unknown tokens), and the
per-codebase document counts feed the IDF weights used to rank *every*
codebase sharing the database.

These tests drive a real temporary ``GlobalVocabulary`` rather than a mock, so
the accounting is genuinely exercised: a mocked vocabulary turns every
registration call into a no-op stub that asserts nothing about correctness.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import anyio
import pytest
from qdrant_client.models import (
    FacetResponse,
    FacetValueHit,
    FieldCondition,
    PointStruct,
)
from vector_core import GlobalVocabulary
from vector_core.embeddings.tokenization import DEFAULT_STOP_TOKENS, former_tokens
from vector_core.errors import EmbeddingUnavailableError
from vector_core.storage.embedding_fragments import FRAGMENT_KEY, is_derived_fragment
from vector_core.storage.models import Filter, Record

from mcp_docs.indexing.indexer import (
    DOCS_CODEBASE_ID,
    SINGLE_WRITE_RETRY_TIMEOUT,
    DocumentIndexer,
)
from mcp_docs.models import ExtractionStatus, IndexDeletionError
from mcp_docs.ops._common import Deps
from mcp_docs.ops.indexing import index_documents
from mcp_docs.storage.database import DocumentStore
from tests.memory import _sdk

COLLECTION = "test_vocab_accounting"

pytestmark = pytest.mark.usefixtures("embedding_generation")


class FakeStorage:
    """Minimal in-memory stand-in for QdrantStorage.

    Stores real points so the indexer can read a document's previously indexed
    content back, which is how the removal side of the vocabulary accounting
    learns what to subtract.
    """

    def __init__(self) -> None:
        self.points: dict[Any, PointStruct] = {}
        self.url = "http://isolated.invalid"

    async def get_client(self):
        return self

    async def update_payload(self, collection, filter_conditions, payload):
        matches, _ = await self.scroll(
            collection,
            scroll_filter=Filter(must=filter_conditions),
            limit=max(1, len(self.points)),
        )
        for point in matches:
            point.payload.update(payload)
            for key in [key for key, value in payload.items() if value is None]:
                del point.payload[key]  # As Qdrant does.

    async def facet(self, collection, key, facet_filter, limit, exact):
        assert exact
        counts = Counter(point.payload[key] for point in self._filtered(facet_filter))
        hits = [FacetValueHit(value=value, count=n) for value, n in counts.most_common(limit)]
        return FacetResponse(hits=hits)

    async def retrieve(self, collection, ids, **kwargs):
        return [self.points[point_id] for point_id in ids if point_id in self.points]

    async def upsert(self, collection, points, **kwargs):
        await self.upsert_batch(collection, points)

    async def delete(self, collection, points_selector, **kwargs):
        for point_id in points_selector.points:
            self.points.pop(point_id, None)

    def _filtered(self, scroll_filter):
        from qdrant_client.local.payload_filters import check_filter

        return [
            point
            for point in self.points.values()
            if scroll_filter is None
            or check_filter(
                _sdk(scroll_filter),
                point.payload or {},
                point.id,
                dict.fromkeys(point.vector, True) if isinstance(point.vector, dict) else {},
            )
        ]

    async def scroll(self, collection, scroll_filter=None, offset=None, limit=128, **kwargs):
        points = self._filtered(scroll_filter)
        start = offset or 0
        end = min(start + limit, len(points))
        return points[start:end], end if end < len(points) else None

    async def upsert_batch(self, collection: str, points: list[PointStruct]) -> None:
        for point in points:
            self.points[point.id] = point

    async def delete_by_filter(self, collection: str, field: str, value: Any) -> None:
        for point_id, point in list(self.points.items()):
            if (point.payload or {}).get(field) == value:
                del self.points[point_id]

    async def scroll_records(
        self,
        collection: str,
        filter_conditions: list[FieldCondition] | None = None,
        *,
        payload_fields: list[str] | None = None,
        with_vectors: list[str] | bool = False,
        limit: int = 1000,
    ):
        await asyncio.sleep(0)  # A request to a server can be interrupted.
        for point in self._filtered(Filter(must=filter_conditions)):
            payload = dict(point.payload or {})
            if payload_fields is not None:
                payload = {k: payload[k] for k in payload_fields if k in payload}
            vector = None
            if isinstance(with_vectors, list):
                vector = {name: point.vector[name] for name in with_vectors}
            yield Record(id=point.id, payload=payload, vector=vector)

    async def scroll_points(
        self, collection: str, filter_conditions=None, payload_fields=None, **kwargs
    ) -> list[dict[str, Any]]:
        records = self.scroll_records(collection, filter_conditions, payload_fields=payload_fields)
        return [record.payload async for record in records]


class FakeEmbedder:
    """Deterministic embedder: dense vectors are irrelevant to this accounting."""

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    @staticmethod
    def split_text(text: str, **kwargs):
        return [SimpleNamespace(start=0, end=len(text), text=text)]

    async def embed_all(self, texts, **kwargs):
        return await self.embed_batch(texts)


def _make_indexer(
    store: DocumentStore, vocab: GlobalVocabulary, storage: FakeStorage | None = None
) -> tuple[DocumentIndexer, FakeStorage]:
    storage = storage or FakeStorage()
    indexer = DocumentIndexer(
        document_store=store,
        storage=storage,  # type: ignore[arg-type]
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        global_vocab=vocab,
        collection_name=COLLECTION,
    )
    return indexer, storage


@pytest.fixture
def vocab(tmp_path) -> GlobalVocabulary:
    return GlobalVocabulary(db_path=tmp_path / "vocabulary.db")


@pytest.fixture
def store(tmp_path) -> Any:
    store = DocumentStore(db_path=tmp_path / "documents.db")
    yield store
    store.close()


def _register(store: DocumentStore, tmp_path, name: str, text: str) -> Any:
    """Register a file as if its text had been extracted, so that it can be indexed."""
    path = tmp_path / name
    path.write_text(text)
    document = store.register(path)
    return store.update(document.id, extraction_status=ExtractionStatus.EXTRACTED)


async def _rename(store: DocumentStore, indexer: DocumentIndexer, doc: Any, name: str) -> Any:
    """Rename a registered file, in the registry and in the index as well."""
    path = Path(doc.path).rename(Path(doc.path).with_name(name))
    renamed = store.update(doc.id, path=str(path), filename=name)
    await indexer.relocate_document(doc.id, doc.path, renamed.path)
    return renamed


def _doc_freq(vocab: GlobalVocabulary, token: str) -> int:
    """Global document frequency for a token, read straight from the database.

    Document frequency is what IDF is computed from, and it is not exposed on
    the public API, so the assertions read it directly rather than inferring it
    from vector weights.
    """
    conn = sqlite3.connect(vocab.db_path)
    try:
        row = conn.execute("SELECT doc_freq FROM vocabulary WHERE token = ?", (token,)).fetchone()
    finally:
        conn.close()
    return row[0] if row else 0


def _summary_point(storage: FakeStorage, document_id: Any) -> PointStruct:
    """Canonical summary point for a document, skipping derived fragments."""
    matches = [
        point
        for point in storage.points.values()
        if (point.payload or {}).get("document_id") == str(document_id)
        and (point.payload or {}).get("type") == "document"
        and not is_derived_fragment(point.payload or {})
    ]
    assert len(matches) == 1
    return matches[0]


def _sparse_indices(point: PointStruct) -> list[int]:
    vector = point.vector
    assert isinstance(vector, dict)
    return list(vector["sparse"].indices)


def _assert_same_contribution(left: GlobalVocabulary, right: GlobalVocabulary) -> None:
    """Document frequencies and the docs document count match.

    A retired term stays in the append-only vocabulary at document frequency
    0, so a token missing from the other side counts as 0.
    """
    assert left.get_codebase_doc_count(DOCS_CODEBASE_ID) == right.get_codebase_doc_count(
        DOCS_CODEBASE_ID
    )
    left_freq = left._get_doc_freq()
    right_freq = right._get_doc_freq()
    for token in set(left_freq) | set(right_freq):
        assert left_freq.get(token, 0) == right_freq.get(token, 0), token


def _is_known(vocab: GlobalVocabulary, token: str) -> bool:
    """True when a token can appear in a sparse vector at all.

    ``vectorize_document`` silently drops tokens that are absent from the
    vocabulary, so a non-empty vector for a single-token text is exactly the
    property that matters for retrieval.
    """
    return bool(vocab.vectorize_document(token).indices)


class TestIndexDocumentVocabulary:
    """``index_document`` is the primary production path: the processing queue
    auto-indexes every newly extracted document through it."""

    @pytest.mark.asyncio
    async def test_second_document_registers_its_own_tokens(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: registration was gated on the docs document count being
        zero, so only the very first document ever indexed contributed tokens.
        Every later document's novel terms were missing from the vocabulary and
        therefore silently absent from its sparse vector."""
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        first = _register(store, tmp_path, "first.txt", "alpha content")
        await indexer.index_document(first.id, "alpha content")

        second = _register(store, tmp_path, "second.txt", "zxqnovel content")
        await indexer.index_document(second.id, "zxqnovel content")

        assert _is_known(vocab, "zxqnovel")
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 2

    @pytest.mark.asyncio
    async def test_reindexing_a_document_does_not_inflate_counts(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A document re-indexed N times is still one document."""
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        doc = _register(store, tmp_path, "stable.txt", "alpha beta")
        for _ in range(5):
            await indexer.index_document(doc.id, "alpha beta")

        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1
        assert _doc_freq(vocab, "alpha") == 1
        assert _doc_freq(vocab, "beta") == 1

    @pytest.mark.asyncio
    async def test_reindex_subtracts_tokens_that_are_gone(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Editing a document out of a term must retire that term's document
        frequency, or IDF drifts away from the real corpus."""
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        doc = _register(store, tmp_path, "edited.txt", "obsoleteterm stays")
        await indexer.index_document(doc.id, "obsoleteterm stays")
        assert _doc_freq(vocab, "obsoleteterm") == 1

        await indexer.index_document(doc.id, "replacementterm stays")

        assert _doc_freq(vocab, "obsoleteterm") == 0
        assert _doc_freq(vocab, "replacementterm") == 1
        assert _doc_freq(vocab, "stays") == 1
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1

    @pytest.mark.parametrize("stage", ["embedding", "writing"])
    async def test_failed_index_leaves_the_contribution_unchanged(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch, stage
    ) -> None:
        """The vocabulary must be updated before vectorization so a document's
        own novel tokens reach its sparse vector, but a failure must not leave
        the contribution describing content that was never stored."""
        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        first = _register(store, tmp_path, "kept.txt", "alpha")
        await indexer.index_document(first.id, "alpha")
        before = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)

        fail = AsyncMock(side_effect=RuntimeError(f"{stage} unavailable"))
        if stage == "embedding":
            indexer.embedder.embed_all = fail
        else:
            monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", fail)

        doomed = _register(store, tmp_path, "doomed.txt", "unstorabletoken")
        with pytest.raises(RuntimeError, match=f"{stage} unavailable"):
            await indexer.index_document(doomed.id, "unstorabletoken")

        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == before
        assert _doc_freq(vocab, "unstorabletoken") == 0


class TestFailedVocabularyWriteIsNotCompensated:
    """A delta that never reached the database must not be inverted. Doing so
    would subtract tokens, and a document, that were never added."""

    async def test_missing_dimension_prevents_publication_until_retry(
        self, tmp_path, store, vocab, monkeypatch
    ) -> None:
        indexer, storage = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        first = _register(store, tmp_path, "known.txt", "baseline later")
        await indexer.index_document(first.id, "baseline later")
        before = dict(storage.points)
        later = _register(store, tmp_path, "later.txt", "baseline zebrabeacon")
        with monkeypatch.context() as context:
            failed = MagicMock(side_effect=OSError("disk full"))
            context.setattr(vocab, "update_codebase_incremental", failed)
            with pytest.raises(RuntimeError, match="Vocabulary update failed"):
                await indexer.index_document(later.id, "baseline zebrabeacon")
            failed.assert_called_once()
        assert storage.points == before
        assert store.read(later.id).extraction_status == "extracted"
        assert (await indexer.index_all())["indexed"] == 1
        assert "zebrabeacon" in (await indexer._stored_tokens(later.id))["doc_chunk"]
        assert all(storage.points[key] is point for key, point in before.items())
        assert (await indexer.index_all())["skipped"]

    @pytest.mark.parametrize("bulk", [False, True])
    async def test_failed_delta_then_failed_write_leaves_counts_alone(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch, bulk
    ) -> None:
        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        # All dimensions already exist, so a failed count update permits the write.
        established = _register(store, tmp_path, "established.txt", "doomed beta shared")
        await indexer.index_document(established.id, "doomed beta shared")
        before_count = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)
        before_shared = _doc_freq(vocab, "shared")

        # The shared vocabulary database is busy for the delta only. A mock
        # that failed every call would make the erroneous compensation fail
        # too, so the counts would come out right for the wrong reason and the
        # test would pass with or without the fix.
        real_update = vocab.update_codebase_incremental
        calls = {"n": 0}

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("database is locked")
            return real_update(*args, **kwargs)

        monkeypatch.setattr(vocab, "update_codebase_incremental", flaky)
        fail = AsyncMock(side_effect=RuntimeError("index unavailable"))
        monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", fail)

        doomed = _register(store, tmp_path, "doomed.txt", "beta shared")
        if bulk:
            store.update(doomed.id, extraction_status=ExtractionStatus.EXTRACTED)
            assert (await indexer.index_all(force=False))["indexed"] == 0
        else:
            with pytest.raises(RuntimeError, match="index unavailable"):
                await indexer.index_document(doomed.id, "beta shared")

        assert calls["n"] == 1
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == before_count
        assert _doc_freq(vocab, "shared") == before_shared


class TestDeleteDocumentVocabulary:
    @pytest.mark.asyncio
    async def test_delete_retires_the_document_contribution(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Removing a document from the index must remove its tokens too."""
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        keep = _register(store, tmp_path, "keep.txt", "shared alpha")
        drop = _register(store, tmp_path, "drop.txt", "shared droppedterm")
        await indexer.index_document(keep.id, "shared alpha")
        await indexer.index_document(drop.id, "shared droppedterm")
        assert _doc_freq(vocab, "shared") == 2

        await indexer.delete_document_index(drop.id)

        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1
        assert _doc_freq(vocab, "droppedterm") == 0
        assert _doc_freq(vocab, "shared") == 1

    @pytest.mark.asyncio
    async def test_failed_deletion_keeps_the_contribution(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The points are still there, so their terms are still in the corpus.

        Writing them off would understate the document frequency of everything
        the document still contains.
        """
        from unittest.mock import AsyncMock

        indexer, storage = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        doc = _register(store, tmp_path, "stubborn.txt", "stubbornterm")
        await indexer.index_document(doc.id, "stubbornterm")

        async def refuse(*_args, **_kwargs):
            raise RuntimeError("qdrant unavailable")

        storage.delete_by_filter = refuse

        with pytest.raises(IndexDeletionError, match="qdrant unavailable"):
            await indexer.delete_document_index(doc.id)

        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1
        assert _doc_freq(vocab, "stubbornterm") == 1

    @pytest.mark.asyncio
    async def test_a_lost_response_still_retires_the_contribution(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A raised error does not prove the points survived.

        Qdrant can apply the delete and lose only the response. Reading the
        points back is what settles it, and their absence means the deletion
        happened.
        """
        from unittest.mock import AsyncMock

        indexer, storage = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        doc = _register(store, tmp_path, "vanished.txt", "vanishedterm")
        await indexer.index_document(doc.id, "vanishedterm")

        real_delete = storage.delete_by_filter

        async def apply_then_fail(*args, **kwargs):
            await real_delete(*args, **kwargs)
            raise RuntimeError("connection reset")

        storage.delete_by_filter = apply_then_fail

        await indexer.delete_document_index(doc.id)

        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 0
        assert _doc_freq(vocab, "vanishedterm") == 0

    @pytest.mark.asyncio
    async def test_an_unverifiable_deletion_keeps_the_contribution(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the read-back fails too, the outcome is genuinely unknown.

        Keeping the contribution is the safer answer: the points may still be
        searchable, and retiring their terms would understate the document
        frequency of everything still in them.
        """
        from unittest.mock import AsyncMock

        indexer, storage = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        doc = _register(store, tmp_path, "opaque.txt", "opaqueterm")
        await indexer.index_document(doc.id, "opaqueterm")

        async def refuse(*_args, **_kwargs):
            raise RuntimeError("qdrant unavailable")

        async def refuse_records(*_args, **_kwargs):
            raise RuntimeError("qdrant unavailable")
            yield

        storage.delete_by_filter = refuse
        storage.scroll_records = refuse_records

        with pytest.raises(IndexDeletionError, match="qdrant unavailable"):
            await indexer.delete_document_index(doc.id)

        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1
        assert _doc_freq(vocab, "opaqueterm") == 1

    async def test_words_that_cannot_be_read_keep_the_document(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without its points, nothing would tell any more which ones to retire."""
        indexer, storage = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        doc = _register(store, tmp_path, "opaque.txt", "opaqueterm")
        await indexer.index_document(doc.id, "opaqueterm")
        with monkeypatch.context() as context:
            offline = AsyncMock(side_effect=OSError("scroll failed"))
            context.setattr(indexer, "_indexed_token_set", offline)
            with pytest.raises(IndexDeletionError, match="scroll failed"):
                await indexer.delete_document_index(doc.id)
        assert storage.points and _doc_freq(vocab, "opaqueterm") == 1
        await indexer.delete_document_index(doc.id)
        assert not storage.points and _doc_freq(vocab, "opaqueterm") == 0
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("survivor", ["canonical", "fragment", "visual"])
    async def test_a_partial_deletion_keeps_the_contribution(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch, survivor: str
    ) -> None:
        """Some points gone is not all points gone.

        A surviving chunk is still searchable, so the document's terms stay on
        the books until the deletion actually completes.
        """
        from unittest.mock import AsyncMock

        indexer, storage = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        body = "\n\n".join(f"survivingterm{i} paragraph body text" for i in range(40))
        doc = _register(store, tmp_path, "partial.txt", body)
        await indexer.index_document(doc.id, body)
        assert len(storage.points) > 1, "fixture must produce more than one point"

        remaining = next(p for p in storage.points.values() if p.payload["type"] == "doc_chunk")
        if survivor == "fragment":
            remaining.payload[FRAGMENT_KEY] = {
                "schema": 1,
                "parent_id": str(uuid4()),
                "index": 1,
                "count": 2,
                "source_hash": "a" * 64,
                "start": 1,
                "end": 2,
            }
        elif survivor == "visual":
            remaining.payload.update(type="doc_page", modality="visual")

        async def partial_delete(*_args, **_kwargs):
            storage.points = {remaining.id: remaining}
            raise RuntimeError("connection reset")

        storage.delete_by_filter = partial_delete

        with pytest.raises(IndexDeletionError, match="connection reset"):
            await indexer.delete_document_index(doc.id)

        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1
        assert _doc_freq(vocab, "survivingterm") == 1

    @pytest.mark.asyncio
    async def test_delete_of_an_unindexed_document_is_a_no_op(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        keep = _register(store, tmp_path, "keep.txt", "alpha")
        await indexer.index_document(keep.id, "alpha")

        await indexer.delete_document_index(uuid4())

        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1
        assert _doc_freq(vocab, "alpha") == 1


class TestIndexAllVocabulary:
    @pytest.mark.asyncio
    async def test_incremental_run_keeps_the_rest_of_the_corpus(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: an incremental run re-registered the codebase with only
        the changed documents. ``register_codebase`` replaces the whole
        contribution, so every unchanged document's tokens were subtracted and
        the document count collapsed to the size of the delta."""
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        established = _register(store, tmp_path, "established.txt", "establishedterm shared")
        await indexer.index_document(established.id, "establishedterm shared")

        fresh = _register(store, tmp_path, "fresh.txt", "freshterm shared")
        store.update(fresh.id, extraction_status=ExtractionStatus.EXTRACTED)

        result = await indexer.index_all(force=False)

        assert result["indexed"] == 1
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 2
        assert _doc_freq(vocab, "establishedterm") == 1
        assert _doc_freq(vocab, "freshterm") == 1
        assert _doc_freq(vocab, "shared") == 2

    @pytest.mark.asyncio
    async def test_force_run_rebuilds_the_whole_contribution(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A force rebuild reindexes the entire corpus, so it may replace the
        contribution outright, and the result must describe exactly that
        corpus (no drift accumulated from earlier incremental runs)."""
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        first = _register(store, tmp_path, "one.txt", "alpha shared")
        second = _register(store, tmp_path, "two.txt", "beta shared")
        await indexer.index_document(first.id, "alpha shared")
        await indexer.index_document(second.id, "beta shared")

        result = await indexer.index_all(force=True)

        assert result["indexed"] == 2
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 2
        assert _doc_freq(vocab, "shared") == 2
        assert _doc_freq(vocab, "alpha") == 1
        assert _doc_freq(vocab, "beta") == 1

    @pytest.mark.parametrize("left_out", ["missing file", "queued again"])
    async def test_force_run_keeps_documents_it_leaves_out(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch, left_out
    ) -> None:
        """A force rebuild skips documents whose file has gone missing or that
        wait to be processed, but it does not delete their points either.
        Dropping their tokens would leave searchable content with no vocabulary
        contribution."""
        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        present = _register(store, tmp_path, "present.txt", "presentterm")
        other = _register(store, tmp_path, "other.txt", "otherterm")
        await indexer.index_document(present.id, "presentterm")
        await indexer.index_document(other.id, "otherterm")
        # Whatever went wrong before is put right, too.
        vocab.update_codebase_incremental(DOCS_CODEBASE_ID, [{"presentterm", "ghost"}], [], 1)

        if left_out == "missing file":
            (tmp_path / "other.txt").unlink()
        else:
            store.mark_queued(other.id)
        await indexer.index_all(force=True)

        assert _doc_freq(vocab, "presentterm") == 1
        assert _doc_freq(vocab, "otherterm") == 1
        assert _doc_freq(vocab, "ghost") == 0
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 2


    async def test_failed_recount_is_an_error(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It was asked for to repair the counts, so nobody must believe that it did."""
        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        document = _register(store, tmp_path, "one.txt", "alpha")
        locked = MagicMock(side_effect=sqlite3.OperationalError("database is locked"))
        monkeypatch.setattr(vocab, "register_codebase_frequencies", locked)
        deps = Deps(get_document_indexer=AsyncMock(return_value=indexer))
        result = await index_documents(force=True, deps=deps)
        assert result["error_code"] == "internal_error"
        assert "database is locked" in result["message"]
        assert store.read(document.id).extraction_status == "extracted"
        # Nothing is recounted otherwise.
        assert (await indexer.index_all())["indexed"] == 1


class TestStoredTokenSymmetry:
    """The tokens registered for a document and the tokens later subtracted for
    it must come from the same text, or every re-index leaks the difference."""

    @pytest.mark.asyncio
    async def test_summary_tokens_are_registered_and_retired(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The summary point's content (filename, title, tags) is vectorized
        like any other point, so its tokens belong in the vocabulary."""
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        doc = _register(store, tmp_path, "distinctivefilename.txt", "body")
        await indexer.index_document(doc.id, "body")
        assert _doc_freq(vocab, "distinctivefilename") == 1

        await indexer.delete_document_index(doc.id)
        assert _doc_freq(vocab, "distinctivefilename") == 0

    @pytest.mark.asyncio
    async def test_repeated_edits_do_not_leak_document_frequency(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Alternating content must land back on exactly the starting counts."""
        from unittest.mock import AsyncMock

        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

        doc = _register(store, tmp_path, "churn.txt", "alpha")
        for _ in range(4):
            await indexer.index_document(doc.id, "alpha stable")
            await indexer.index_document(doc.id, "beta stable")

        assert _doc_freq(vocab, "alpha") == 0
        assert _doc_freq(vocab, "beta") == 1
        assert _doc_freq(vocab, "stable") == 1
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1


class TestSummaryMetadataVocabulary:
    """Tag and filename edits rewrite only the summary point.

    The document's vocabulary contribution is the union of every canonical
    point, so the delta is that union with the new summary in place of the
    stored one. It has to land before the summary is vectorized, and it must
    not change the document count.
    """

    @staticmethod
    def _indexer(store, vocab, monkeypatch):
        from unittest.mock import AsyncMock

        indexer, storage = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        return indexer, storage

    @pytest.mark.asyncio
    async def test_tag_rename_registers_the_new_term_and_retires_the_old(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        indexer, storage = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "notes.txt", "ordinarybody")
        doc = store.update_tags(doc.id, ["zxqoldtag"])
        await indexer.index_document(doc.id, "ordinarybody")
        count = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)

        doc = store.update_tags(doc.id, ["zxqnewtag"])
        await indexer.update_document_tags_in_index(doc)

        freqs = vocab._get_doc_freq()
        assert freqs["zxqnewtag"] == 1
        assert freqs["zxqoldtag"] == 0
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count
        indices = _sparse_indices(_summary_point(storage, doc.id))
        assert vocab._get_vocab()["zxqnewtag"] in indices
        assert vocab._get_vocab()["zxqoldtag"] not in indices

    @pytest.mark.asyncio
    async def test_filename_rename_registers_the_new_term_and_retires_the_old(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        indexer, storage = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "zxqoldbasename.txt", "ordinarybody")
        await indexer.index_document(doc.id, "ordinarybody")
        count = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)

        await _rename(store, indexer, doc, "zxqnewbasename.txt")

        freqs = vocab._get_doc_freq()
        assert freqs["zxqnewbasename"] == 1
        assert freqs["zxqoldbasename"] == 0
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count
        indices = _sparse_indices(_summary_point(storage, doc.id))
        assert vocab._get_vocab()["zxqnewbasename"] in indices
        assert vocab._get_vocab()["zxqoldbasename"] not in indices

    @pytest.mark.asyncio
    async def test_term_shared_with_a_chunk_keeps_its_document_frequency(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A term that also lives in a chunk is still in the document's union."""
        indexer, _ = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "notes.txt", "sharedterm lives in the chunk")
        doc = store.update_tags(doc.id, ["sharedterm"])
        await indexer.index_document(doc.id, "sharedterm lives in the chunk")
        count = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)
        assert vocab._get_doc_freq()["sharedterm"] == 1

        doc = store.update_tags(doc.id, ["zxqreplacement"])
        await indexer.update_document_tags_in_index(doc)

        assert vocab._get_doc_freq()["sharedterm"] == 1
        assert vocab._get_doc_freq()["zxqreplacement"] == 1
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count

    @pytest.mark.asyncio
    async def test_repeated_tag_renames_match_a_fresh_registration(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        indexer, _ = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "churn.txt", "stablebody")
        doc = store.update_tags(doc.id, ["zxqalpha"])
        await indexer.index_document(doc.id, "stablebody")
        for _ in range(4):
            doc = store.update_tags(doc.id, ["zxqbeta"])
            await indexer.update_document_tags_in_index(doc)
            doc = store.update_tags(doc.id, ["zxqalpha"])
            await indexer.update_document_tags_in_index(doc)
        # Finish on the other tag. Ending where we started would also match a
        # fresh registration if the renames never touched the vocabulary.
        doc = store.update_tags(doc.id, ["zxqbeta"])
        await indexer.update_document_tags_in_index(doc)

        fresh = GlobalVocabulary(db_path=tmp_path / "fresh-tags.db")
        fresh_store = DocumentStore(db_path=tmp_path / "fresh-tags-docs.db")
        try:
            fresh_indexer, _ = self._indexer(fresh_store, fresh, monkeypatch)
            fresh_doc = _register(fresh_store, tmp_path, "churn.txt", "stablebody")
            fresh_doc = fresh_store.update_tags(fresh_doc.id, ["zxqbeta"])
            await fresh_indexer.index_document(fresh_doc.id, "stablebody")
            _assert_same_contribution(vocab, fresh)
        finally:
            fresh_store.close()

    @pytest.mark.asyncio
    async def test_repeated_filename_renames_match_a_fresh_registration(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        indexer, _ = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "zxqalpha.txt", "stablebody")
        await indexer.index_document(doc.id, "stablebody")
        for _ in range(4):
            doc = await _rename(store, indexer, doc, "zxqbeta.txt")
            doc = await _rename(store, indexer, doc, "zxqalpha.txt")
        await _rename(store, indexer, doc, "zxqbeta.txt")

        fresh = GlobalVocabulary(db_path=tmp_path / "fresh-names.db")
        fresh_store = DocumentStore(db_path=tmp_path / "fresh-names-docs.db")
        try:
            fresh_indexer, _ = self._indexer(fresh_store, fresh, monkeypatch)
            fresh_doc = _register(fresh_store, tmp_path, "zxqbeta.txt", "stablebody")
            await fresh_indexer.index_document(fresh_doc.id, "stablebody")
            _assert_same_contribution(vocab, fresh)
        finally:
            fresh_store.close()

    async def test_move_embeds_the_summary_only_for_another_name(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        indexer, storage = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "zxqalpha.txt", "stablebody")
        await indexer.index_document(doc.id, "stablebody")
        embed = AsyncMock(side_effect=indexer.embedder.embed_all)
        indexer.embedder.embed_all = embed
        former = doc.path
        for path in ("/moved/zxqalpha.txt", "/moved/zxqbeta.txt"):
            store.update(doc.id, path=path, filename=path.rpartition("/")[2])
            await indexer.relocate_document(doc.id, former, path)
            former = path
            for point in storage.points.values():
                assert (point.payload["path"], point.payload["filename"]) == (
                    path,
                    path.rpartition("/")[2],
                )
            assert embed.await_count == path.endswith("zxqbeta.txt")
        assert _summary_point(storage, doc.id).payload["content"] == "zxqbeta.txt"
        assert (_doc_freq(vocab, "zxqalpha"), _doc_freq(vocab, "zxqbeta")) == (0, 1)
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1

    async def test_document_without_points_gets_no_summary(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nobody would have counted it, but its next indexing would think so."""
        indexer, storage = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "notes.txt", "bodytoken")
        store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
        await _rename(store, indexer, doc, "new.txt")
        await indexer.update_document_tags_in_index(store.update_tags(doc.id, ["zxqtag"]))
        assert not storage.points and not vocab._get_doc_freq()
        await indexer.index_document(doc.id, "bodytoken")
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1
        assert _doc_freq(vocab, "bodytoken") == _doc_freq(vocab, "zxqtag") == 1

    async def test_summary_of_former_content_is_left_alone(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It would claim to be that of the new one, whose indexing is still to come."""
        indexer, storage = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "notes.txt", "bodytoken")
        await indexer.index_document(doc.id, "bodytoken")
        store.update(doc.id, content_hash="changed", extraction_status=ExtractionStatus.QUEUED)
        await indexer.update_document_tags_in_index(store.update_tags(doc.id, ["zxqtag"]))
        summary = _summary_point(storage, doc.id).payload
        assert summary["content"] == "notes.txt" and summary["content_hash"] != "changed"
        assert summary["tags"] == ["zxqtag"] and _doc_freq(vocab, "zxqtag") == 0

    @pytest.mark.asyncio
    async def test_summary_refresh_failure_restores_the_stored_contribution(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A delta applied before a failed rebuild is put back in line with storage."""
        indexer, _ = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "notes.txt", "bodytoken")
        doc = store.update_tags(doc.id, ["zxqoldtag"])
        await indexer.index_document(doc.id, "bodytoken")
        count = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)
        doc = store.update_tags(doc.id, ["zxqnewtag"])

        fail = AsyncMock(side_effect=RuntimeError("summary unavailable"))
        with monkeypatch.context() as context:
            context.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", fail)
            with pytest.raises(RuntimeError, match="summary unavailable"):
                await indexer.update_document_tags_in_index(doc)
        fail.assert_awaited_once()

        freqs = vocab._get_doc_freq()
        # The new term reached the append-only vocabulary, then its document
        # frequency was given back because the summary was never stored.
        assert "zxqnewtag" in freqs
        assert freqs["zxqnewtag"] == 0
        indexed, stored = await indexer._indexed_token_set(doc.id)
        assert indexed
        assert "zxqoldtag" in stored
        assert "zxqnewtag" not in stored
        for token, freq in freqs.items():
            assert freq == (1 if token in stored else 0), token
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count

    @pytest.mark.asyncio
    async def test_missing_dimension_keeps_previous_summary_without_compensation(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        indexer, storage = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "notes.txt", "bodytoken")
        doc = store.update_tags(doc.id, ["zxqoldtag"])
        await indexer.index_document(doc.id, "bodytoken")
        count = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)
        before = dict(vocab._get_doc_freq())

        real_update = vocab.update_codebase_incremental
        calls = {"n": 0}

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("database is locked")
            return real_update(*args, **kwargs)

        monkeypatch.setattr(vocab, "update_codebase_incremental", flaky)
        doc = store.update_tags(doc.id, ["zxqnewtag"])
        with pytest.raises(RuntimeError, match="Vocabulary update failed"):
            await indexer.update_document_tags_in_index(doc)

        # The failed write is not inverted. A mock that kept failing would hide
        # that compensation, because the repair would fail too.
        assert calls["n"] == 1
        content = _summary_point(storage, doc.id).payload["content"]
        assert "zxqnewtag" not in content
        assert "zxqoldtag" in content
        assert vocab._get_doc_freq() == before
        assert "zxqnewtag" not in vocab._get_doc_freq()
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count
        assert (await indexer.index_all())["indexed"] == 1
        assert "zxqnewtag" in (await indexer._stored_tokens(doc.id))["document"]
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count

    @pytest.mark.asyncio
    async def test_unindexed_document_does_not_change_the_vocabulary(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        indexer, _ = self._indexer(store, vocab, monkeypatch)
        kept = _register(store, tmp_path, "kept.txt", "kepttoken")
        await indexer.index_document(kept.id, "kepttoken")
        before = dict(vocab._get_doc_freq())
        count = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)

        pending = _register(store, tmp_path, "pending.txt", "pendingbody")
        pending = store.update_tags(pending.id, ["zxqpendingtag"])
        await indexer.update_document_tags_in_index(pending)
        await _rename(store, indexer, pending, "zxqrenamedpending.txt")

        assert vocab._get_doc_freq() == before
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count

    @pytest.mark.asyncio
    async def test_unreadable_points_are_left_to_the_next_run(
        self, tmp_path, store, vocab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A summary without its counts would hide that something is missing."""
        indexer, storage = self._indexer(store, vocab, monkeypatch)
        doc = _register(store, tmp_path, "notes.txt", "bodytoken")
        doc = store.update_tags(doc.id, ["zxqoldtag"])
        await indexer.index_document(doc.id, "bodytoken")
        before = dict(vocab._get_doc_freq())
        count = vocab.get_codebase_doc_count(DOCS_CODEBASE_ID)
        doc = store.update_tags(doc.id, ["zxqnewtag"])

        real_scroll = storage.scroll_records

        async def flaky_scroll(*args, **kwargs):
            if kwargs.get("with_vectors"):
                raise RuntimeError("scroll failed")
            async for record in real_scroll(*args, **kwargs):
                yield record

        storage.scroll_records = flaky_scroll
        with pytest.raises(RuntimeError, match="scroll failed"):
            await indexer.update_document_tags_in_index(doc)

        assert "zxqnewtag" not in _summary_point(storage, doc.id).payload["content"]
        assert vocab._get_doc_freq() == before
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count

        storage.scroll_records = real_scroll
        assert (await indexer.index_all())["indexed"] == 1
        assert "zxqnewtag" in _summary_point(storage, doc.id).payload["content"]
        assert (_doc_freq(vocab, "zxqoldtag"), _doc_freq(vocab, "zxqnewtag")) == (0, 1)
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == count


# Release 1.x of vector-core split names differently: it dropped numbers, cut
# plurals of acronyms short, and did not index names whole.
NAMES = "MAX_RETRIES for RTX3090 and LLMs via getUserData_v2"


class TestDocumentsIndexedByOlderReleases:
    """Their points hold tokens that the current tokenizer no longer makes of the
    text. Subtracting today's tokens would leave the old ones counted for good."""

    @pytest.fixture
    def old_release(self, monkeypatch):
        """Make a vocabulary split text like release 1.x until undone."""

        def tokenize(text: str) -> list[str]:
            return sorted(
                token
                for token in former_tokens(text)
                if len(token) > 1 and token not in DEFAULT_STOP_TOKENS
            )

        def apply(vocab: GlobalVocabulary):
            context = pytest.MonkeyPatch()
            context.setattr(vocab, "tokenize", tokenize)
            return context

        return apply

    @staticmethod
    async def _index_as_before(indexer, store, tmp_path, vocab, old_release):
        """A document from an older release, next to one from the current release."""
        old = _register(store, tmp_path, "OldName_v1.txt", NAMES)
        before = old_release(vocab)
        await indexer.index_document(old.id, NAMES)
        before.undo()
        assert vocab._get_doc_freq().keys().isdisjoint({"max_retries", "rtx3090", "3090"})
        other = _register(store, tmp_path, "other.txt", f"{NAMES} again")
        await indexer.index_document(other.id, f"{NAMES} again")
        return store.read(old.id), other

    async def _fresh(self, tmp_path, monkeypatch, *documents) -> GlobalVocabulary:
        """What the vocabulary would hold if it had only ever seen these documents."""
        fresh = GlobalVocabulary(db_path=tmp_path / "fresh.db")
        store = DocumentStore(db_path=tmp_path / "fresh-documents.db")
        try:
            indexer, _ = _make_indexer(store, fresh)
            monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
            for name, tags, text in documents:
                document = _register(store, tmp_path, name, text)
                document = store.update_tags(document.id, tags)
                await indexer.index_document(document.id, text)
        finally:
            store.close()
        return fresh

    @staticmethod
    def _assert_equal(vocab: GlobalVocabulary, fresh: GlobalVocabulary) -> None:
        _assert_same_contribution(vocab, fresh)
        # Document lengths normalize the weights of every codebase.
        assert vocab.average_length == fresh.average_length > 0

    async def test_delete_retires_the_tokens_it_was_registered_with(
        self, tmp_path, store, vocab, monkeypatch, old_release
    ) -> None:
        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        old, _ = await self._index_as_before(indexer, store, tmp_path, vocab, old_release)
        await indexer.delete_document_index(old.id)
        fresh = await self._fresh(tmp_path, monkeypatch, ("other.txt", [], f"{NAMES} again"))
        self._assert_equal(vocab, fresh)

    @pytest.mark.parametrize("force", [None, False, True])
    async def test_reindex_replaces_them(
        self, tmp_path, store, vocab, monkeypatch, old_release, force
    ) -> None:
        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        old, _ = await self._index_as_before(indexer, store, tmp_path, vocab, old_release)
        if force is None:
            await indexer.index_document(old.id, NAMES)
        else:
            store.update(old.id, title="Changed")  # Makes the incremental run take it, too
            assert (await indexer.index_all(force=force))["errors"] is None
            await indexer.index_document(old.id, NAMES)
        store.update(old.id, title=None)
        content = [("OldName_v1.txt", [], NAMES), ("other.txt", [], f"{NAMES} again")]
        fresh = await self._fresh(tmp_path, monkeypatch, *content)
        if force is not None:
            tokens = set(vocab.tokenize("Changed"))
            assert all(vocab._get_doc_freq()[token] == 1 for token in tokens)
            fresh.update_codebase_incremental(DOCS_CODEBASE_ID, [tokens], [], 0)
        self._assert_equal(vocab, fresh)

    async def test_tag_change_keeps_those_of_the_chunks(
        self, tmp_path, store, vocab, monkeypatch, old_release
    ) -> None:
        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        old, _ = await self._index_as_before(indexer, store, tmp_path, vocab, old_release)
        old = store.update_tags(old.id, ["zxqtag"])
        await indexer.update_document_tags_in_index(old)
        indexed, stored = await indexer._indexed_token_set(old.id)
        assert indexed and {"zxqtag", "oldname_v1", "ma"} <= stored
        assert "max_retries" not in stored  # Its chunk was not indexed again.
        await indexer.delete_document_index(old.id)
        fresh = await self._fresh(tmp_path, monkeypatch, ("other.txt", [], f"{NAMES} again"))
        self._assert_equal(vocab, fresh)


class TestInterruptedWrites:
    """The contribution describes the stored points whatever cuts an operation short."""

    @pytest.fixture
    def corpus(self, tmp_path, store, vocab, monkeypatch):
        """Four extracted documents, none of them indexed yet."""
        indexer, storage = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        documents = []
        for name in ("first", "second", "third", "fourth"):
            document = _register(store, tmp_path, f"{name}.txt", f"{name}term shared")
            store.update(document.id, extraction_status=ExtractionStatus.EXTRACTED)
            documents.append(document)
        return indexer, storage, documents

    @staticmethod
    def _counts(vocab) -> tuple[int, int]:
        return vocab.get_codebase_doc_count(DOCS_CODEBASE_ID), _doc_freq(vocab, "shared")

    @staticmethod
    async def _cancel_at(monkeypatch, name, operation, check) -> None:
        """Run an operation, and cancel it when it calls a function of the indexer.

        The MCP server cancels requests like this, which interrupts every await that follows.
        """
        with anyio.CancelScope() as request:

            async def cancel(*args, **kwargs):
                check()
                request.cancel()
                await asyncio.sleep(10)

            with monkeypatch.context() as context:
                context.setattr(name, cancel)
                await operation()
        assert request.cancelled_caught

    @pytest.mark.parametrize("bulk", [False, True])
    async def test_embedding_comes_before_counting(self, vocab, corpus, bulk) -> None:
        """It takes long, so this is where a process is most likely to be killed."""
        indexer, storage, documents = corpus
        embed = indexer.embedder.embed_all
        counts = []

        async def record(texts, **kwargs):
            counts.append((self._counts(vocab)[0], len(storage.points) // 2))
            return await embed(texts, **kwargs)

        indexer.embedder.embed_all = record
        if bulk:
            assert (await indexer.index_all())["indexed"] == 4
        else:
            for document in documents:
                await indexer.index_document(document.id, "shared")
        # A summary and a chunk are embedded for each document.
        assert counts == [(written, written) for written in (0, 0, 1, 1, 2, 2, 3, 3)]
        assert self._counts(vocab) == (4, 4)

    async def test_cancelled_write_is_taken_back(self, vocab, corpus, monkeypatch) -> None:
        indexer, storage, (first, *_) = corpus

        def check():
            assert self._counts(vocab) == (1, 1)

        await self._cancel_at(
            monkeypatch,
            "mcp_docs.indexing.indexer.upsert_fragment_group",
            lambda: indexer.index_document(first.id, "firstterm shared"),
            check,
        )
        assert self._counts(vocab) == (0, 0) and not storage.points

    async def test_cancelled_tag_change_is_taken_back(
        self, store, vocab, corpus, monkeypatch
    ) -> None:
        indexer, storage, (first, *_) = corpus
        await indexer.index_document(first.id, "firstterm shared")
        await indexer.update_document_tags_in_index(store.update_tags(first.id, ["oldtag"]))
        changed = store.update_tags(first.id, ["newtag"])

        def check():
            assert (_doc_freq(vocab, "oldtag"), _doc_freq(vocab, "newtag")) == (0, 1)

        await self._cancel_at(
            monkeypatch,
            "mcp_docs.indexing.indexer.upsert_fragment_group",
            lambda: indexer.update_document_tags_in_index(changed),
            check,
        )
        assert "oldtag" in _summary_point(storage, first.id).payload["content"]
        assert (_doc_freq(vocab, "oldtag"), _doc_freq(vocab, "newtag")) == (1, 0)

    async def test_cancelled_delete_is_completed(self, vocab, corpus) -> None:
        indexer, storage, (first, *_) = corpus
        await indexer.index_document(first.id, "firstterm shared")
        delete = storage.delete_by_filter
        with anyio.CancelScope() as request:

            async def cancel(*args, **kwargs):
                await delete(*args, **kwargs)
                request.cancel()
                await asyncio.sleep(0)

            storage.delete_by_filter = cancel
            await indexer.delete_document_index(first.id)
            await asyncio.sleep(0)
        assert request.cancelled_caught
        assert self._counts(vocab) == (0, 0) and not storage.points

    @pytest.mark.parametrize("force", [False, True])
    async def test_outage_ends_the_pass(self, store, vocab, corpus, force) -> None:
        """Every document would otherwise wait out the whole retry budget."""
        indexer, _, (first, *_) = corpus
        await indexer.index_document(first.id, "firstterm shared")
        embed = indexer.embedder.embed_all
        requests = []

        async def fail_from_third_on(texts, **kwargs):
            requests.append(texts)
            if any("third" in text for text in texts):
                raise EmbeddingUnavailableError("http://embed", 0.0, "embedding offline")
            return await embed(texts, **kwargs)

        indexer.embedder.embed_all = fail_from_third_on
        # Documents are taken from the most recently updated to the oldest.
        for document in reversed(corpus[2]):
            status = store.read(document.id).extraction_status
            store.update(document.id, extraction_status=ExtractionStatus(status))
        result = await indexer.index_all(force=force, include_visuals=True)
        assert len(result["errors"]) == 1 and "embedding offline" in result["errors"][0]
        assert "2 document(s) not indexed" in result["errors"][0]
        assert "outage" not in result and "visuals" not in result
        assert sum("third" in text for texts in requests for text in texts) == 1
        assert not any("fourth" in text for texts in requests for text in texts)
        assert self._counts(vocab) == (2, 2)
        assert _doc_freq(vocab, "thirdterm") == _doc_freq(vocab, "fourthterm") == 0

    async def test_interrupted_pass_keeps_what_was_written(self, vocab, corpus) -> None:
        indexer, storage, _ = corpus
        embed = indexer.embedder.embed_all
        with anyio.CancelScope() as request:

            async def cancel_at_second(texts, **kwargs):
                if any("second" in text for text in texts):
                    request.cancel()
                    await asyncio.sleep(10)
                return await embed(texts, **kwargs)

            indexer.embedder.embed_all = cancel_at_second
            await indexer.index_all()
        assert request.cancelled_caught
        written = len(storage.points) // 2
        assert 0 < written < 4 and self._counts(vocab) == (written, written)
        assert _doc_freq(vocab, "secondterm") == 0


class TestRetryBudgets:
    """A single document must not hold the collection lock as long as bulk indexing may."""

    async def test_single_writes_are_bounded(self, tmp_path, store, vocab, monkeypatch) -> None:
        indexer, _ = _make_indexer(store, vocab)
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        embed = indexer.embedder.embed_all
        budgets = []

        async def record(texts, **kwargs):
            budgets.append(kwargs.get("retry_timeout"))
            return await embed(texts, **kwargs)

        indexer.embedder.embed_all = record
        document = _register(store, tmp_path, "report.txt", "report")
        await indexer.index_document(document.id, "report")
        await indexer.update_document_tags_in_index(store.update_tags(document.id, ["new"]))
        await _rename(store, indexer, document, "b.txt")
        assert set(budgets) == {SINGLE_WRITE_RETRY_TIMEOUT}
        budgets.clear()
        assert (await indexer.index_all(force=True))["indexed"] == 1
        assert set(budgets) == {None}
