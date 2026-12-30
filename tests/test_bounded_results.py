"""Results are bounded unless whole passages are asked for, and say what they leave out."""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from vector_core.embeddings.client import (
    EmbeddingInputRejectedError,
    EmbeddingInputTooLongError,
    EmbeddingRequestTooLargeError,
)
from vector_core.embeddings.sparse import SparseVector
from vector_core.errors import EmbeddingServiceError, EmbeddingUnavailableError
from vector_core.storage.models import Filter, MatchPhrase, MatchValue

from mcp_docs.indexing.chunker import DocumentChunker
from mcp_docs.ops._common import Deps
from mcp_docs.ops.documents import get_document
from mcp_docs.ops.search import keyword_search, search_documents
from mcp_docs.search.engine import (
    EXCERPT_CHARS,
    LEAD_CHARS,
    READ_CHARS,
    DocumentSearchEngine,
    SearchResult,
)

pytestmark = pytest.mark.usefixtures("embedding_generation")

FILLER = "The committee met again.\nNothing was decided about the matter at hand, as usual.\n"


def words(text):
    return re.findall(r"[^\W_]+", text.lower())


class Collection:
    """Points in memory, matched as by a server with full-text indexes."""

    def __init__(self, *payloads):
        self.points = dict(enumerate(payloads, start=1))
        self.read = 0  # Points returned by a scroll
        self.retrieved = []  # IDs of points read with their text
        self.ensure_payload_indexes = AsyncMock()

    async def get_client(self):
        return self

    def matches(self, condition, payload):
        if isinstance(condition, Filter):
            return any(self.matches(option, payload) for option in condition.should)
        value = payload.get(condition.key)
        if isinstance(condition.match, MatchPhrase):
            text, phrase = words(value or ""), words(condition.match.phrase)
            return any(text[i : i + len(phrase)] == phrase for i in range(len(text)))
        assert isinstance(condition.match, MatchValue)
        return value == condition.match.value

    async def scroll_records(self, collection, conditions, *, payload_fields, limit=1000):
        assert "content" not in payload_fields
        for point_id, payload in self.points.items():
            if all(self.matches(condition, payload) for condition in conditions):
                self.read += 1
                fields = {key: payload[key] for key in payload_fields if key in payload}
                yield SimpleNamespace(id=point_id, payload=fields)

    async def retrieve(self, collection, *, ids, with_payload, with_vectors):
        self.retrieved += ids
        return [SimpleNamespace(id=key, payload=self.points[key]) for key in reversed(ids)]


def engine_for(*payloads):
    engine = DocumentSearchEngine(Collection(*payloads), AsyncMock(), MagicMock(), "docs")
    return engine, Deps(get_search_engine=AsyncMock(return_value=engine))


def document(filename, *chunks, title=None, tags=(), doc_type="txt"):
    """The payloads of an indexed document: its summary and its chunks."""
    common = {
        "document_id": str(uuid4()),
        "filename": filename,
        "path": f"/docs/{filename}",
        "doc_type": doc_type,
        "title": title,
        "tags": list(tags),
    }
    parts = [filename, title, tags and f"Tags: {', '.join(tags)}"]
    summary = {**common, "type": "document", "content": " | ".join(filter(None, parts))}
    return [
        summary,
        *(
            {**common, "type": "doc_chunk", "chunk_index": index, "content": text}
            for index, text in enumerate(chunks)
        ),
    ]


def excerpt(text, query=None, full=False, **payload):
    payload = {"document_id": str(uuid4()), "content": text, **payload}
    return SearchResult.from_payload(payload, query=query, full=full).to_dict()


class TestExcerpt:
    def test_shows_the_match_with_its_context(self):
        text = FILLER * 200 + "The Annual\nReport covers the harbor project.\n" + FILLER * 200
        hit = excerpt(text, "annual report", char_start=5000)
        assert "The Annual\nReport covers" in hit["content"]
        assert len(hit["content"]) <= EXCERPT_CHARS
        assert (hit["truncated"], hit["content_chars"]) == (True, len(text))
        # Whole lines, at the offsets given for them.
        assert hit["content"].startswith(("The committee", "Nothing was"))
        assert hit["content"].endswith((".", "usual."))
        assert text[hit["char_start"] - 5000 : hit["char_end"] - 5000] == hit["content"]

    def test_prefers_the_phrase_then_most_of_the_words(self):
        apart = f"budget {FILLER * 20}review {FILLER * 20}"
        together = "a review of the harbor budget. "
        hit = excerpt(apart + together + FILLER * 20, "the harbor budget review")
        assert together.strip() in hit["content"]
        phrase = "harbor budget review "
        hit = excerpt(apart + together + FILLER * 20 + phrase + FILLER * 20, phrase)
        assert phrase in hit["content"] and together not in hit["content"]

    def test_common_words_are_no_match(self):
        text = "the " + FILLER * 20 + "the turbine " + FILLER * 20
        assert "turbine" in excerpt(text, "the turbine of the plant")["content"]

    def test_without_a_match_shows_the_beginning(self):
        text = FILLER * 200
        for query in (None, "unrelated", "?!"):
            hit = excerpt(text, query)
            assert text.startswith(hit["content"]) and hit["truncated"]
            assert EXCERPT_CHARS - LEAD_CHARS <= len(hit["content"]) <= EXCERPT_CHARS
            assert hit["content"].endswith((".", "usual."))

    def test_short_passages_and_full_content_are_whole(self):
        assert excerpt("short text", "text")["content"] == "short text"
        assert excerpt("short text", "text")["truncated"] is False
        text = FILLER * 200
        hit = excerpt(text, "decided", full=True, char_start=0)
        assert hit["content"] == text and hit["truncated"] is False
        assert (hit["char_start"], hit["char_end"], hit["content_chars"]) == (0, *[len(text)] * 2)

    @given(
        st.lists(st.sampled_from(["a", " ", "\n", "._é", "needle", "x" * 300]), max_size=60),
        st.sampled_from([None, "needle", "a needle", "x" * 300, "é"]),
    )
    @settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_is_always_an_exact_slice(self, parts, query):
        text = "".join(parts)
        hit = excerpt(text, query, char_start=7)
        content = hit["content"]
        assert text[hit["char_start"] - 7 : hit["char_end"] - 7] == content
        assert len(content) <= EXCERPT_CHARS
        assert hit["truncated"] == (len(content) < len(text))
        if query == "needle" and query in words(text):
            assert query in words(content)


class TestSearchDocuments:
    @pytest.fixture
    def search(self):
        """Search a collection that holds one long and one short passage."""
        long, short = (document("a.txt", FILLER * 200), document("b.txt", "short"))
        hits = [
            SimpleNamespace(id=i, score=0.5, payload=p) for i, p in enumerate([long[1], short[1]])
        ]
        engine, deps = engine_for()
        engine._searcher = AsyncMock()

        async def run(**kwargs):
            engine._searcher.search.side_effect = lambda **call: hits[: call["limit"]]
            return await search_documents("matter", deps=deps, **kwargs)

        return run

    async def test_hits_are_bounded_by_default(self, search):
        result = await search()
        first, second = result["results"]
        assert len(first["content"]) <= EXCERPT_CHARS and first["truncated"]
        assert first["content_chars"] == len(FILLER) * 200
        assert (second["content"], second["truncated"]) == ("short", False)
        assert (await search(include_full_content=True))["results"][0]["content"] == FILLER * 200

    async def test_tells_whether_there_are_more(self, search):
        assert (await search(limit=2))["truncated"] is False
        result = await search(limit=1)
        assert len(result["results"]) == 1 and result["truncated"] is True

    @pytest.mark.parametrize("during_binding", [False, True])
    async def test_outage_preserves_filters_grouping_and_limit(self, monkeypatch, during_binding):
        engine, deps = engine_for()
        outage = EmbeddingUnavailableError("https://example.invalid", 1)
        engine.embedder.embed_single_cached.side_effect = outage
        if during_binding:
            monkeypatch.setattr(
                "mcp_docs.embedding.ensure_embedding_collection", AsyncMock(side_effect=outage)
            )
        active = AsyncMock(return_value="published")
        monkeypatch.setattr("mcp_docs.search.engine.active_embedding_collection", active)
        engine.global_vocab.vectorize_query.return_value = SparseVector(indices=[12], values=[0.2])
        engine._searcher = AsyncMock(sparse_weight=0.8)
        engine._searcher.search.return_value = [
            SimpleNamespace(score=0.9, payload=document(name, "report" + FILLER * 20)[1])
            for name in ("a.txt", "b.txt")
        ]
        found = await search_documents(
            "report", limit=1, doc_type="txt", tags=[" Work "], include_chunks=False, deps=deps
        )
        active.assert_awaited_once_with(engine.storage, "docs")
        request = engine._searcher.search.await_args.kwargs
        assert request["collection"] == "published" and request["limit"] == 2
        assert request["dense_weight"] == 0 and request["sparse_query"].indices == [12]
        assert request["group_by"] == "document_id"
        assert [(f.key, f.match.value) for f in request["filter_conditions"][-2:]] == [
            ("doc_type", "txt"), ("tags", "work")
        ]
        assert found["truncated"] and "keyword only" in found["notes"][0]
        assert len(found["results"]) == 1 and found["results"][0]["truncated"]

    @pytest.mark.parametrize("reason", ["visual", "no collection", "disabled"])
    async def test_outage_without_a_keyword_fallback_remains_an_error(self, monkeypatch, reason):
        engine, deps = engine_for()
        engine.embedder.supports_modality = MagicMock(return_value=True)
        engine.embedder.embed_single_cached.side_effect = EmbeddingUnavailableError("unused", 1)
        engine.global_vocab.vectorize_query.return_value.indices = [1]
        engine._searcher = AsyncMock(sparse_weight=0 if reason == "disabled" else 1)
        monkeypatch.setattr(
            "mcp_docs.search.engine.active_embedding_collection",
            AsyncMock(return_value=None if reason == "no collection" else "published"),
        )
        with pytest.raises(EmbeddingUnavailableError):
            await search_documents(
                "report", modality="visual" if reason == "visual" else "text", deps=deps
            )
        engine._searcher.search.assert_not_awaited()

    async def test_outage_with_a_query_of_unknown_words_finds_nothing(self, monkeypatch):
        engine, deps = engine_for()
        engine.embedder.embed_single_cached.side_effect = EmbeddingUnavailableError("unused", 1)
        engine.global_vocab.vectorize_query.return_value = SparseVector(indices=[], values=[])
        engine._searcher = AsyncMock(sparse_weight=1)
        monkeypatch.setattr(
            "mcp_docs.search.engine.active_embedding_collection", AsyncMock(return_value="docs")
        )
        found = await search_documents("zyxwvut", deps=deps)
        assert found["results"] == [] and "keyword only" in found["notes"][0]

    @pytest.mark.parametrize(
        "error",
        [
            EmbeddingInputRejectedError(400, "model not found"),
            EmbeddingRequestTooLargeError("query refused (413)"),
            EmbeddingInputTooLongError(0, "query", 153, 128, "bytes"),
            EmbeddingServiceError("Embedding service error: 401 - model not found"),
        ],
    )
    async def test_refused_query_is_searched_by_keyword(self, monkeypatch, error):
        engine, deps = engine_for()
        engine.embedder.supports_modality = MagicMock(return_value=True)
        engine.embedder.embed_single_cached.side_effect = error
        engine.global_vocab.vectorize_query.return_value = SparseVector(indices=[1], values=[1.0])
        engine._searcher = AsyncMock(sparse_weight=1)
        hit = SimpleNamespace(score=0.9, payload=document("a.txt", "report")[1])
        engine._searcher.search.return_value = [hit]
        monkeypatch.setattr(
            "mcp_docs.search.engine.active_embedding_collection", AsyncMock(return_value="docs")
        )
        found = await search_documents("report", deps=deps)
        assert [row["filename"] for row in found["results"]] == ["a.txt"]
        assert str(error) in found["notes"][0] and "keyword only" in found["notes"][0]
        if isinstance(error, ValueError):
            refused = await search_documents("report", modality="visual", deps=deps)
            assert refused["error_code"] == "validation_failed"

    async def test_reading_needs_no_embedding_service(
        self, monkeypatch, document_store, sample_text
    ):
        monkeypatch.setattr(
            "mcp_docs.embedding.ensure_embedding_collection",
            AsyncMock(side_effect=EmbeddingUnavailableError("https://example.invalid", 1)),
        )
        registered = document_store.register(sample_text)
        points = document("a.txt", "annual report")
        for payload in points:
            payload["document_id"] = str(registered.id)
        engine, deps = engine_for(*points)
        deps = Deps(
            get_document_store=lambda: document_store, get_search_engine=deps.get_search_engine
        )
        assert len((await keyword_search("annual", deps=deps))["results"]) == 1
        shown = await get_document(str(sample_text), include_chunks=True, deps=deps)
        assert shown["total_chunks"] == 1
        read = await get_document(str(sample_text), start_char=7, deps=deps)
        assert read["content"] == "report"
        client = SimpleNamespace(
            scroll=AsyncMock(return_value=([SimpleNamespace(id=2, vector={"dense": [1.0]})], None)),
            query_points_groups=AsyncMock(return_value=SimpleNamespace(groups=[])),
        )
        monkeypatch.setattr(engine.storage, "get_client", AsyncMock(return_value=client))
        similar = await search_documents(similar_to=str(sample_text), deps=deps)
        assert similar["results"] == []


class TestKeywordSearch:
    async def test_names_come_first_and_documents_once(self):
        body = document("notes.txt", *[f"{FILLER * 20}An Annual report. {FILLER * 20}"] * 50)
        named = document("Annual-Report.pdf", "Unrelated body")
        titled = document("scan.pdf", title="The annual report")
        other = document("other.txt", "annual summary, report")
        foreign = {"type": "doc_chunk", "content": "annual report", "document_id": "unknown"}
        engine, deps = engine_for(foreign, *body, *named, *titled, *other)
        result = await keyword_search(" annual report ", deps=deps)
        assert [row["filename"] for row in result["results"]] == [
            "Annual-Report.pdf",
            "scan.pdf",
            "notes.txt",
        ]
        assert result["truncated"] is False and result["notes"] == []
        named_hit, _, body_hit = result["results"]
        assert named_hit["id"] == named[0]["document_id"] and "score" not in named_hit
        assert named_hit["content"] == "Annual-Report.pdf" and not named_hit["truncated"]
        assert "An Annual report." in body_hit["content"]
        assert len(body_hit["content"]) <= EXCERPT_CHARS and body_hit["truncated"]
        # Only the text of what is returned was read.
        assert len(engine.storage.retrieved) == 3
        full = await keyword_search("annual report", include_full_content=True, deps=deps)
        assert full["results"][2]["content"] == body[1]["content"]

    async def test_limit_counts_documents_and_reports_more(self):
        documents = [document(f"{name}.txt", *["the invoice"] * 9) for name in "abcde"]
        engine, deps = engine_for(*(payload for points in documents for payload in points))
        result = await keyword_search("invoice", limit=3, deps=deps)
        assert [row["filename"] for row in result["results"]] == ["a.txt", "b.txt", "c.txt"]
        assert result["truncated"] is True
        assert engine.storage.read == 3 * 9 + 1  # Stops at the document after the last
        assert (await keyword_search("invoice", limit=5, deps=deps))["truncated"] is False

    async def test_default_limit(self):
        points = [document(f"invoice {number}.txt")[0] for number in range(25)]
        _, deps = engine_for(*points)
        result = await keyword_search("invoice", deps=deps)
        assert len(result["results"]) == 20 and result["truncated"] is True

    async def test_fields_and_type(self):
        points = [
            *document("report.pdf", "nothing", doc_type="pdf"),
            *document("a.txt", "a report"),
        ]
        _, deps = engine_for(*points)

        async def found(**options):
            result = await keyword_search("report", deps=deps, **options)
            return {row["filename"] for row in result["results"]}

        assert await found() == {"report.pdf", "a.txt"}
        assert await found(search_content=False) == {"report.pdf"}
        assert await found(search_filename=False) == {"a.txt"}
        assert await found(doc_type="txt") == {"a.txt"}
        for options in ({"search_filename": False, "search_content": False}, {"doc_type": "x"}):
            result = await keyword_search("report", deps=deps, **options)
            assert result["error_code"] in {"validation_failed", "invalid_input"}


    @pytest.mark.parametrize(
        ("keyword", "in_names", "in_content"),
        [
            ("draft", True, False),  # Only the filename has it.
            ("Cash_Flow", False, True),  # The title has it,
            ("fiscal year", False, True),  # or a tag,
            ("tags", False, False),  # or just the label of the tags,
            ("txt cash", False, False),  # or the filename together with the title.
        ],
    )
    async def test_summaries_match_by_name_title_or_tag(self, keyword, in_names, in_content):
        """Their content holds all of these."""
        points = document("q3-draft.txt", title="Cash flow", tags=["fiscal year", "2024"])
        assert points[0]["content"] == "q3-draft.txt | Cash flow | Tags: fiscal year, 2024"
        _, deps = engine_for(*points)
        for names, content in ((True, True), (True, False), (False, True)):
            result = await keyword_search(
                keyword, search_filename=names, search_content=content, deps=deps
            )
            expected = (names and in_names) or (content and in_content)
            assert len(result["results"]) == expected, (names, content)


class TestDocumentChunks:
    @pytest.fixture
    def read(self, document_store, sample_text):
        """Read chunks of a registered document that has 25, stored in reverse order."""
        registered = document_store.register(sample_text)
        self.text = FILLER * 100
        payloads = document("sample.txt", *[f"{index} {self.text}" for index in range(25)])
        for payload in payloads:
            payload.update(document_id=str(registered.id), char_start=100)
        marker = {
            "schema": 1,
            "parent_id": 1,
            "source_hash": "0" * 64,
            "start": 10,
            "end": 20,
            "index": 1,
            "count": 2,
        }
        derived = {**payloads[1], "content": "derived", "embedding_fragment": marker}
        engine, deps = engine_for(derived, *reversed(payloads), *document("other.txt", "other"))
        self.storage = engine.storage
        deps = Deps(
            get_document_store=lambda: document_store, get_search_engine=deps.get_search_engine
        )

        async def run(**kwargs):
            return await get_document(str(sample_text), include_chunks=True, deps=deps, **kwargs)

        return run

    async def test_first_page_of_previews(self, read):
        result = await read()
        assert (result["total_chunks"], result["truncated"]) == (25, True)
        assert [chunk["chunk_index"] for chunk in result["chunks"]] == list(range(10))
        first = result["chunks"][0]
        assert first["content"].startswith("0 The committee") and first["truncated"] is True
        assert len(first["content"]) <= EXCERPT_CHARS
        assert first["content_chars"] == len(self.text) + 2
        assert (first["char_start"], first["char_end"]) == (100, 100 + len(first["content"]))
        # What the document already says is not repeated, and other chunks were not read.
        assert not {"path", "title", "tags", "document_id", "score"} & first.keys()
        assert len(self.storage.retrieved) == 10

    async def test_following_pages(self, read):
        result = await read(chunk_offset=20, chunk_limit=10)
        assert [chunk["chunk_index"] for chunk in result["chunks"]] == list(range(20, 25))
        # These are all chunks, but not all of their text.
        assert result["truncated"] is True and "--chunk-offset" not in str(result["notes"])
        assert f"--from {result['chunks'][0]['char_end']} " in result["notes"][0]
        result = await read(chunk_offset=20, include_full_content=True)
        assert result["truncated"] is False and "notes" not in result
        result = await read(chunk_offset=99)
        assert (result["chunks"], result["total_chunks"], result["truncated"]) == ([], 25, False)

    async def test_whole_chunks_on_request(self, read):
        result = await read(chunk_offset=3, chunk_limit=1, include_full_content=True)
        (chunk,) = result["chunks"]
        assert chunk["content"] == f"3 {self.text}" and chunk["truncated"] is False
        assert result["truncated"] is True  # There are more chunks.
        assert "--chunk-offset 4 " in result["notes"][0]


class TestReading:
    """A document's text can be read from any character on, in bounded steps."""

    @pytest.fixture
    def read(self, document_store, sample_text):
        registered = document_store.register(sample_text)
        self.text = "".join(f"Line {i} of the report. {FILLER}" for i in range(400))
        chunks = DocumentChunker(max_chars=9000, overlap_chars=500).chunk(registered.id, self.text)
        self.payloads = document("sample.txt", *[chunk.content for chunk in chunks.chunks])
        for payload in self.payloads:
            payload["document_id"] = str(registered.id)
        for payload, chunk in zip(self.payloads[1:], chunks.chunks, strict=True):
            payload.update(char_start=chunk.char_start, char_end=chunk.char_end)
        self.engine, deps = engine_for(*reversed(self.payloads))
        deps = Deps(
            get_document_store=lambda: document_store, get_search_engine=deps.get_search_engine
        )

        async def run(start, **kwargs):
            return await get_document(str(sample_text), start_char=start, deps=deps, **kwargs)

        return run

    async def test_pages_make_up_the_document(self, read):
        text, position = "", 0
        while True:
            page = await read(position)
            assert page["char_start"] == position and page["total_chars"] == len(self.text)
            assert 0 < len(page["content"]) <= READ_CHARS
            text += page["content"]
            position = page["char_end"]
            if not page["truncated"]:
                break
            assert f"--from {position} " in page["notes"][0]
        assert text == self.text and "notes" not in page

    async def test_reads_on_from_a_hit(self, read):
        hit = SearchResult.from_payload(self.payloads[3], query="line 200 of").to_dict()
        assert self.text[hit["char_start"] : hit["char_end"]] == hit["content"]
        page = await read(hit["char_start"] - 100)
        assert page["content"].startswith(self.text[hit["char_start"] - 100 : hit["char_end"]])
        # Only the chunks that have this text were read.
        assert len(self.engine.storage.retrieved) <= 2

    async def test_beyond_the_end(self, read):
        page = await read(len(self.text) + 5)
        assert (page["content"], page["truncated"]) == ("", False)
        assert (await read(-5))["char_start"] == 0
        assert (await read(0, include_chunks=True))["error_code"] == "invalid_input"

    async def test_missing_text_is_an_error_that_names_the_repair(self, read):
        storage = self.engine.storage
        first = next(key for key, p in storage.points.items() if p.get("char_start") == 0)
        del storage.points[first]
        page = await read(0)
        assert page["error_code"] == "conflict" and "`docs index " in page["message"]
        # The next chunk may begin close by, but the text before it is still missing.
        page = await read(8000)
        assert page["error_code"] == "conflict" and "character 8000 on" in page["message"]
        assert (await read(self.payloads[2]["char_start"]))["content"]

    async def test_no_text_is_an_error_unless_the_document_is_empty(self, read, document_store):
        self.engine.storage.points.clear()
        (registered,) = document_store.iter_all()
        document_store.update(registered.id, word_count=0)
        page = await read(0)
        assert (page["content"], page["total_chars"], page["truncated"]) == ("", 0, False)
        document_store.update(registered.id, word_count=5)
        page = await read(0)
        assert page["error_code"] == "conflict" and "`docs index " in page["message"]

    async def test_whitespace_between_chunks_is_skipped(self, read):
        for payload in self.payloads[1:]:
            payload["char_start"] += 10
            payload["char_end"] += 10
        page = await read(0)
        assert page["char_start"] == 10 and page["content"][:5000] == self.text[:5000]

    async def test_chunks_without_offsets_follow_each_other(self, read):
        for payload in self.payloads[1:]:
            del payload["char_start"], payload["char_end"]
        whole = "".join(payload["content"] for payload in self.payloads[1:])
        page = await read(8500)
        assert page["total_chars"] == len(whole)
        assert page["content"] == whole[8500 : page["char_end"]]
