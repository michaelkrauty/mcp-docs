"""keyword_search against a real Qdrant full-text index.

Qdrant's in-memory mode ignores payload indexes, so case-insensitive word and
phrase matching can only be observed on a server. Opt in with
MCP_DOCS_TEST_QDRANT_URL; the test owns a throwaway collection.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from qdrant_client.models import PointStruct, VectorParams
from vector_core import QdrantStorage

from mcp_docs.ops._common import Deps
from mcp_docs.ops.search import keyword_search
from mcp_docs.search.engine import DocumentSearchEngine

from .conftest import requires_qdrant

DOCUMENTS = {
    "a": ("Annual-Report-2024.pdf", "The Auditor reviewed the Annual Report with finance."),
    "b": ("notes.md", "Send the annual report to the auditors on Monday."),
    "c": ("YEAR_END_REPORT.md", "REPORT OF THE AUDITOR, filed in March."),
    "d": ("unrelated.txt", "Reports were handled by the audit team."),
}


@requires_qdrant
async def test_keyword_search_ignores_case_and_matches_whole_words(test_collection_name):
    storage = QdrantStorage()
    client = await storage.get_client()
    await client.create_collection(
        test_collection_name, vectors_config=VectorParams(size=1, distance="Cosine")
    )
    names = {str(uuid4()): name for name in DOCUMENTS}
    points = []
    for document_id, name in names.items():
        filename, content = DOCUMENTS[name]
        for point_type, text in (("document", filename), ("doc_chunk", content)):
            payload = {
                "type": point_type,
                "document_id": document_id,
                "filename": filename,
                "path": f"/{filename}",
                "doc_type": filename.rsplit(".", 1)[1],
                "content": text,
            }
            points.append(PointStruct(id=len(points), vector=[1.0], payload=payload))
    try:
        await client.upsert(test_collection_name, points, wait=True)
        engine = DocumentSearchEngine(
            storage=storage,
            embedder=MagicMock(),
            global_vocab=MagicMock(),
            collection_name=test_collection_name,
        )

        @asynccontextmanager
        async def unbound(*, write, embeds):
            yield

        engine.collection_operation = unbound  # type: ignore[method-assign]
        deps = Deps(get_search_engine=AsyncMock(return_value=engine))

        async def found(keyword, **options):
            result = await keyword_search(keyword=keyword, deps=deps, **options)
            return [names[item["id"]] for item in result["results"]]

        assert set(await found("auditor")) == {"a", "c"}
        assert set(await found("AUDITOR")) == {"a", "c"}
        assert await found("annual report") == ["a", "b"]  # A matching name comes first.
        # A phrase keeps its word order; whole words only.
        assert await found("report annual") == []
        assert await found("aud") == []
        assert set(await found("report", search_content=False)) == {"a", "c"}
        assert await found("annual report", search_content=False) == ["a"]
        assert await found("2024") == ["a"] and await found("2024", search_filename=False) == []
        assert await found("report", doc_type="pdf") == ["a"]

        schema = (await client.get_collection(test_collection_name)).payload_schema
        assert {"content", "filename"} <= set(schema)
        assert all(schema[field].params.lowercase for field in ("content", "filename"))
    finally:
        await client.delete_collection(test_collection_name)
        await storage.close()
