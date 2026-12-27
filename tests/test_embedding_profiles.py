"""Embedding profile scoping and the read-only embedding status tool."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, SparseVector
from vector_core import EmbeddingClient, QdrantStorage
from vector_core.settings import clear_service_settings_cache
from vector_core.storage.embedding_migration import (
    EmbeddingMigrationError,
    ensure_embedding_collection,
)

from mcp_docs.embedding import document_embedding_text
from mcp_docs.indexing import DocumentIndexer
from mcp_docs.ops import indexing
from mcp_docs.search import DocumentSearchEngine
from mcp_docs.settings import settings

PROFILES = """
active = "shared"

[servers]
mcp-docs = "docs"

[profiles.shared]
model = "shared-model"
dim = 768

[profiles.docs]
url = "http://127.0.0.1:1"
model = "docs-model"
dim = 64
cache_namespace = "docs-v1"
api_key = "secret-token"
query_suffix = "<q>"
document_suffix = "<d>"
query_request_instruction = "find"
dimensions_param = 64
auto_migrate = "never"
inline_migration_max_points = 7
"""


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    for name in ("MODEL", "DIM", "URL", "CACHE_NAMESPACE", "AUTO_MIGRATE", "PROFILE_NAME"):
        monkeypatch.delenv(f"VECTOR_EMBEDDING_{name}", raising=False)
    path = tmp_path / "embedding.toml"

    def write(text):
        path.write_text(text)
        clear_service_settings_cache()

    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", str(path))
    monkeypatch.setenv("VECTOR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("VECTOR_COLLECTION_NAME", "documents")
    write(PROFILES)
    return write


@pytest.fixture
async def memory_storage(monkeypatch):
    client = AsyncQdrantClient(location=":memory:")

    def create(**kwargs):
        storage = QdrantStorage(url="http://isolated.invalid", **kwargs)
        storage._client = client
        storage.close = AsyncMock()
        return storage

    monkeypatch.setattr("vector_core.QdrantStorage", create)
    yield create(embedding_dim=64)
    await client.close()


def fake_embedder():
    embedder = EmbeddingClient.from_settings(settings)
    vector = [1.0] + [0.0] * 63
    embedder.embed_single = AsyncMock(return_value=vector)
    embedder.embed_all = AsyncMock(side_effect=lambda texts, **kwargs: [vector for _ in texts])
    return embedder


async def build_generation(storage):
    await ensure_embedding_collection(
        storage, "documents", fake_embedder(), document_embedding_text
    )


async def snapshot(storage):
    client = await storage.get_client()
    collections = sorted(await storage.list_collections(prefix=""))
    return (
        collections,
        (await client.get_aliases()).aliases,
        [await client.scroll(name, with_vectors=True) for name in collections],
    )


def assert_docs_client(embedder):
    assert embedder.model == "docs-model"
    assert embedder.dim == 64
    assert embedder.cache_namespace == "docs-v1"
    assert embedder._api_key == "secret-token"
    assert (embedder.query_suffix, embedder.document_suffix) == ("<q>", "<d>")
    assert embedder.query_request_instruction == "find"
    assert embedder.dimensions_param == 64
    assert embedder.auto_migrate == "never"
    assert embedder.inline_migration_max_points == 7


async def test_server_profile_reaches_indexer_and_search(profiles):
    assert settings.active_embedding_profile == "docs"
    for owner in (
        DocumentIndexer(MagicMock(), global_vocab=MagicMock()),
        DocumentSearchEngine(global_vocab=MagicMock()),
    ):
        await owner._ensure_components()
        try:
            assert_docs_client(owner.embedder)
            assert owner.storage.embedding_dim == 64
        finally:
            await owner.close()


async def test_active_profile_applies_without_a_server_override(profiles):
    profiles(PROFILES.replace('mcp-docs = "docs"', ""))
    assert settings.active_embedding_profile == "shared"
    assert EmbeddingClient.from_settings(settings).model == "shared-model"


async def test_auto_migrate_never_refuses_to_reembed(profiles, memory_storage):
    await build_generation(memory_storage)
    client = await memory_storage.get_client()
    active = (await client.get_aliases()).aliases[0].collection_name
    await client.upsert(
        active,
        [
            PointStruct(
                id=1,
                vector={
                    "dense": [1.0] + [0.0] * 63,
                    "sparse": SparseVector(indices=[1], values=[1.0]),
                },
                payload={"type": "document", "content": "text"},
            )
        ],
    )
    profiles(PROFILES.replace("docs-model", "new-model"))
    before = await snapshot(memory_storage)
    engine = DocumentSearchEngine(memory_storage, fake_embedder(), MagicMock(), "documents")
    with pytest.raises(EmbeddingMigrationError):
        async with engine.collection_operation(write=False):
            pass
    assert await snapshot(memory_storage) == before


async def test_status_matches_active_generation(profiles, memory_storage):
    await build_generation(memory_storage)
    before = await snapshot(memory_storage)

    status = await indexing.get_embedding_status()

    (generation,) = status.pop("generations")
    fingerprint = EmbeddingClient.from_settings(settings).configured_identity().document_fingerprint
    assert status == {
        "active_embedding_profile": "docs",
        "embedding_model": "docs-model",
        "embedding_dim": 64,
        "embedding_input_encoding": "text",
        "embedding_cache_namespace": "docs-v1",
        "embedding_auto_migrate": "never",
        "embedding_inline_migration_max_points": 7,
        "logical_collection_name": "documents",
        "document_fingerprint": fingerprint,
        "matches_active": True,
    }
    assert set(generation) == {
        "collection",
        "active",
        "state",
        "epoch",
        "model",
        "dimension",
        "document_fingerprint",
        "points",
        "copied_sources",
        "total_sources",
        "previous_collection",
        "updated_at",
    }
    assert generation["active"] is True
    assert generation["state"] == "ready"
    assert (generation["model"], generation["dimension"]) == ("docs-model", 64)
    assert generation["document_fingerprint"] == fingerprint
    assert await snapshot(memory_storage) == before


@pytest.mark.parametrize("policy", ["always", "never"])
async def test_status_reports_mismatch_without_migrating(
    policy, profiles, memory_storage, monkeypatch
):
    await build_generation(memory_storage)
    profiles(
        PROFILES.replace("docs-model", "new-model").replace(
            'auto_migrate = "never"', f'auto_migrate = "{policy}"'
        )
    )
    request = AsyncMock(side_effect=AssertionError("contacted the embedding backend"))
    monkeypatch.setattr(EmbeddingClient, "_get_client", request)
    before = await snapshot(memory_storage)

    status = await indexing.get_embedding_status()

    assert status["matches_active"] is False
    assert status["embedding_model"] == "new-model"
    assert status["generations"][0]["model"] == "docs-model"
    assert status["document_fingerprint"] != status["generations"][0]["document_fingerprint"]
    request.assert_not_awaited()
    assert await snapshot(memory_storage) == before


async def test_status_of_empty_index(profiles, memory_storage):
    status = await indexing.get_embedding_status()
    assert status["generations"] == []
    assert status["matches_active"] is None
    assert status["document_fingerprint"]
    assert await snapshot(memory_storage) == ([], [], [])


async def test_status_with_unknown_dimension(profiles, memory_storage):
    await build_generation(memory_storage)
    profiles(PROFILES.replace("dim = 64\n", "", 1))
    status = await indexing.get_embedding_status()
    assert status["embedding_dim"] == 0
    assert status["document_fingerprint"] is None
    assert status["matches_active"] is None
    assert len(status["generations"]) == 1


async def test_status_errors(profiles, memory_storage, monkeypatch):
    monkeypatch.setattr(
        "vector_core.list_embedding_generations", AsyncMock(side_effect=RuntimeError("down"))
    )
    assert "down" in str(await indexing.get_embedding_status())
    monkeypatch.delenv("VECTOR_COLLECTION_NAME")
    clear_service_settings_cache()
    assert "VECTOR_COLLECTION_NAME" in str(await indexing.get_embedding_status())


async def test_status_uses_one_connection_for_inventory_and_layouts(
    profiles, memory_storage, monkeypatch
):
    await build_generation(memory_storage)
    store = MagicMock()
    store.queue_counts.return_value = {"indexed": 1}
    store.list_indexed.return_value = {"missing": True}
    make_storage = MagicMock(return_value=memory_storage)
    monkeypatch.setattr("vector_core.QdrantStorage", make_storage)
    status = await indexing.get_status(deps=indexing.Deps(get_document_store=lambda: store))
    assert status["embedding"]["matches_active"] is True
    assert status["unindexed"] == {"count": 1, "ids": ["missing"]}
    make_storage.assert_called_once_with()
    memory_storage.close.assert_awaited_once_with()
