"""Only dedicated test endpoints and temporary storage may reach the docs suite."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("services", ["none", "qdrant", "both"])
def test_bootstrap_isolates_settings_and_document_database(tmp_path, services):
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    sentinel = ambient / "sentinel"
    sentinel.write_text("untouched")
    environment = {k: v for k, v in os.environ.items() if not k.startswith("MCP_DOCS_TEST_")}
    environment.update(
        HOME=str(ambient),
        https_proxy="http://proxy.invalid",
        VECTOR_CACHE_DIR=str(ambient),
        Vector_Shared_Data_Dir=str(ambient),
        VECTOR_COLLECTION_NAME="shared",
        DOCS_COLLECTION_NAME="shared",
        Docs_Configured_Collection="shared",
        DOCS_CONFIG=str(sentinel),
        Docs_Ocr_Vision_Url="http://ambient.invalid",
        VECTOR_EMBEDDING_CONFIG=str(sentinel),
        VECTOR_QDRANT_URL="http://ambient.invalid",
        VECTOR_EMBEDDING_URL="http://ambient.invalid",
        Vector_Qdrant_Url="http://mixed.invalid",
        Vector_Qdrant_Api_Key="ambient",
        VECTOR_EMBEDDING_API_KEY="ambient",
        Vector_Embedding_Tokenizer_Path=str(sentinel),
        VECTOR_EMBEDDING_DIM="512",
        VECTOR_EMBEDDING_MODEL="ambient",
    )
    if services != "none":
        environment["MCP_DOCS_TEST_QDRANT_URL"] = "http://qdrant.invalid/"
    if services == "both":
        environment.update(
            MCP_DOCS_TEST_EMBEDDING_URL="http://embedding.invalid/v1/",
            MCP_DOCS_TEST_EMBEDDING_MODEL="selected",
        )
    script = """
import os
from pathlib import Path
from unittest.mock import Mock
import httpx
qdrant = "MCP_DOCS_TEST_QDRANT_URL" in os.environ
embedding = "MCP_DOCS_TEST_EMBEDDING_URL" in os.environ
httpx.get = Mock(return_value=httpx.Response(200))
httpx.post = Mock(return_value=httpx.Response(200, json={"data": [{"embedding": [0.0] * 64}]}))
from tests.conftest import TEST_DATA_DIR, requires_embedding, requires_qdrant, requires_services
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore
from vector_core.settings import settings as vector_settings

assert Path.home() == TEST_DATA_DIR
assert "https_proxy" not in os.environ
assert settings.collection_name == settings.ocr_vision_url == ""
assert vector_settings.collection_name is None
for config in (settings, vector_settings):
    assert config.qdrant_api_key is config.embedding_api_key is None
    assert config.embedding_tokenizer_path is None
    assert config.embedding_dim == (64 if embedding else 128)
    assert config.embedding_model == ("selected" if embedding else "")
    assert config.embedding_url == ("http://embedding.invalid" if embedding else "offline://disabled")
    assert config.qdrant_url == ("http://qdrant.invalid" if qdrant else "offline://disabled")
assert requires_qdrant.mark.args == (not qdrant,)
assert requires_embedding.mark.args == (not embedding,)
assert requires_services.mark.args == (not (qdrant and embedding),)
if qdrant:
    httpx.get.assert_called_once_with("http://qdrant.invalid/collections", timeout=2.0)
else:
    httpx.get.assert_not_called()
if embedding:
    httpx.post.assert_called_once_with("http://embedding.invalid/v1/embeddings",
        json={"model": "selected", "input": "probe"}, timeout=10.0)
else:
    httpx.post.assert_not_called()

assert settings.cache_dir == TEST_DATA_DIR / "cache"
assert settings.docs_db_path == TEST_DATA_DIR / "data/documents.db"
DocumentStore().close()
assert settings.docs_db_path.is_file()
print(TEST_DATA_DIR)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert not Path(result.stdout.strip()).exists()
    assert list(ambient.iterdir()) == [sentinel]
    assert sentinel.read_text() == "untouched"
