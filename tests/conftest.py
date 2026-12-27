"""Shared pytest fixtures for mcp-docs tests."""

import atexit
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

# Pydantic matches environment names case-insensitively. Remove every spelling
# before setting defaults, including credentials, OCR and collection overrides.
for key in list(os.environ):
    if key.upper().startswith(("VECTOR_", "DOCS_")) or key.upper() in {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    }:
        del os.environ[key]

# Stdio subprocesses inherit HOME but not necessarily the service settings.
_test_state = tempfile.TemporaryDirectory(prefix="mcp-docs-tests-")
TEST_DATA_DIR = Path(_test_state.name)
atexit.register(_test_state.cleanup)
_QDRANT_URL = os.environ.get("MCP_DOCS_TEST_QDRANT_URL", "").strip().rstrip("/")
_EMBEDDING_URL = (
    os.environ.get("MCP_DOCS_TEST_EMBEDDING_URL", "").strip().rstrip("/").removesuffix("/v1")
)
_EMBEDDING_MODEL = os.environ.get("MCP_DOCS_TEST_EMBEDDING_MODEL", "").strip()
# An unsupported scheme fails before opening a socket, even on a host with local services.
_OFFLINE = "offline://disabled"
os.environ.update(
    HOME=str(TEST_DATA_DIR),
    XDG_CONFIG_HOME=str(TEST_DATA_DIR / ".config"),
    XDG_CACHE_HOME=str(TEST_DATA_DIR / ".cache"),
    XDG_DATA_HOME=str(TEST_DATA_DIR / ".local/share"),
    VECTOR_SHARED_DATA_DIR=str(TEST_DATA_DIR / "data"),
    VECTOR_CACHE_DIR=str(TEST_DATA_DIR / "cache"),
    VECTOR_EMBEDDING_CONFIG="",
    DOCS_CONFIG="",
    VECTOR_QDRANT_URL=_QDRANT_URL or _OFFLINE,
    VECTOR_EMBEDDING_MODEL=_EMBEDDING_MODEL,
    VECTOR_EMBEDDING_DOCUMENT_RETRY_TIMEOUT_SECONDS="0",
    VECTOR_EMBEDDING_QUERY_RETRY_TIMEOUT_SECONDS="0",
)


def qdrant_available() -> bool:
    """Check the selected test Qdrant, if any."""
    if not _QDRANT_URL:
        return False
    try:
        return httpx.get(f"{_QDRANT_URL}/collections", timeout=2.0).status_code == 200
    except (httpx.HTTPError, httpx.InvalidURL):
        return False


def _probe_embedding_service() -> int | None:
    """Check the selected model and get its width before any settings are cached."""
    if not _EMBEDDING_URL:
        return None
    try:
        response = httpx.post(
            f"{_EMBEDDING_URL}/v1/embeddings",
            json={"model": _EMBEDDING_MODEL, "input": "probe"},
            timeout=10.0,
        )
        if response.status_code != 200:
            return None
        vector = response.json()["data"][0]["embedding"]
        return len(vector) if isinstance(vector, list) and vector else None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, LookupError, TypeError):
        return None


_QDRANT_AVAILABLE = qdrant_available()
# Never pair a real endpoint with the fallback width used by offline tests.
_EMBEDDING_DIM = _probe_embedding_service()
os.environ["VECTOR_EMBEDDING_URL"] = _EMBEDDING_URL if _EMBEDDING_DIM else _OFFLINE
os.environ["VECTOR_EMBEDDING_DIM"] = str(_EMBEDDING_DIM or 128)

from vector_core.settings import settings as _vector_settings  # noqa: E402

# Read them now, so that no test which changes the environment is the first to.
_ = _vector_settings.cache_dir


requires_qdrant = pytest.mark.skipif(
    not _QDRANT_AVAILABLE,
    reason="Set MCP_DOCS_TEST_QDRANT_URL to an available test service",
)

requires_embedding = pytest.mark.skipif(
    not _EMBEDDING_DIM,
    reason="Set MCP_DOCS_TEST_EMBEDDING_URL to an available test service",
)

requires_services = pytest.mark.skipif(
    not (_QDRANT_AVAILABLE and _EMBEDDING_DIM),
    reason="Qdrant and/or embedding service not available",
)


@pytest.fixture(autouse=True)
def isolated_embedding_config(monkeypatch):
    """Ignore the host's embedding.toml and drop settings cached by other tests."""
    from vector_core.settings import clear_service_settings_cache

    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", "")
    clear_service_settings_cache()
    yield
    clear_service_settings_cache()


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def test_collection_name():
    """Generate unique test collection name."""
    return f"docs_test_{uuid4().hex[:12]}"


@pytest.fixture
async def qdrant_storage():
    """Create QdrantStorage instance for testing."""
    from vector_core import QdrantStorage

    if not _QDRANT_URL:
        pytest.skip("Set MCP_DOCS_TEST_QDRANT_URL to an isolated test service")
    storage = QdrantStorage(url=_QDRANT_URL)
    yield storage
    await storage.close()


@pytest.fixture
def embedding_generation(monkeypatch):
    """Keep legacy unit tests focused on their mocked storage operations."""

    async def ensure(storage, logical_name, embedder, resolver, **kwargs):
        return SimpleNamespace(physical_name=logical_name)

    @asynccontextmanager
    async def lock(storage, logical_name):
        yield

    monkeypatch.setattr(
        "mcp_docs.embedding.ensure_embedding_collection", AsyncMock(side_effect=ensure)
    )
    monkeypatch.setattr("mcp_docs.embedding.embedding_collection_lock", lock)
    monkeypatch.setattr(
        "mcp_docs.embedding.active_embedding_collection",
        AsyncMock(side_effect=lambda storage, logical_name: logical_name),
    )


@pytest.fixture
async def test_collection(qdrant_storage, test_collection_name):
    """Create a test collection and clean up after."""
    await qdrant_storage.create_collection(test_collection_name)
    yield test_collection_name
    try:
        await qdrant_storage.delete_collection(test_collection_name)
    except Exception:
        pass


@pytest.fixture
def sample_pdf(temp_dir: Path) -> Path:
    """Create a sample PDF for testing (minimal valid PDF)."""
    file_path = temp_dir / "sample.pdf"
    # Minimal PDF structure
    file_path.write_bytes(
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj 2 0 "
        b"obj<</Type/Pages/Count 0/Kids[]>>endobj xref\n0 3\n0000000000 "
        b"65535 f\n0000000009 00000 n\n0000000052 00000 n\ntrailer<</Size 3"
        b"/Root 1 0 R>>startxref\n101\n%%EOF"
    )
    return file_path


@pytest.fixture
def sample_docx(temp_dir: Path) -> Path:
    """Create a sample DOCX for testing."""
    from docx import Document

    file_path = temp_dir / "sample.docx"
    doc = Document()
    doc.add_heading("Test Document", level=1)
    doc.add_paragraph("This is a test paragraph with some content.")
    doc.save(str(file_path))
    return file_path


@pytest.fixture
def sample_text(temp_dir: Path) -> Path:
    """Create a sample text file for testing."""
    file_path = temp_dir / "sample.txt"
    file_path.write_text(
        "This is a sample text file.\n\n"
        "It contains multiple paragraphs.\n\n"
        "This is useful for testing document extraction."
    )
    return file_path


@pytest.fixture
def sample_markdown(temp_dir: Path) -> Path:
    """Create a sample markdown file for testing."""
    file_path = temp_dir / "sample.md"
    file_path.write_text(
        "# Test Document\n\n"
        "This is a **markdown** file.\n\n"
        "## Section 1\n\n"
        "Some content here.\n\n"
        "## Section 2\n\n"
        "More content here."
    )
    return file_path


@pytest.fixture
def sample_dense_vector():
    """Sample dense vector for testing."""
    from mcp_docs.settings import settings

    return [0.1] * settings.embedding_dim


@pytest.fixture
def sample_sparse_vector():
    """Sample sparse vector for testing."""
    from vector_core.embeddings.sparse import SparseVector

    return SparseVector(
        indices=[0, 5, 10, 15, 100],
        values=[0.5, 0.3, 0.2, 0.15, 0.1],
    )


@pytest.fixture
def document_store(temp_dir: Path):
    """Create a temporary DocumentStore for testing."""
    from mcp_docs.storage.database import DocumentStore

    db_path = temp_dir / "test_docs.db"
    store = DocumentStore(db_path=db_path)
    yield store
    store.close()


@pytest.fixture
async def search_engine(test_collection_name, qdrant_storage):
    """Create DocumentSearchEngine for testing with cleanup."""
    from mcp_docs.search import DocumentSearchEngine

    # Create engine with test collection
    engine = DocumentSearchEngine(collection_name=test_collection_name)
    yield engine
    await engine.close()


@pytest.fixture
def document_root(temp_dir: Path) -> Path:
    """Create a document root directory with sample files."""
    root = temp_dir / "documents"
    root.mkdir()

    # Create some sample files
    (root / "readme.txt").write_text("This is a readme file.")
    (root / "notes.md").write_text("# Notes\n\nSome notes here.")

    subdir = root / "reports"
    subdir.mkdir()
    (subdir / "report.txt").write_text("Quarterly report content.")

    return root
