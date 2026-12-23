"""MCP server for document management with vector search."""

import atexit
import logging
from typing import Any

from vector_core import AsyncSingleton, sync_cleanup_wrapper, verify_tools_registered

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Importing the tools package registers its tools with the shared mcp instance
from mcp_docs import singletons, tools  # noqa: E402, F401
from mcp_docs.app import mcp  # noqa: E402
from mcp_docs.settings import validate_collection_name  # noqa: E402

# Expected tools for verification (catches silent import failures)
EXPECTED_TOOLS = [
    # Documents
    "register_document",
    "get_document",
    "update_document_tags",
    "delete_document",
    "list_documents",
    "get_document_page_image",
    # Indexing
    "index_documents",
    "get_status",
    # Roots
    "manage_roots",
    # Search
    "search_documents",
    "keyword_search",
]

# ============= Cleanup =============


def _sync_cleanup() -> None:
    """Close initialized services on exit."""
    async_singletons: list[AsyncSingleton[Any]] = [
        singletons._document_processor,
        singletons._document_scanner,
        singletons._document_indexer,
        singletons._search_engine,
    ]
    if any(s.is_initialized for s in async_singletons):
        sync_cleanup_wrapper(singletons.cleanup_async_resources, async_singletons)
    singletons.cleanup_sync_resources()


# Register cleanup handler
atexit.register(_sync_cleanup)


# ============= Main =============


def main() -> None:
    """Run the MCP server."""
    # Validate collection name at startup
    validate_collection_name()

    # Verify all expected tools are registered (catches silent import failures)
    verify_tools_registered(mcp, EXPECTED_TOOLS, "mcp-docs")

    # Run the server - cleanup is handled by atexit.register(_sync_cleanup)
    mcp.run()


if __name__ == "__main__":
    main()
