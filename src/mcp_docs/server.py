"""MCP server for document management with vector search."""

import logging

from vector_core import verify_tools_registered

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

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


def main() -> None:
    """Run the MCP server."""
    # Validate collection name at startup
    validate_collection_name()

    # Verify all expected tools are registered (catches silent import failures)
    verify_tools_registered(mcp, EXPECTED_TOOLS, "mcp-docs")

    # The lifespan closes the async services on the serving event loop.
    try:
        mcp.run()
    finally:
        singletons.cleanup_sync_resources()


if __name__ == "__main__":
    main()
