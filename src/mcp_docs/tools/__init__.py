"""MCP tool modules. Importing them registers their tools with the server."""

from vector_core.mcp import strip_tool_schema_titles

from mcp_docs.app import mcp
from mcp_docs.tools import documents, indexing, roots, search

strip_tool_schema_titles(mcp)

__all__ = ["documents", "indexing", "roots", "search"]
