"""MCP tool modules. Importing them registers their tools with the server."""

from mcp_docs.tools import documents, indexing, roots, search

__all__ = ["documents", "indexing", "roots", "search"]
