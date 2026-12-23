"""MCP Docs - Document management with vector search."""

__version__ = "2.0.0"


def main() -> None:
    """Run the MCP server."""
    from mcp_docs.__main__ import main as _main

    _main()


__all__ = ["main", "__version__"]
