"""Compatibility entry point for the mcp-docs stdio server."""

import argparse

from mcp_docs import __version__


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mcp-docs",
        description="Start the document MCP server on stdio. For the CLI, run 'docs --help'.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"mcp-docs {__version__}")
    parser.parse_args()
    try:
        from mcp_docs.server import main as server_main
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "mcp":
            raise
        parser.error("the MCP server needs the 'mcp' package; install it with: pip install mcp")
    server_main()


if __name__ == "__main__":
    main()
