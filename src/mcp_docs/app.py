"""MCPServer application instance for mcp-docs."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
import anyio.lowlevel
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult, Tool
from pydantic import ValidationError
from vector_core.mcp import mcp_error_result

from mcp_docs import __version__
from mcp_docs.errors import error_code, error_message
from mcp_docs.singletons import cleanup_async_resources, recover_queue

logger = logging.getLogger(__name__)


class DocsServer(MCPServer[None]):
    """Reports every call that fails in the form of the errors that the tools return.

    The SDK itself drops arguments that a tool does not have, and answers with
    plain text if the others are invalid or the tool raises an exception.
    """

    async def list_tools(self) -> list[Tool]:
        tools = await super().list_tools()
        for tool in tools:
            tool.input_schema["additionalProperties"] = False
        return tools

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[None, Any] | None = None
    ) -> CallToolResult | InputRequiredResult:
        tool = self._tool_manager.get_tool(name)
        if tool is None:
            return mcp_error_result("invalid_input", f"Unknown tool: {name}")

        known = tool.parameters["properties"]
        problems = [f"{key}: unknown argument" for key in arguments if key not in known]
        try:
            tool.fn_metadata.validate_arguments(arguments)
        except ValidationError as e:
            problems += [f"{'.'.join(map(str, p['loc']))}: {p['msg']}" for p in e.errors()]
        if problems:
            takes = f"it takes {', '.join(known)}" if known else "it takes none"
            message = f"Invalid arguments for {name} ({takes}). {'; '.join(problems)}"
            return mcp_error_result("invalid_input", message)

        try:
            return await super().call_tool(name, arguments, context)
        except asyncio.CancelledError:
            # After it has undone a write, vector-core raises one of its own. The scope
            # of the request would not recognize that, and the whole server would end.
            await anyio.lowlevel.checkpoint_if_cancelled()
            raise
        except ToolError as e:
            cause = e.__cause__ or e
            logger.error(f"{name} failed", exc_info=cause)
            return mcp_error_result(error_code(cause), error_message(cause))


@asynccontextmanager
async def lifespan(_: MCPServer[None]) -> AsyncIterator[None]:
    """Process waiting documents in the background, and clean up on the server's event loop."""
    recovery = asyncio.create_task(recover_queue())
    try:
        yield None
    finally:
        with anyio.CancelScope(shield=True):
            recovery.cancel()
            await asyncio.gather(recovery, return_exceptions=True)
            await cleanup_async_resources()


mcp = DocsServer(
    "mcp-docs",
    version=__version__,
    instructions=(
        "Searches a registry of local documents: PDF, Office, text and images. Use "
        "search_documents for questions and topics, keyword_search for exact names and terms. "
        "Results hold excerpts; read on with get_document(include_chunks=True), which pages "
        "through a document. Register files with register_document, directories with manage_roots."
    ),
    lifespan=lifespan,
)
