"""Filesystem management tools for mcp-docs.

Tools:
- move_file: Move a file and update document registry
- create_directory: Create a directory
- rename_directory: Rename a directory and update all document paths under it
- move_directory: Move a directory and update all document paths under it
- delete_directory: Delete an empty directory (no files allowed)
"""

import shutil

from mcp_docs.app import mcp
from mcp_docs.ops import filesystem as ops
from mcp_docs.ops._common import Deps
from mcp_docs.singletons import (
    get_document_indexer,
    get_document_processor,
    get_document_store,
)


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        shutil=shutil,
        get_document_indexer=get_document_indexer,
        get_document_processor=get_document_processor,
        get_document_store=get_document_store,
    )


@mcp.tool()
async def move_file(source_path: str, destination_path: str) -> dict:
    """
    Move a file and update document registry.

    Args:
        source_path: Absolute path to source file
        destination_path: Absolute path to destination file

    Returns:
        Success dict with old_path, new_path, document_id
    """
    return await ops.move_file(source_path, destination_path, deps=_deps())


@mcp.tool()
async def create_directory(path: str, parents: bool = False) -> dict:
    """
    Create a directory.

    Args:
        path: Absolute path to directory to create
        parents: Whether to create parent directories if they don't exist

    Returns:
        Success dict with path, created flag
    """
    return await ops.create_directory(path, parents=parents, deps=_deps())


@mcp.tool()
async def rename_directory(path: str, new_name: str) -> dict:
    """
    Rename a directory and update all document paths under it.

    Args:
        path: Absolute path to directory to rename
        new_name: New directory name (not a path, just the name)

    Returns:
        Success dict with old_path, new_path, documents_updated count
    """
    return await ops.rename_directory(path, new_name, deps=_deps())


@mcp.tool()
async def move_directory(source_path: str, destination_path: str) -> dict:
    """
    Move a directory and update all document paths under it.

    Args:
        source_path: Absolute path to source directory
        destination_path: Absolute path to destination directory

    Returns:
        Success dict with old_path, new_path, documents_updated count
    """
    return await ops.move_directory(source_path, destination_path, deps=_deps())


@mcp.tool()
async def delete_directory(path: str, recursive: bool = False) -> dict:
    """
    Delete an empty directory (no files allowed).

    Args:
        path: Absolute path to directory to delete
        recursive: Whether to delete subdirectories (only if they're empty of files)

    Returns:
        Success dict with path
    """
    return await ops.delete_directory(path, recursive=recursive, deps=_deps())
