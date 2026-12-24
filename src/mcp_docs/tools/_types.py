"""Argument types and hints shared by the tools."""

from typing import Literal

from mcp.types import ToolAnnotations

# The values of DocumentType, DocumentStatus and ExtractionStatus, spelled out so
# that they appear in the tool schemas.
DocType = Literal[
    "pdf",
    "docx",
    "doc",
    "pptx",
    "ppt",
    "txt",
    "md",
    "html",
    "rtf",
    "odt",
    "xlsx",
    "csv",
    "epub",
    "xml",
    "ipynb",
    "image",
    "unknown",
]
FileStatus = Literal["active", "modified", "relocated", "deleted"]
Extraction = Literal["queued", "processing", "extracted", "indexed", "failed", "cancelled"]

# No tool reaches beyond the local registry and index. All those that change them can
# overwrite or remove something, such as the former text of a file.
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
)
