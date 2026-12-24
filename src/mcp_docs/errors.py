"""Codes and messages for exceptions, the same in the CLI and the MCP tools."""

# By name, so that reporting an error does not import what did not fail
_CODES = {
    "EmbeddingServiceError": "embedding_service_error",
    "EmbeddingMigrationError": "migration_failed",
    "IndexDeletionError": "qdrant_error",
    "QdrantConnectionError": "qdrant_error",
    "ResponseHandlingException": "qdrant_error",
    "UnexpectedResponse": "qdrant_error",
}


def error_code(error: BaseException) -> str:
    codes = (_CODES.get(kind.__name__) for kind in type(error).__mro__)
    return next(filter(None, codes), "internal_error")


def error_message(error: BaseException) -> str:
    return str(error) or type(error).__name__
