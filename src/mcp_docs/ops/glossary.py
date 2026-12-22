"""Glossary operations backed by vector-core's GlossaryToolHelper."""

from vector_core import UNSET, UnsetType, validate_limit
from vector_core.errors import ErrorCode, error_response

from mcp_docs.ops._common import DEFAULT_DEPS, Deps


async def add_glossary_entry(
    term: str,
    expansion: str,
    definition: str,
    domain: str | None = None,
    aliases: list[str] | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Add a new glossary entry."""
    helper = await deps.glossary_helper()
    return await helper.add_entry(term, expansion, definition, domain, aliases)


async def lookup_term(term: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Exact lookup by term or alias (case-insensitive)."""
    helper = await deps.glossary_helper()
    return await helper.lookup(term)


async def search_glossary(
    query: str,
    domain: str | None = None,
    limit: int = 10,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict] | dict:
    """Semantic search for glossary entries."""
    if not query.strip():
        return error_response(ErrorCode.VALIDATION_FAILED, "Glossary query cannot be blank")
    helper = await deps.glossary_helper()
    limit = validate_limit(limit)
    return await helper.search(query, domain, limit)


async def list_glossary(
    domain: str | None = None,
    limit: int = 50,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict]:
    """List all glossary entries with optional domain filter."""
    helper = await deps.glossary_helper()
    limit = validate_limit(limit, default=50)
    return await helper.list_entries(domain, limit)


async def update_glossary_entry(
    term_or_id: str,
    term: str | None = None,
    expansion: str | None = None,
    definition: str | None = None,
    domain: str | None | UnsetType = UNSET,
    aliases: list[str] | None | UnsetType = UNSET,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Update an existing glossary entry. Only provided fields are updated."""
    helper = await deps.glossary_helper()
    # vector-core >= 1.2.1 rejects blank domain values, but this tool's
    # documented way to clear the domain is "". Translate blank to None
    # (the helper's "clear" value) to keep that contract working.
    if isinstance(domain, str) and not domain.strip():
        domain = None
    return await helper.update_entry(term_or_id, term, expansion, definition, domain, aliases)


async def delete_glossary_entry(term_or_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Delete a glossary entry by term or UUID."""
    helper = await deps.glossary_helper()
    return await helper.delete_entry(term_or_id)
