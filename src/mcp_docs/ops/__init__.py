"""Transport-neutral document operations.

Each operation validates its input, does the work, and returns the same dict (or
list) the matching MCP tool returns, with failures as ``error_response`` dicts.
Nothing here imports the MCP SDK: the ``docs`` CLI and the MCP tool wrappers
both call these functions and render the results themselves.
"""
