"""Translate REST dataclasses at the boundary of the SDK's in-memory test database."""

from dataclasses import is_dataclass

from qdrant_client import AsyncQdrantClient, models
from vector_core.storage.models import encode


def _sdk(value):
    if isinstance(value, (list, tuple)):
        return [_sdk(item) for item in value]
    if isinstance(value, dict):
        return {key: _sdk(item) for key, item in value.items()}
    if is_dataclass(value):
        return getattr(models, type(value).__name__).model_validate_json(encode(value))
    return value


class MemoryClient:
    def __init__(self):
        self.database = AsyncQdrantClient(":memory:")

    def __getattr__(self, name):
        method = getattr(self.database, name)

        async def call(*args, **kwargs):
            return await method(*_sdk(args), **_sdk(kwargs))

        return call
