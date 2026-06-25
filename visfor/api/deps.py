from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession

from visfor.database import get_db  # noqa: F401 — re-exported as FastAPI dependency


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async for session in get_db():
        yield session


_registry = None


def get_registry():
    from visfor.ml_registry.registry import ModelRegistry
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry


def set_registry(registry) -> None:
    global _registry
    _registry = registry
