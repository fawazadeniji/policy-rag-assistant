from __future__ import annotations

from typing import Any

from .schemas import (
    AskRequest,
    AskResponse,
    Citation,
    PolicyAnswer,
    QueryResult,
    RetrievedChunk,
)

__all__ = [
    "AskRequest",
    "AskResponse",
    "Citation",
    "PolicyAnswer",
    "PolicyQAPipeline",
    "QueryResult",
    "RetrievedChunk",
    "app",
]


def __getattr__(name: str) -> Any:
    if name == "app":
        from .api import app

        return app
    if name == "PolicyQAPipeline":
        from .pipeline import PolicyQAPipeline

        return PolicyQAPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
