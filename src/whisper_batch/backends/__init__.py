"""Backend registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import (
    Backend,
    BackendError,
    BackendUnavailableError,
    TranscribeOptions,
)
from .fake import FakeBackend

BackendFactory = Callable[..., Backend]


def _faster_whisper(**kw: Any) -> Backend:
    from .faster_whisper import FasterWhisperBackend

    return FasterWhisperBackend(**kw)


def _openai(**kw: Any) -> Backend:
    from .openai_api import OpenAIBackend

    return OpenAIBackend(**kw)


_REGISTRY: dict[str, BackendFactory] = {
    "fake": FakeBackend,
    "faster-whisper": _faster_whisper,
    "openai": _openai,
}


def register_backend(name: str, factory: BackendFactory) -> None:
    """Make a custom backend available to ``get_backend`` and the CLI."""
    _REGISTRY[name] = factory


def available_backends() -> list[str]:
    return sorted(_REGISTRY)


def get_backend(name: str, **options: Any) -> Backend:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise BackendUnavailableError(
            f"unknown backend {name!r}; choose one of {', '.join(available_backends())}"
        ) from None
    return factory(**options)


__all__ = [
    "Backend",
    "BackendError",
    "BackendUnavailableError",
    "FakeBackend",
    "TranscribeOptions",
    "available_backends",
    "get_backend",
    "register_backend",
]
