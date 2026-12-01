"""Backend interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..types import Transcript


class BackendError(RuntimeError):
    """A transcription failed. ``transient`` errors are retried."""

    def __init__(self, message: str, *, transient: bool = True) -> None:
        super().__init__(message)
        self.transient = transient


class BackendUnavailableError(RuntimeError):
    """The backend cannot be used (missing optional dependency or API key)."""


@dataclass(frozen=True)
class TranscribeOptions:
    language: str | None = None
    word_timestamps: bool = False
    prompt: str | None = None


@runtime_checkable
class Backend(Protocol):
    """A speech-to-text engine.

    ``transcribe`` receives a mono 16 kHz WAV chunk and returns timestamps
    relative to the start of that chunk. Implementations must be safe to call
    from several threads at once (or serialise internally).
    """

    name: str

    def transcribe(self, audio: Path, options: TranscribeOptions) -> Transcript: ...

    def fingerprint(self) -> str:
        """Identify backend + model so cached results are invalidated when they change."""
        ...
