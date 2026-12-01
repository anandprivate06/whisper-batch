"""whisper-batch: transcribe folders of audio and video with one command."""

from __future__ import annotations

__version__ = "0.1.0"

from .backends import (
    Backend,
    BackendError,
    BackendUnavailableError,
    FakeBackend,
    TranscribeOptions,
    get_backend,
    register_backend,
)
from .diarize import DiarizationHook, EnergyPlaceholder
from .pipeline import Config, FileResult, Pipeline, Summary, run
from .types import Segment, Transcript, Word
from .writers import WrapOptions

__all__ = [
    "Backend",
    "BackendError",
    "BackendUnavailableError",
    "Config",
    "DiarizationHook",
    "EnergyPlaceholder",
    "FakeBackend",
    "FileResult",
    "Pipeline",
    "Segment",
    "Summary",
    "TranscribeOptions",
    "Transcript",
    "Word",
    "WrapOptions",
    "__version__",
    "get_backend",
    "register_backend",
    "run",
]
