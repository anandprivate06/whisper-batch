"""Local transcription with faster-whisper (optional extra: ``whisper-batch[faster-whisper]``)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..types import Segment, Transcript, Word
from .base import BackendError, BackendUnavailableError, TranscribeOptions


class FasterWhisperBackend:
    name = "faster-whisper"

    def __init__(
        self,
        *,
        model: str = "small",
        device: str = "auto",
        compute_type: str = "default",
        beam_size: int = 5,
        vad_filter: bool = True,
        cpu_threads: int = 0,
        model_factory: Any = None,
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.cpu_threads = cpu_threads
        self._factory = model_factory
        self._model: Any = None
        self._lock = threading.Lock()

    def fingerprint(self) -> str:
        return f"faster-whisper:{self.model_name}:beam{self.beam_size}:vad{int(self.vad_filter)}"

    def _get_model(self) -> Any:
        with self._lock:
            if self._model is None:
                factory = self._factory
                if factory is None:
                    try:
                        from faster_whisper import WhisperModel
                    except ImportError as exc:
                        raise BackendUnavailableError(
                            "faster-whisper is not installed. "
                            "Install it with: pip install 'whisper-batch[faster-whisper]'"
                        ) from exc
                    factory = WhisperModel
                self._model = factory(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                )
            return self._model

    def transcribe(self, audio: Path, options: TranscribeOptions) -> Transcript:
        model = self._get_model()
        try:
            seg_iter, info = model.transcribe(
                str(audio),
                language=options.language,
                beam_size=self.beam_size,
                word_timestamps=options.word_timestamps,
                vad_filter=self.vad_filter,
                initial_prompt=options.prompt,
            )
            segments = [
                Segment(
                    start=float(s.start),
                    end=float(s.end),
                    text=str(s.text).strip(),
                    words=[
                        Word(float(w.start), float(w.end), str(w.word), float(w.probability))
                        for w in (s.words or [])
                    ],
                )
                for s in seg_iter
            ]
        except (RuntimeError, ValueError, OSError) as exc:
            raise BackendError(f"faster-whisper failed: {exc}", transient=False) from exc
        return Transcript(
            segments=segments,
            language=getattr(info, "language", None),
            duration=getattr(info, "duration", None),
        )
