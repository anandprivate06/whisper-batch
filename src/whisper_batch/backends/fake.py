"""Deterministic backend for tests and dry pipelines. It does not recognise speech."""

from __future__ import annotations

import threading
import wave
from pathlib import Path

from ..types import Segment, Transcript, Word
from .base import BackendError, TranscribeOptions


class FakeBackend:
    """Emits one segment per ``segment_seconds`` of audio with placeholder text.

    ``fail_times`` makes the first N calls raise a transient error (to test
    retries); ``fail_always`` makes every call fail.
    """

    name = "fake"

    def __init__(
        self,
        *,
        segment_seconds: float = 2.0,
        fail_times: int = 0,
        fail_always: bool = False,
        text: str = "fake segment",
    ) -> None:
        self.segment_seconds = segment_seconds
        self.fail_times = fail_times
        self.fail_always = fail_always
        self.text = text
        self.calls = 0
        self._lock = threading.Lock()

    def fingerprint(self) -> str:
        return f"fake:{self.segment_seconds}:{self.text}"

    def transcribe(self, audio: Path, options: TranscribeOptions) -> Transcript:
        with self._lock:
            self.calls += 1
            n = self.calls
        if self.fail_always or n <= self.fail_times:
            raise BackendError(f"fake failure #{n}", transient=True)
        with wave.open(str(audio), "rb") as w:
            duration = w.getnframes() / float(w.getframerate())
        segments: list[Segment] = []
        t, i = 0.0, 0
        while t < duration - 1e-6:
            end = min(duration, t + self.segment_seconds)
            text = f"{self.text} {i}"
            words: list[Word] = []
            if options.word_timestamps:
                tokens = text.split()
                step = (end - t) / len(tokens)
                words = [
                    Word(round(t + k * step, 3), round(t + (k + 1) * step, 3), " " + tok, 0.99)
                    for k, tok in enumerate(tokens)
                ]
            segments.append(Segment(round(t, 3), round(end, 3), text, words))
            t, i = end, i + 1
        return Transcript(segments=segments, language=options.language or "en", duration=duration)
