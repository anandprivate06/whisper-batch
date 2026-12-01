"""Speaker-label hook.

``DiarizationHook`` is the extension point: anything callable as
``hook(wav_path, segments) -> segments`` can set ``Segment.speaker``. Plug a real
diarization model in here.

``EnergyPlaceholder`` is **experimental and not real diarization**. It splits
segments into two groups by average loudness, which only roughly separates
speakers in recordings where one voice is consistently louder (for example a
close interviewer mic and a distant guest). Do not rely on it for accuracy.
"""

from __future__ import annotations

import array
import math
import sys
import wave
from pathlib import Path
from typing import Protocol

from .types import Segment


class DiarizationHook(Protocol):
    name: str

    def __call__(self, wav_path: Path, segments: list[Segment]) -> list[Segment]: ...


def _segment_rms(w: wave.Wave_read, start: float, end: float) -> float:
    rate = w.getframerate()
    a = max(0, int(start * rate))
    b = min(w.getnframes(), int(end * rate))
    if b <= a:
        return 0.0
    w.setpos(a)
    samples = array.array("h")
    samples.frombytes(w.readframes(b - a))
    if sys.byteorder == "big":
        samples.byteswap()
    step = max(1, len(samples) // 16000)  # subsample long segments
    sub = samples[::step]
    return math.sqrt(sum(s * s for s in sub) / len(sub)) if sub else 0.0


class EnergyPlaceholder:
    """EXPERIMENTAL: two-cluster loudness split. Labels ``SPEAKER_1`` / ``SPEAKER_2``."""

    name = "energy-experimental"

    def __init__(self, *, min_ratio: float = 1.5) -> None:
        # Clusters closer than this loudness ratio are treated as one speaker.
        self.min_ratio = min_ratio

    def __call__(self, wav_path: Path, segments: list[Segment]) -> list[Segment]:
        if not segments:
            return segments
        with wave.open(str(wav_path), "rb") as w:
            levels = [_segment_rms(w, s.start, s.end) for s in segments]
        lo, hi = min(levels), max(levels)
        if hi <= 0 or (lo > 0 and hi / lo < self.min_ratio):
            for s in segments:
                s.speaker = "SPEAKER_1"
            return segments
        # 1-D k-means with k=2.
        c1, c2 = lo, hi
        for _ in range(20):
            g1 = [x for x in levels if abs(x - c1) <= abs(x - c2)]
            g2 = [x for x in levels if abs(x - c1) > abs(x - c2)]
            n1 = sum(g1) / len(g1) if g1 else c1
            n2 = sum(g2) / len(g2) if g2 else c2
            if n1 == c1 and n2 == c2:
                break
            c1, c2 = n1, n2
        if c1 > 0 and c2 / c1 < self.min_ratio:
            labels = ["SPEAKER_1"] * len(levels)
        else:
            labels = ["SPEAKER_1" if abs(x - c1) <= abs(x - c2) else "SPEAKER_2" for x in levels]
        for s, lab in zip(segments, labels, strict=True):
            s.speaker = lab
        return segments


DIARIZERS = {"energy": EnergyPlaceholder}


def get_diarizer(name: str) -> DiarizationHook:
    try:
        return DIARIZERS[name]()
    except KeyError:
        raise ValueError(f"unknown diarizer {name!r}; available: {', '.join(DIARIZERS)}") from None
