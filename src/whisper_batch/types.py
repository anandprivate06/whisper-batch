"""Transcript data model shared by backends, writers and the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float | None = None


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    speaker: str | None = None

    def shifted(self, offset: float) -> Segment:
        return Segment(
            start=self.start + offset,
            end=self.end + offset,
            text=self.text,
            words=[
                Word(w.start + offset, w.end + offset, w.word, w.probability) for w in self.words
            ],
            speaker=self.speaker,
        )


@dataclass
class Transcript:
    segments: list[Segment]
    language: str | None = None
    duration: float | None = None

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "duration": self.duration,
            "text": self.text,
            "segments": [asdict(s) for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transcript:
        segments = [
            Segment(
                start=float(s["start"]),
                end=float(s["end"]),
                text=str(s["text"]),
                words=[
                    Word(float(w["start"]), float(w["end"]), str(w["word"]), w.get("probability"))
                    for w in s.get("words") or []
                ],
                speaker=s.get("speaker"),
            )
            for s in data.get("segments", [])
        ]
        return cls(segments=segments, language=data.get("language"), duration=data.get("duration"))
