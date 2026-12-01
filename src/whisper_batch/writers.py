"""Output writers: TXT, SRT, VTT, JSON, plus subtitle line wrapping."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .types import Segment, Transcript

FORMATS: tuple[str, ...] = ("txt", "srt", "vtt", "json")


@dataclass(frozen=True)
class WrapOptions:
    max_chars: int | None = 42  # per line; None disables wrapping
    max_lines: int = 2  # per cue

    def __post_init__(self) -> None:
        if self.max_chars is not None and self.max_chars < 1:
            raise ValueError("max_chars must be >= 1")
        if self.max_lines < 1:
            raise ValueError("max_lines must be >= 1")


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    lines: tuple[str, ...]
    speaker: str | None = None


def _timed_tokens(seg: Segment) -> list[tuple[str, float, float]]:
    """Tokens with timings: real word timestamps when present, otherwise proportional."""
    if seg.words:
        toks = [(w.word.strip(), w.start, w.end) for w in seg.words if w.word.strip()]
        if toks:
            return toks
    words = seg.text.split()
    if not words:
        return []
    total = sum(len(w) + 1 for w in words)
    dur = max(0.0, seg.end - seg.start)
    out, t = [], seg.start
    for w in words:
        d = dur * (len(w) + 1) / total
        out.append((w, t, t + d))
        t += d
    return out


def build_cues(segments: list[Segment], wrap: WrapOptions) -> list[Cue]:
    cues: list[Cue] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if wrap.max_chars is None:
            cues.append(Cue(seg.start, seg.end, (text,), seg.speaker))
            continue
        tokens = _timed_tokens(seg)
        lines: list[str] = []
        cur: list[str] = []
        cue_start: float | None = None
        last_end = seg.start

        def flush_cue(
            lines: list[str], start: float | None, end: float, seg: Segment = seg
        ) -> None:
            if lines:
                s = seg.start if start is None else start
                cues.append(Cue(s, max(end, s), tuple(lines), seg.speaker))

        for tok, ts, te in tokens:
            candidate = (" ".join([*cur, tok])) if cur else tok
            if cur and len(candidate) > wrap.max_chars:
                lines.append(" ".join(cur))
                cur = []
                if len(lines) == wrap.max_lines:
                    flush_cue(lines, cue_start, last_end)
                    lines, cue_start = [], None
            if cue_start is None:
                cue_start = ts
            cur.append(tok)
            last_end = te
        if cur:
            lines.append(" ".join(cur))
        flush_cue(lines, cue_start, last_end)
    # Keep cues ordered and non-overlapping (players handle overlaps poorly).
    for i in range(1, len(cues)):
        prev = cues[i - 1]
        if cues[i].start < prev.end:
            cues[i - 1] = Cue(prev.start, max(prev.start, cues[i].start), prev.lines, prev.speaker)
    return cues


def _ts(t: float, sep: str) -> str:
    ms = max(0, round(t * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(t: Transcript, wrap: WrapOptions) -> str:
    blocks = []
    for i, c in enumerate(build_cues(t.segments, wrap), start=1):
        lines = list(c.lines)
        if c.speaker:
            lines[0] = f"[{c.speaker}] {lines[0]}"
        blocks.append(f"{i}\n{_ts(c.start, ',')} --> {_ts(c.end, ',')}\n" + "\n".join(lines))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _vtt_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_vtt(t: Transcript, wrap: WrapOptions) -> str:
    out = ["WEBVTT", ""]
    for c in build_cues(t.segments, wrap):
        lines = [_vtt_escape(x) for x in c.lines]
        if c.speaker:
            lines[0] = f"<v {_vtt_escape(c.speaker)}>{lines[0]}"
        out.append(f"{_ts(c.start, '.')} --> {_ts(c.end, '.')}")
        out.extend(lines)
        out.append("")
    return "\n".join(out)


def to_txt(t: Transcript, wrap: WrapOptions | None = None) -> str:
    lines = []
    for s in t.segments:
        text = s.text.strip()
        if not text:
            continue
        lines.append(f"{s.speaker}: {text}" if s.speaker else text)
    return "\n".join(lines) + ("\n" if lines else "")


def to_json(t: Transcript, meta: dict[str, Any] | None = None) -> str:
    payload = {**(meta or {}), **t.to_dict()}
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


_RENDERERS: dict[str, Callable[[Transcript, WrapOptions], str]] = {
    "srt": to_srt,
    "vtt": to_vtt,
    "txt": to_txt,
}


def render(fmt: str, t: Transcript, wrap: WrapOptions, meta: dict[str, Any] | None = None) -> str:
    if fmt == "json":
        return to_json(t, meta)
    try:
        return _RENDERERS[fmt](t, wrap)
    except KeyError:
        raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}") from None


def write_atomic(path: Path, content: str) -> None:
    """Write via a unique temp file + rename, so readers never see partial files and
    concurrent writers (e.g. two inputs with identical content) do not collide."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
