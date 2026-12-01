"""ffmpeg integration and WAV utilities (discovery of tools, extraction, chunking)."""

from __future__ import annotations

import array
import itertools
import math
import os
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16_000


class FFmpegNotFoundError(RuntimeError):
    pass


class MediaError(RuntimeError):
    """ffmpeg could not read or convert a file (corrupt file, no audio stream, ...)."""


FFMPEG_HELP = (
    "ffmpeg was not found on PATH. whisper-batch needs it to extract audio.\n"
    "  macOS:          brew install ffmpeg\n"
    "  Debian/Ubuntu:  sudo apt install ffmpeg\n"
    "  Windows:        winget install ffmpeg   (or choco install ffmpeg)\n"
    "Or point to a binary with the WHISPER_BATCH_FFMPEG environment variable."
)


def find_ffmpeg() -> str:
    """Return the ffmpeg executable path or raise :class:`FFmpegNotFoundError`."""
    explicit = os.environ.get("WHISPER_BATCH_FFMPEG")
    if explicit:
        if Path(explicit).is_file() and os.access(explicit, os.X_OK):
            return explicit
        raise FFmpegNotFoundError(
            f"WHISPER_BATCH_FFMPEG points to {explicit!r}, which is not executable"
        )
    found = shutil.which("ffmpeg")
    if not found:
        raise FFmpegNotFoundError(FFMPEG_HELP)
    return found


def extract_audio(
    src: Path,
    dst: Path,
    *,
    ffmpeg: str,
    sample_rate: int = SAMPLE_RATE,
    loudnorm: bool = False,
    timeout: float | None = None,
) -> None:
    """Decode ``src`` (any audio/video ffmpeg understands) to mono 16-bit PCM WAV."""
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le",
    ]  # fmt: skip
    if loudnorm:
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    cmd += ["-f", "wav", str(dst)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffmpeg timed out after {timeout}s on {src.name}") from exc
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size <= 44:
        detail = (proc.stderr or "").strip().splitlines()
        msg = detail[-1] if detail else f"exit code {proc.returncode}"
        if "does not contain any stream" in (proc.stderr or "") or "matches no streams" in (
            proc.stderr or ""
        ):
            msg = "no audio stream found"
        raise MediaError(f"ffmpeg failed on {src.name}: {msg}")


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


@dataclass(frozen=True)
class Chunk:
    path: Path
    offset: float  # seconds from the start of the full file
    duration: float


def _frame_rms(samples: array.array[int]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _quietest_cut(w: wave.Wave_read, target: int, window: int, frame: int) -> int:
    """Return a sample index near ``target`` that sits in the quietest ``frame`` window."""
    lo = max(0, target - window)
    w.setpos(lo)
    raw = w.readframes(target - lo)
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    best, best_rms = target, float("inf")
    for start in range(0, max(1, len(samples) - frame + 1), frame):
        rms = _frame_rms(samples[start : start + frame])
        if rms <= best_rms:  # prefer later cut on ties
            best, best_rms = lo + start + frame // 2, rms
    return best


def split_wav(
    path: Path,
    out_dir: Path,
    *,
    chunk_seconds: float,
    search_seconds: float = 5.0,
) -> list[Chunk]:
    """Split a mono 16-bit WAV into chunks of at most ``chunk_seconds``.

    Each cut is moved to the quietest 100 ms frame within the last
    ``search_seconds`` before the nominal boundary, so words are less likely to
    be cut in half. Files shorter than one chunk are returned as a single chunk
    pointing at the original file.
    """
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        total = w.getnframes()
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise MediaError("split_wav expects mono 16-bit PCM")
        max_len = int(chunk_seconds * rate)
        if chunk_seconds <= 0 or total <= max_len:
            return [Chunk(path, 0.0, total / rate)]
        window = min(int(search_seconds * rate), max_len // 2)
        frame = max(1, rate // 10)
        cuts = [0]
        while total - cuts[-1] > max_len:
            target = cuts[-1] + max_len
            cut = _quietest_cut(w, target, window, frame) if window > frame else target
            if cut <= cuts[-1]:
                cut = target
            cuts.append(cut)
        cuts.append(total)
        out_dir.mkdir(parents=True, exist_ok=True)
        chunks: list[Chunk] = []
        for i, (a, b) in enumerate(itertools.pairwise(cuts)):
            w.setpos(a)
            data = w.readframes(b - a)
            chunk_path = out_dir / f"chunk_{i:04d}.wav"
            with wave.open(str(chunk_path), "wb") as cw:
                cw.setnchannels(1)
                cw.setsampwidth(2)
                cw.setframerate(rate)
                cw.writeframes(data)
            chunks.append(Chunk(chunk_path, a / rate, (b - a) / rate))
        return chunks
