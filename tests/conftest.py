from __future__ import annotations

import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")


def make_wav(
    path: Path, parts: list[tuple[float, float]], *, rate: int = 16_000, freq: float = 440.0
) -> Path:
    """Write a mono 16-bit WAV made of (seconds, amplitude 0..1) sine parts. No ffmpeg needed."""
    frames = bytearray()
    n = 0
    for seconds, amp in parts:
        for _ in range(int(seconds * rate)):
            v = int(amp * 32767 * math.sin(2 * math.pi * freq * n / rate))
            frames += struct.pack("<h", v)
            n += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


def ffmpeg_gen(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture
def media_dir(tmp_path: Path) -> Path:
    """A small tree: an mp3, a video with audio, a nested wav and a non-media file."""
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    root = tmp_path / "in"
    (root / "talks" / "day1").mkdir(parents=True)
    ffmpeg_gen(["-f", "lavfi", "-i", "sine=frequency=440:duration=3", str(root / "intro.mp3")])
    ffmpeg_gen([
        "-f", "lavfi", "-i", "testsrc=duration=2:size=32x32:rate=5",
        "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
        "-shortest", "-pix_fmt", "yuv420p", str(root / "talks" / "clip.mp4"),
    ])  # fmt: skip
    make_wav(root / "talks" / "day1" / "keynote.wav", [(4.0, 0.3)])
    (root / "notes.txt").write_text("not media", encoding="utf-8")
    return root
