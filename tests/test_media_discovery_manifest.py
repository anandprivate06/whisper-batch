from __future__ import annotations

import itertools
import json
import os
import wave
from pathlib import Path

import pytest

from whisper_batch import media
from whisper_batch.discovery import discover, normalise_extensions
from whisper_batch.manifest import FileRecord, Manifest, sha256_file
from whisper_batch.pipeline import output_bases

from .conftest import ffmpeg_gen, make_wav, needs_ffmpeg

# ------------------------------------------------------------------ chunking


def test_split_short_file_is_single_chunk(tmp_path: Path) -> None:
    wav = make_wav(tmp_path / "a.wav", [(2.0, 0.5)])
    chunks = media.split_wav(wav, tmp_path / "c", chunk_seconds=5)
    assert len(chunks) == 1 and chunks[0].path == wav and chunks[0].offset == 0.0


def test_split_disabled_with_zero(tmp_path: Path) -> None:
    wav = make_wav(tmp_path / "a.wav", [(3.0, 0.5)])
    assert len(media.split_wav(wav, tmp_path / "c", chunk_seconds=0)) == 1


def test_split_long_file_offsets_cover_everything(tmp_path: Path) -> None:
    wav = make_wav(tmp_path / "a.wav", [(10.0, 0.5)])
    chunks = media.split_wav(wav, tmp_path / "c", chunk_seconds=3, search_seconds=1)
    assert len(chunks) >= 4
    assert chunks[0].offset == 0.0
    for a, b in itertools.pairwise(chunks):
        assert b.offset == pytest.approx(a.offset + a.duration)
    assert sum(c.duration for c in chunks) == pytest.approx(10.0)
    assert all(c.duration <= 3.0 + 1e-6 for c in chunks)
    for c in chunks:
        assert media.wav_duration(c.path) == pytest.approx(c.duration)


def test_split_prefers_silence(tmp_path: Path) -> None:
    # Loud 0-2.5 s, silence 2.5-2.8 s, loud again. Nominal cut at 3.0 s; search window 1 s.
    wav = make_wav(tmp_path / "a.wav", [(2.5, 0.8), (0.3, 0.0), (2.2, 0.8)])
    chunks = media.split_wav(wav, tmp_path / "c", chunk_seconds=3, search_seconds=1)
    assert 2.5 <= chunks[1].offset <= 2.8


def test_split_rejects_stereo(tmp_path: Path) -> None:
    p = tmp_path / "s.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 2 * 16000)
    with pytest.raises(media.MediaError):
        media.split_wav(p, tmp_path / "c", chunk_seconds=0.5)


# ------------------------------------------------------------------ ffmpeg


def test_find_ffmpeg_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WHISPER_BATCH_FFMPEG", raising=False)
    monkeypatch.setattr(media.shutil, "which", lambda _name: None)
    with pytest.raises(media.FFmpegNotFoundError, match="apt install ffmpeg"):
        media.find_ffmpeg()


def test_find_ffmpeg_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WHISPER_BATCH_FFMPEG", str(tmp_path / "nope"))
    with pytest.raises(media.FFmpegNotFoundError, match="not executable"):
        media.find_ffmpeg()
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("WHISPER_BATCH_FFMPEG", str(fake))
    assert media.find_ffmpeg() == str(fake)


@needs_ffmpeg
def test_extract_audio_normalises_format(tmp_path: Path) -> None:
    src = tmp_path / "stereo.mp3"
    ffmpeg_gen(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=500:duration=1.5:sample_rate=44100",
            "-ac",
            "2",
            str(src),
        ]
    )
    dst = tmp_path / "out.wav"
    media.extract_audio(src, dst, ffmpeg=media.find_ffmpeg(), loudnorm=True)
    with wave.open(str(dst), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert w.getnframes() / 16000 == pytest.approx(1.5, abs=0.1)


@needs_ffmpeg
def test_extract_audio_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"this is not audio")
    with pytest.raises(media.MediaError, match=r"bad\.mp3"):
        media.extract_audio(bad, tmp_path / "o.wav", ffmpeg=media.find_ffmpeg())
    silent_video = tmp_path / "noaudio.mp4"
    ffmpeg_gen(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=32x32:rate=5",
            "-pix_fmt",
            "yuv420p",
            str(silent_video),
        ]
    )
    with pytest.raises(media.MediaError, match="no audio stream"):
        media.extract_audio(silent_video, tmp_path / "o2.wav", ffmpeg=media.find_ffmpeg())


# ------------------------------------------------------------------ discovery


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_discover_recursive_filters_and_excludes(tmp_path: Path) -> None:
    root = tmp_path / "in"
    _touch(root / "a.MP3")
    _touch(root / "sub" / "b.mp4")
    _touch(root / "sub" / "deeper" / "c.flac")
    _touch(root / "readme.md")
    _touch(root / ".hidden" / "d.wav")
    _touch(root / ".e.wav")
    _touch(root / "out" / "f.wav")  # output dir inside the input dir
    found = [
        p.relative_to(root.resolve()).as_posix() for p in discover(root, exclude=[root / "out"])
    ]
    assert found == ["a.MP3", "sub/b.mp4", "sub/deeper/c.flac"]
    hidden = discover(root, include_hidden=True, exclude=[root / "out"])
    assert len(hidden) == 5
    only_mp4 = discover(root, extensions=normalise_extensions(["MP4"]))
    assert [p.name for p in only_mp4] == ["b.mp4"]


def test_discover_single_file(tmp_path: Path) -> None:
    f = _touch(tmp_path / "x.wav")
    assert discover(f) == [f.resolve()]
    assert discover(_touch(tmp_path / "x.txt")) == []


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_discover_does_not_follow_symlink_loops(tmp_path: Path) -> None:
    root = tmp_path / "in"
    _touch(root / "a.wav")
    (root / "loop").symlink_to(root, target_is_directory=True)
    assert len(discover(root)) == 1


def test_output_bases_avoid_collisions(tmp_path: Path) -> None:
    root = tmp_path
    files = [root / "talk.mp4", root / "talk.wav", root / "other.mp3", root / "d" / "talk.mp4"]
    bases = {
        k.relative_to(root).as_posix(): v.as_posix() for k, v in output_bases(files, root).items()
    }
    assert bases == {
        "talk.mp4": "talk.mp4",
        "talk.wav": "talk.wav",
        "other.mp3": "other",
        "d/talk.mp4": "d/talk",
    }


# ------------------------------------------------------------------ manifest


def test_manifest_roundtrip_and_quick_hash(tmp_path: Path) -> None:
    media_file = _touch(tmp_path / "a.wav")
    m = Manifest(tmp_path / "out")
    sha = m.file_hash("a.wav", media_file)
    assert sha == sha256_file(media_file)
    st = media_file.stat()
    m.put("a.wav", FileRecord("done", sha, st.st_size, st.st_mtime_ns, "fp", ["a.txt"], 1.0, 1))
    m2 = Manifest(tmp_path / "out")
    rec = m2.get("a.wav")
    assert rec is not None and rec.status == "done" and rec.outputs == ["a.txt"]
    # Unchanged size+mtime: the stored hash is reused without reading the file.
    m2.records["a.wav"].sha256 = "cached"
    assert m2.file_hash("a.wav", media_file) == "cached"
    # Changed content: rehash.
    media_file.write_bytes(b"changed content")
    assert m2.file_hash("a.wav", media_file) == sha256_file(media_file)


def test_manifest_corrupt_and_version(tmp_path: Path) -> None:
    d = tmp_path / ".whisper-batch"
    d.mkdir()
    (d / "manifest.json").write_text("{broken")
    with pytest.raises(ValueError, match="corrupt"):
        Manifest(tmp_path)
    (d / "manifest.json").write_text(json.dumps({"version": 99, "files": {}}))
    with pytest.raises(ValueError, match="version"):
        Manifest(tmp_path)
