"""End-to-end tests with the fake backend and tiny generated audio (need ffmpeg)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from whisper_batch import Config, EnergyPlaceholder, FakeBackend, Pipeline, run
from whisper_batch.media import FFmpegNotFoundError
from whisper_batch.types import Segment
from whisper_batch.writers import WrapOptions

from .conftest import make_wav, needs_ffmpeg

pytestmark = needs_ffmpeg


def cfg(src: Path, out: Path, **kw: object) -> Config:
    kw.setdefault("retry_backoff", 0.0)
    return Config(input_dir=src, out_dir=out, **kw)  # type: ignore[arg-type]


def test_end_to_end_outputs(media_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    backend = FakeBackend(segment_seconds=1.0)
    summary = run(cfg(media_dir, out, word_timestamps=True), backend, progress=False)
    assert summary.counts() == {"done": 3}
    assert not summary.failed
    for base in ("intro", "talks/clip", "talks/day1/keynote"):
        for ext in ("txt", "srt", "vtt", "json"):
            assert (out / f"{base}.{ext}").exists(), f"{base}.{ext}"
    data = json.loads((out / "intro.json").read_text())
    assert data["source"] == "intro.mp3"
    assert len(data["sha256"]) == 64
    assert data["duration"] == pytest.approx(3.0, abs=0.1)
    assert data["segments"][0]["words"], "word timestamps should be present"
    assert (out / "talks/day1/keynote.vtt").read_text().startswith("WEBVTT")
    assert summary.audio_seconds == pytest.approx(9.0, abs=0.3)
    last = json.loads((out / ".whisper-batch" / "last_summary.json").read_text())
    assert last["counts"] == {"done": 3}


def test_resume_skips_completed_files(media_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    backend = FakeBackend()
    run(cfg(media_dir, out), backend, progress=False)
    calls = backend.calls
    second = run(cfg(media_dir, out), backend, progress=False)
    assert second.counts() == {"skipped": 3}
    assert backend.calls == calls


def test_changed_file_is_reprocessed(media_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    backend = FakeBackend()
    run(cfg(media_dir, out), backend, progress=False)
    keynote = media_dir / "talks" / "day1" / "keynote.wav"
    make_wav(keynote, [(6.0, 0.3)])
    os.utime(keynote, ns=(time.time_ns(), time.time_ns()))
    s = run(cfg(media_dir, out), backend, progress=False)
    by = {r.path: r.status for r in s.results}
    assert by["talks/day1/keynote.wav"] == "done"
    assert by["intro.mp3"] == "skipped"


def test_new_format_rerenders_from_cache_without_backend(media_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    backend = FakeBackend()
    run(cfg(media_dir, out, formats=("txt",)), backend, progress=False)
    calls = backend.calls
    s = run(cfg(media_dir, out, formats=("txt", "srt")), backend, progress=False)
    assert s.counts() == {"done": 3}
    assert all(r.reused_transcript for r in s.results)
    assert backend.calls == calls
    assert (out / "intro.srt").exists()


def test_force_and_option_change_retranscribe(media_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    backend = FakeBackend()
    run(cfg(media_dir, out), backend, progress=False)
    calls = backend.calls
    run(cfg(media_dir, out, force=True), backend, progress=False)
    assert backend.calls == calls * 2
    run(cfg(media_dir, out, language="hi"), backend, progress=False)  # fingerprint changes
    assert backend.calls == calls * 3


def test_retry_then_success(tmp_path: Path) -> None:
    src = tmp_path / "in"
    make_wav(src / "a.wav", [(1.0, 0.3)])
    backend = FakeBackend(fail_times=2)
    s = run(cfg(src, tmp_path / "out", retries=2), backend, progress=False)
    assert s.counts() == {"done": 1}
    assert backend.calls == 3


def test_failure_recorded_and_retried_next_run(tmp_path: Path) -> None:
    src = tmp_path / "in"
    make_wav(src / "a.wav", [(1.0, 0.3)])
    (src / "broken.mp3").write_bytes(b"not audio at all")
    out = tmp_path / "out"
    s = run(cfg(src, out, retries=1), FakeBackend(fail_always=True), progress=False)
    assert s.counts() == {"failed": 2}
    errors = {r.path: r.error or "" for r in s.results}
    assert "fake failure" in errors["a.wav"]
    assert "MediaError" in errors["broken.mp3"]
    manifest = json.loads((out / ".whisper-batch" / "manifest.json").read_text())
    assert manifest["files"]["a.wav"]["status"] == "failed"
    assert manifest["files"]["a.wav"]["attempts"] == 1
    s2 = run(cfg(src, out), FakeBackend(), progress=False)
    assert {r.path: r.status for r in s2.results} == {"a.wav": "done", "broken.mp3": "failed"}
    manifest = json.loads((out / ".whisper-batch" / "manifest.json").read_text())
    assert manifest["files"]["broken.mp3"]["attempts"] == 2


def test_parallel_workers(tmp_path: Path) -> None:
    src = tmp_path / "in"
    for i in range(8):
        make_wav(src / f"f{i}.wav", [(0.5 + i * 0.1, 0.3)])
    s = run(cfg(src, tmp_path / "out", workers=4), FakeBackend(), progress=False)
    assert s.counts() == {"done": 8}
    assert [r.path for r in s.results] == sorted(r.path for r in s.results)
    manifest = json.loads((tmp_path / "out" / ".whisper-batch" / "manifest.json").read_text())
    assert len(manifest["files"]) == 8


def test_chunking_offsets_in_output(tmp_path: Path) -> None:
    src = tmp_path / "in"
    make_wav(src / "long.wav", [(9.0, 0.3)])
    backend = FakeBackend(segment_seconds=10)  # one segment per chunk
    run(cfg(src, tmp_path / "out", chunk_seconds=3), backend, progress=False)
    data = json.loads((tmp_path / "out" / "long.json").read_text())
    starts = [s["start"] for s in data["segments"]]
    assert backend.calls == len(starts) >= 3
    assert starts == sorted(starts) and starts[0] == 0.0
    assert data["segments"][-1]["end"] == pytest.approx(9.0, abs=0.05)


def test_dry_run_writes_nothing(media_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    backend = FakeBackend()
    s = run(cfg(media_dir, out, dry_run=True), backend, progress=False)
    assert s.counts() == {"would-process": 3}
    assert backend.calls == 0
    assert not out.exists()
    run(cfg(media_dir, out), backend, progress=False)
    s = run(cfg(media_dir, out, dry_run=True), backend, progress=False)
    assert s.counts() == {"would-skip": 3}
    assert "already done" in s.format_text()


def test_output_dir_inside_input_is_ignored(tmp_path: Path) -> None:
    src = tmp_path / "in"
    make_wav(src / "a.wav", [(0.5, 0.3)])
    out = src / "transcripts"
    run(cfg(src, out, formats=("txt", "json")), FakeBackend(), progress=False)
    s = run(cfg(src, out, formats=("txt", "json")), FakeBackend(), progress=False)
    assert [r.path for r in s.results] == ["a.wav"]


def test_single_file_input(tmp_path: Path) -> None:
    f = make_wav(tmp_path / "solo.wav", [(0.5, 0.3)])
    s = run(cfg(f, tmp_path / "out"), FakeBackend(), progress=False)
    assert s.counts() == {"done": 1}
    assert (tmp_path / "out" / "solo.srt").exists()


def test_wrap_options_applied(tmp_path: Path) -> None:
    src = tmp_path / "in"
    make_wav(src / "a.wav", [(2.0, 0.3)])
    backend = FakeBackend(segment_seconds=2, text="one two three four five six seven")
    run(
        cfg(src, tmp_path / "out", wrap=WrapOptions(max_chars=9, max_lines=1)),
        backend,
        progress=False,
    )
    srt = (tmp_path / "out" / "a.srt").read_text()
    text_lines = [ln for ln in srt.splitlines() if ln and "-->" not in ln and not ln.isdigit()]
    assert all(len(ln) <= 9 for ln in text_lines)


def test_energy_diarizer_labels_loud_and_quiet(tmp_path: Path) -> None:
    src = tmp_path / "in"
    make_wav(src / "conv.wav", [(2.0, 0.8), (2.0, 0.05), (2.0, 0.8)])
    backend = FakeBackend(segment_seconds=2)
    run(cfg(src, tmp_path / "out", diarizer=EnergyPlaceholder()), backend, progress=False)
    data = json.loads((tmp_path / "out" / "conv.json").read_text())
    speakers = [s["speaker"] for s in data["segments"]]
    assert speakers[0] == speakers[2] != speakers[1]
    assert "SPEAKER_" in (tmp_path / "out" / "conv.txt").read_text()


def test_energy_diarizer_single_speaker(tmp_path: Path) -> None:
    wav = make_wav(tmp_path / "a.wav", [(4.0, 0.5)])
    segs = [Segment(0, 2, "a"), Segment(2, 4, "b")]
    assert {s.speaker for s in EnergyPlaceholder()(wav, segs)} == {"SPEAKER_1"}
    assert EnergyPlaceholder()(wav, []) == []


def test_missing_ffmpeg_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import whisper_batch.media as media

    src = tmp_path / "in"
    make_wav(src / "a.wav", [(0.5, 0.3)])
    monkeypatch.delenv("WHISPER_BATCH_FFMPEG", raising=False)
    monkeypatch.setattr(media.shutil, "which", lambda _n: None)
    with pytest.raises(FFmpegNotFoundError, match="ffmpeg was not found"):
        Pipeline(cfg(src, tmp_path / "out"), FakeBackend(), progress=False).run()
    # A dry run does not need ffmpeg.
    s = run(cfg(src, tmp_path / "out", dry_run=True), FakeBackend(), progress=False)
    assert s.counts() == {"would-process": 1}


def test_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="format"):
        cfg(tmp_path, tmp_path, formats=("doc",))
    with pytest.raises(ValueError):
        cfg(tmp_path, tmp_path, workers=0)
    with pytest.raises(ValueError):
        cfg(tmp_path, tmp_path, retries=-1)
    with pytest.raises(FileNotFoundError):
        run(cfg(tmp_path / "missing", tmp_path / "o"), FakeBackend(), progress=False)


def test_identical_files_in_parallel(tmp_path: Path) -> None:
    src = tmp_path / "in"
    for i in range(6):
        make_wav(src / f"copy{i}.wav", [(1.0, 0.3)])  # same bytes -> same hash / cache path
    s = run(cfg(src, tmp_path / "out", workers=6), FakeBackend(), progress=False)
    assert s.counts() == {"done": 6}
