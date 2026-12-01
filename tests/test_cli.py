from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from whisper_batch.cli import main
from whisper_batch.progress import Progress

from .conftest import make_wav, needs_ffmpeg


@needs_ffmpeg
def test_cli_run_and_resume(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "in"
    make_wav(src / "a.wav", [(1.0, 0.3)])
    make_wav(src / "sub" / "b.wav", [(1.0, 0.3)])
    out = tmp_path / "out"
    summary = tmp_path / "summary.json"
    code = main(
        [
            str(src),
            "-o",
            str(out),
            "--backend",
            "fake",
            "-f",
            "srt,txt",
            "--max-chars",
            "20",
            "--summary-json",
            str(summary),
        ]
    )
    err = capsys.readouterr().err
    assert code == 0, err
    assert "2 transcribed" in err
    assert (out / "sub" / "b.srt").exists() and not (out / "a.vtt").exists()
    assert json.loads(summary.read_text())["counts"] == {"done": 2}
    assert main([str(src), "-o", str(out), "--backend", "fake", "-f", "srt,txt"]) == 0
    assert "2 skipped" in capsys.readouterr().err


@needs_ffmpeg
def test_cli_failure_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "in"
    src.mkdir()
    (src / "bad.wav").write_bytes(b"garbage")
    code = main([str(src), "-o", str(tmp_path / "out"), "--backend", "fake"])
    assert code == 1
    assert "FAILED bad.wav" in capsys.readouterr().err


def test_cli_dry_run_lists_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "in"
    make_wav(src / "a.wav", [(0.5, 0.3)])
    code = main([str(src), "-o", str(tmp_path / "out"), "--backend", "fake", "--dry-run"])
    err = capsys.readouterr().err
    assert code == 0
    assert "would-process a.wav" in err
    assert not (tmp_path / "out").exists()


def test_cli_no_media(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "in").mkdir()
    assert main([str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--backend", "fake"]) == 0
    assert "no media files found" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["-f", "docx"], "unknown format"),
        (["--workers", "0"], "workers"),
        (["--max-lines", "0"], "max_lines"),
    ],
)
def test_cli_usage_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    (tmp_path / "in").mkdir()
    code = main([str(tmp_path / "in"), "-o", str(tmp_path / "o"), "--backend", "fake", *args])
    assert code == 2
    assert message in capsys.readouterr().err


def test_cli_missing_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path / "nope"), "-o", str(tmp_path / "o"), "--backend", "fake"]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_cli_openai_without_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / "in").mkdir()
    assert main([str(tmp_path / "in"), "-o", str(tmp_path / "o"), "--backend", "openai"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_cli_missing_ffmpeg(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WHISPER_BATCH_FFMPEG", str(tmp_path / "no-ffmpeg-here"))
    make_wav(tmp_path / "in" / "a.wav", [(0.5, 0.3)])
    assert main([str(tmp_path / "in"), "-o", str(tmp_path / "o"), "--backend", "fake"]) == 2
    assert "WHISPER_BATCH_FFMPEG" in capsys.readouterr().err


def test_progress_bar_renders() -> None:
    buf = io.StringIO()
    p = Progress(2, stream=buf)
    p.advance("a.wav")
    p.advance("x" * 80)
    p.close()
    text = buf.getvalue()
    assert "1/2" in text and "2/2" in text and "#" in text and text.endswith("\n")
    silent = io.StringIO()
    q = Progress(2, enabled=False, stream=silent)
    q.advance("a")
    q.close()
    assert silent.getvalue() == ""


def test_module_entrypoint_version() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "whisper_batch", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.startswith("whisper-batch 0.1.0")
