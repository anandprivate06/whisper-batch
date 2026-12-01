"""Batch pipeline: discover -> (skip | extract -> chunk -> transcribe -> write) -> summary."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from . import __version__
from .backends import Backend, BackendError, TranscribeOptions
from .diarize import DiarizationHook
from .discovery import MEDIA_EXTENSIONS, discover
from .manifest import STATE_DIR, FileRecord, Manifest
from .media import Chunk, MediaError, extract_audio, find_ffmpeg, split_wav, wav_duration
from .progress import Progress
from .types import Segment, Transcript
from .writers import FORMATS, WrapOptions, render, write_atomic

T = TypeVar("T")


@dataclass
class Config:
    input_dir: Path
    out_dir: Path
    formats: tuple[str, ...] = FORMATS
    language: str | None = None
    word_timestamps: bool = False
    prompt: str | None = None
    chunk_seconds: float = 600.0
    workers: int = 2
    retries: int = 2
    retry_backoff: float = 1.0
    wrap: WrapOptions = field(default_factory=WrapOptions)
    loudnorm: bool = False
    diarizer: DiarizationHook | None = None
    force: bool = False
    dry_run: bool = False
    extensions: frozenset[str] = MEDIA_EXTENSIONS
    ffmpeg_timeout: float | None = None

    def __post_init__(self) -> None:
        bad = [f for f in self.formats if f not in FORMATS]
        if bad:
            raise ValueError(f"unknown format(s): {', '.join(bad)}")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.retries < 0:
            raise ValueError("retries must be >= 0")


@dataclass
class FileResult:
    path: str  # relative to the input directory
    status: str  # done | skipped | failed | would-process | would-skip
    duration: float | None = None
    elapsed: float = 0.0
    outputs: list[str] = field(default_factory=list)
    error: str | None = None
    reused_transcript: bool = False


@dataclass
class Summary:
    results: list[FileResult]
    elapsed: float
    dry_run: bool = False

    def counts(self) -> dict[str, int]:
        return dict(Counter(r.status for r in self.results))

    @property
    def failed(self) -> list[FileResult]:
        return [r for r in self.results if r.status == "failed"]

    @property
    def audio_seconds(self) -> float:
        return sum(r.duration or 0.0 for r in self.results if r.status == "done")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": __version__,
            "dry_run": self.dry_run,
            "elapsed_seconds": round(self.elapsed, 3),
            "audio_seconds_transcribed": round(self.audio_seconds, 3),
            "counts": self.counts(),
            "files": [asdict(r) for r in self.results],
        }

    def format_text(self) -> str:
        c = self.counts()
        lines = []
        if self.dry_run:
            lines.append(
                f"dry run: {c.get('would-process', 0)} to process, "
                f"{c.get('would-skip', 0)} already done"
            )
            lines += [f"  {r.status:<13} {r.path}" for r in self.results]
            return "\n".join(lines)
        lines.append(
            f"{len(self.results)} file(s): {c.get('done', 0)} transcribed, "
            f"{c.get('skipped', 0)} skipped (already done), {c.get('failed', 0)} failed"
        )
        lines.append(
            f"audio transcribed: {self.audio_seconds / 60:.1f} min "
            f"in {self.elapsed:.1f} s wall time"
        )
        for r in self.failed:
            lines.append(f"  FAILED {r.path}: {r.error}")
        return "\n".join(lines)


def with_retries(
    fn: Callable[[], T],
    *,
    retries: int,
    backoff: float,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn``; retry transient :class:`BackendError` with exponential backoff."""
    attempt = 0
    while True:
        try:
            return fn()
        except BackendError as exc:
            if not exc.transient or attempt >= retries:
                raise
            sleep(backoff * (2**attempt))
            attempt += 1


def output_bases(files: list[Path], root: Path) -> dict[Path, Path]:
    """Map each input to an output base path (relative, no extension).

    ``talk.mp4`` -> ``talk``. If two inputs in one folder share a stem
    (``talk.mp4`` and ``talk.wav``), both keep their extension
    (``talk.mp4`` -> ``talk.mp4``) so outputs never collide.
    """
    rels = {f: (f.relative_to(root) if f != root else Path(f.name)) for f in files}
    stems = Counter(r.with_suffix("").as_posix().lower() for r in rels.values())
    out: dict[Path, Path] = {}
    for f, rel in rels.items():
        stem = rel.with_suffix("")
        out[f] = rel if stems[stem.as_posix().lower()] > 1 else stem
    return out


class Pipeline:
    def __init__(self, config: Config, backend: Backend, *, progress: bool = True) -> None:
        self.config = config
        self.backend = backend
        self.show_progress = progress
        self.out_dir = config.out_dir.resolve()
        self.manifest = Manifest(self.out_dir)
        self.fingerprint = self._fingerprint()
        self._ffmpeg: str | None = None

    def _fingerprint(self) -> str:
        c = self.config
        payload = {
            "backend": self.backend.fingerprint(),
            "language": c.language,
            "word_timestamps": c.word_timestamps,
            "prompt": c.prompt,
            "chunk_seconds": c.chunk_seconds,
            "loudnorm": c.loudnorm,
            "diarizer": getattr(c.diarizer, "name", None),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    # ------------------------------------------------------------------ public
    def run(self) -> Summary:
        t0 = time.monotonic()
        c = self.config
        root = c.input_dir.resolve()
        if not root.exists():
            raise FileNotFoundError(f"input path does not exist: {c.input_dir}")
        files = discover(root, extensions=c.extensions, exclude=[self.out_dir])
        base_root = root if root.is_dir() else root.parent
        bases = output_bases(files, base_root)
        if not c.dry_run and files:
            self._ffmpeg = find_ffmpeg()

        progress = Progress(len(files), enabled=self.show_progress and not c.dry_run)
        results: list[FileResult] = []
        if c.dry_run:
            results = [self._plan(f, base_root, bases[f]) for f in files]
        else:
            with ThreadPoolExecutor(max_workers=c.workers) as pool:
                futures = {pool.submit(self._process, f, base_root, bases[f]): f for f in files}
                try:
                    for fut in as_completed(futures):
                        res = fut.result()
                        results.append(res)
                        progress.advance(res.path)
                except KeyboardInterrupt:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
            progress.close()
        results.sort(key=lambda r: r.path)
        summary = Summary(results=results, elapsed=time.monotonic() - t0, dry_run=c.dry_run)
        if not c.dry_run:
            write_atomic(
                self.out_dir / STATE_DIR / "last_summary.json",
                json.dumps(summary.to_dict(), indent=2) + "\n",
            )
        return summary

    # ------------------------------------------------------------------ helpers
    def _outputs(self, base: Path) -> list[Path]:
        return [self.out_dir / f"{base.as_posix()}.{fmt}" for fmt in self.config.formats]

    def _cache_path(self, sha: str) -> Path:
        return self.out_dir / STATE_DIR / "transcripts" / sha[:2] / f"{sha}-{self.fingerprint}.json"

    def _is_complete(self, rel: str, sha: str, outputs: list[Path]) -> bool:
        rec = self.manifest.get(rel)
        return (
            not self.config.force
            and rec is not None
            and rec.status == "done"
            and rec.sha256 == sha
            and rec.fingerprint == self.fingerprint
            and all(p.exists() for p in outputs)
        )

    def _plan(self, path: Path, root: Path, base: Path) -> FileResult:
        rel = path.relative_to(root).as_posix()
        sha = self.manifest.file_hash(rel, path)
        done = self._is_complete(rel, sha, self._outputs(base))
        return FileResult(rel, "would-skip" if done else "would-process")

    def _process(self, path: Path, root: Path, base: Path) -> FileResult:
        t0 = time.monotonic()
        rel = path.relative_to(root).as_posix()
        outputs = self._outputs(base)
        st = path.stat()
        prev = self.manifest.get(rel)
        sha = ""
        try:
            sha = self.manifest.file_hash(rel, path)
            if self._is_complete(rel, sha, outputs):
                return FileResult(
                    rel, "skipped", prev.duration if prev else None, 0.0,
                    [p.relative_to(self.out_dir).as_posix() for p in outputs],
                )  # fmt: skip
            cache = self._cache_path(sha)
            reused = False
            if cache.exists() and not self.config.force:
                transcript = Transcript.from_dict(json.loads(cache.read_text(encoding="utf-8")))
                reused = True
            else:
                transcript = self._transcribe(path)
                write_atomic(cache, json.dumps(transcript.to_dict(), ensure_ascii=False))
            meta = {
                "source": rel,
                "sha256": sha,
                "backend": self.backend.fingerprint(),
                "generator": f"whisper-batch {__version__}",
            }
            for fmt, out in zip(self.config.formats, outputs, strict=True):
                write_atomic(out, render(fmt, transcript, self.config.wrap, meta))
            rel_outs = [p.relative_to(self.out_dir).as_posix() for p in outputs]
            self.manifest.put(
                rel,
                FileRecord(
                    status="done", sha256=sha, size=st.st_size, mtime_ns=st.st_mtime_ns,
                    fingerprint=self.fingerprint, outputs=rel_outs, duration=transcript.duration,
                    attempts=(prev.attempts if prev else 0) + 1,
                ),
            )  # fmt: skip
            return FileResult(
                rel, "done", transcript.duration, time.monotonic() - t0, rel_outs,
                reused_transcript=reused,
            )  # fmt: skip
        except (BackendError, MediaError, OSError, ValueError) as exc:
            msg = f"{type(exc).__name__}: {exc}"
            self.manifest.put(
                rel,
                FileRecord(
                    status="failed", sha256=sha, size=st.st_size, mtime_ns=st.st_mtime_ns,
                    fingerprint=self.fingerprint, attempts=(prev.attempts if prev else 0) + 1,
                    error=msg,
                ),
            )  # fmt: skip
            return FileResult(rel, "failed", None, time.monotonic() - t0, error=msg)

    def _transcribe(self, path: Path) -> Transcript:
        c = self.config
        assert self._ffmpeg is not None
        opts = TranscribeOptions(
            language=c.language, word_timestamps=c.word_timestamps, prompt=c.prompt
        )
        with tempfile.TemporaryDirectory(prefix="whisper-batch-") as tmp:
            wav = Path(tmp) / "audio.wav"
            extract_audio(
                path, wav, ffmpeg=self._ffmpeg, loudnorm=c.loudnorm, timeout=c.ffmpeg_timeout
            )
            total = wav_duration(wav)
            chunks = split_wav(wav, Path(tmp) / "chunks", chunk_seconds=c.chunk_seconds)
            merged: list[Segment] = []
            language: str | None = None
            for chunk in chunks:

                def call(ch: Chunk = chunk) -> Transcript:
                    return self.backend.transcribe(ch.path, opts)

                part = with_retries(call, retries=c.retries, backoff=c.retry_backoff)
                language = language or part.language
                merged.extend(s.shifted(chunk.offset) for s in part.segments)
            if c.diarizer is not None:
                merged = c.diarizer(wav, merged)
        return Transcript(segments=merged, language=language, duration=total)


def run(config: Config, backend: Backend, *, progress: bool = True) -> Summary:
    """Convenience wrapper: ``Pipeline(config, backend).run()``."""
    return Pipeline(config, backend, progress=progress).run()
