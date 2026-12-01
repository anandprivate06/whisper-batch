"""``whisper-batch <input-dir> -o <out-dir>``"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .backends import BackendUnavailableError, available_backends, get_backend
from .diarize import DIARIZERS, get_diarizer
from .discovery import MEDIA_EXTENSIONS, normalise_extensions
from .media import FFmpegNotFoundError
from .pipeline import Config, Pipeline
from .writers import FORMATS, WrapOptions


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="whisper-batch",
        description="Transcribe every audio/video file in a folder (recursively).",
    )
    p.add_argument("input", type=Path, help="input directory (or a single file)")
    p.add_argument("-o", "--output", type=Path, required=True, help="output directory")
    g = p.add_argument_group("backend")
    g.add_argument(
        "--backend",
        default="faster-whisper",
        choices=available_backends(),
        help="transcription engine (default: faster-whisper)",
    )
    g.add_argument(
        "--model",
        default=None,
        help="model name (faster-whisper default: small; openai default: whisper-1)",
    )
    g.add_argument("--device", default="auto", help="faster-whisper device: auto, cpu, cuda")
    g.add_argument("--compute-type", default="default", help="faster-whisper compute type")
    g.add_argument(
        "--api-base-url",
        default=None,
        help="OpenAI-compatible base URL (default: $OPENAI_BASE_URL or OpenAI)",
    )
    g.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="env var holding the API key (default: OPENAI_API_KEY)",
    )
    t = p.add_argument_group("transcription")
    t.add_argument(
        "--language", default=None, help="ISO language code, e.g. en, hi (default: auto)"
    )
    t.add_argument("--prompt", default=None, help="initial prompt / vocabulary hint")
    t.add_argument("--word-timestamps", action="store_true", help="request word-level timestamps")
    t.add_argument(
        "--chunk-seconds",
        type=float,
        default=600.0,
        help="split audio longer than this (default: 600; 0 disables)",
    )
    t.add_argument("--loudnorm", action="store_true", help="apply EBU R128 loudness normalisation")
    t.add_argument(
        "--diarize",
        choices=sorted(DIARIZERS),
        default=None,
        help="speaker labels; 'energy' is an EXPERIMENTAL loudness heuristic",
    )
    o = p.add_argument_group("output")
    o.add_argument(
        "-f",
        "--formats",
        type=_csv,
        default=list(FORMATS),
        help=f"comma-separated subset of {','.join(FORMATS)} (default: all)",
    )
    o.add_argument(
        "--max-chars",
        type=int,
        default=42,
        help="subtitle characters per line (default: 42; 0 disables wrapping)",
    )
    o.add_argument("--max-lines", type=int, default=2, help="subtitle lines per cue (default: 2)")
    r = p.add_argument_group("run")
    r.add_argument("-j", "--workers", type=int, default=2, help="files in parallel (default: 2)")
    r.add_argument("--retries", type=int, default=2, help="retries per chunk on transient errors")
    r.add_argument("--retry-backoff", type=float, default=1.0, help="first retry delay in seconds")
    r.add_argument(
        "--extensions",
        type=_csv,
        default=None,
        help="file extensions to include (default: common audio and video)",
    )
    r.add_argument("--force", action="store_true", help="re-transcribe files already done")
    r.add_argument("--dry-run", action="store_true", help="list what would be done, then exit")
    r.add_argument("--no-progress", action="store_true", help="hide the progress bar")
    r.add_argument("--summary-json", type=Path, default=None, help="also write the summary here")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _backend_options(args: argparse.Namespace) -> dict[str, Any]:
    if args.backend == "faster-whisper":
        return {
            "model": args.model or "small",
            "device": args.device,
            "compute_type": args.compute_type,
        }
    if args.backend == "openai":
        return {
            "model": args.model or "whisper-1",
            "base_url": args.api_base_url,
            "api_key_env": args.api_key_env,
        }
    return {}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    err = sys.stderr

    try:
        wrap = WrapOptions(max_chars=args.max_chars or None, max_lines=args.max_lines)
        backend = get_backend(args.backend, **_backend_options(args))
        config = Config(
            input_dir=args.input,
            out_dir=args.output,
            formats=tuple(args.formats),
            language=args.language,
            word_timestamps=args.word_timestamps,
            prompt=args.prompt,
            chunk_seconds=args.chunk_seconds,
            workers=args.workers,
            retries=args.retries,
            retry_backoff=args.retry_backoff,
            wrap=wrap,
            loudnorm=args.loudnorm,
            diarizer=get_diarizer(args.diarize) if args.diarize else None,
            force=args.force,
            dry_run=args.dry_run,
            extensions=normalise_extensions(args.extensions)
            if args.extensions
            else MEDIA_EXTENSIONS,
        )
        pipeline = Pipeline(config, backend, progress=not args.no_progress and err.isatty())
        summary = pipeline.run()
    except FFmpegNotFoundError as exc:
        print(f"whisper-batch: {exc}", file=err)
        return 2
    except (BackendUnavailableError, ValueError, FileNotFoundError) as exc:
        print(f"whisper-batch: {exc}", file=err)
        return 2
    except KeyboardInterrupt:
        print(
            "\nwhisper-batch: interrupted; completed files are recorded, re-run to resume", file=err
        )
        return 130

    if not summary.results:
        print("whisper-batch: no media files found", file=err)
    print(summary.format_text(), file=err)
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
    return 1 if summary.failed else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
