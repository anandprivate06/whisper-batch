# whisper-batch

**Transcribe folders of audio and video with one command.** Recursive discovery,
ffmpeg audio extraction, chunking of long files, parallel workers, retries, and a
resumable manifest. Writes TXT, SRT, VTT and JSON.

> Not yet published to PyPI; install from GitHub as shown below. The PyPI package name will be confirmed at the first release.

## Why

Running Whisper on one file is easy. Running it on 400 lecture recordings spread over
nested folders, with a crash at file 237 and a laptop that went to sleep, is not.
`whisper-batch` deals with the parts around the model:

- finds every media file under a folder (audio and video), skipping hidden files and its own output folder;
- uses ffmpeg to extract and normalise the audio (mono, 16 kHz, 16-bit PCM, optional EBU R128 loudness);
- splits long recordings at the quietest point near each chunk boundary;
- records each file's status and SHA-256 in a manifest, so a re-run **skips finished files** and picks up failed or changed ones;
- runs several files in parallel and retries transient backend errors with exponential backoff;
- writes subtitles with configurable line wrapping (characters per line, lines per cue).

The core has **no runtime Python dependencies**. Backends are optional.

## Install

```bash
pip install "git+https://github.com/anandprivate06/whisper-batch"
# or from a checkout
uv pip install ".[faster-whisper]"   # local transcription (downloads a model on first use)
uv pip install .                     # core only: use the OpenAI-compatible backend
```

You also need **ffmpeg** on `PATH` (`brew install ffmpeg`, `sudo apt install ffmpeg`,
`winget install ffmpeg`), or set `WHISPER_BATCH_FFMPEG=/path/to/ffmpeg`. If it is missing,
whisper-batch stops with an install hint and exit code 2. Python 3.10+.

## 60-second quickstart

```bash
# Local, with faster-whisper (default backend, "small" model)
whisper-batch ./recordings -o ./transcripts

# See what would happen first
whisper-batch ./recordings -o ./transcripts --dry-run

# Hindi audio, word timestamps, 4 files at a time, only SRT + JSON
whisper-batch ./recordings -o ./transcripts --language hi --word-timestamps -j 4 -f srt,json

# OpenAI-compatible API (audio is uploaded to that server)
export OPENAI_API_KEY=...            # never pass keys on the command line
whisper-batch ./recordings -o ./transcripts --backend openai

# Interrupted? Run the same command again: finished files are skipped.
```

Output mirrors the input tree:

```
recordings/talks/day1/keynote.mp4  ->  transcripts/talks/day1/keynote.{txt,srt,vtt,json}
```

If two inputs in one folder share a name (`talk.mp4` and `talk.wav`), both keep their
extension (`talk.mp4.srt`, `talk.wav.srt`) so outputs never overwrite each other.

## CLI reference

```
whisper-batch INPUT -o OUT
  backend:        --backend faster-whisper|openai|fake   --model NAME
                  --device auto|cpu|cuda   --compute-type TYPE        (faster-whisper)
                  --api-base-url URL   --api-key-env VAR              (openai)
  transcription:  --language CODE   --prompt TEXT   --word-timestamps
                  --chunk-seconds 600 (0 disables)   --loudnorm   --diarize energy
  output:         -f/--formats txt,srt,vtt,json   --max-chars 42 (0 disables)   --max-lines 2
  run:            -j/--workers 2   --retries 2   --retry-backoff 1.0
                  --extensions mp3,mp4,...   --force   --dry-run   --no-progress
                  --summary-json PATH
```

- `INPUT` can be a directory (searched recursively) or a single file.
- Exit codes: `0` all files done or skipped, `1` at least one file failed, `2` usage error,
  ffmpeg missing or backend unavailable, `130` interrupted.
- A summary (counts, audio minutes, wall time, failures) is printed to stderr and saved to
  `OUT/.whisper-batch/last_summary.json`. The progress bar is shown only on a terminal.

## How resuming works

`OUT/.whisper-batch/manifest.json` holds one record per input (relative path): status
(`done` / `failed`), SHA-256 of the file, size, mtime, an options fingerprint, outputs,
attempts and the last error. A file is skipped when all of these hold:

- its status is `done`;
- the content hash matches (the stored hash is reused when size and mtime are unchanged, so
  unchanged files are not re-read);
- the fingerprint matches (backend, model, language, prompt, word timestamps, chunk size,
  loudnorm, diarizer);
- every requested output file exists.

Raw transcripts are cached in `OUT/.whisper-batch/transcripts/`. Asking for a new output
format or different wrapping re-renders from the cache without calling the backend again.
`--force` re-transcribes everything. Failed files are retried on the next run.

## Backends

| Backend | Runs | Notes |
|---|---|---|
| `faster-whisper` | locally (CPU or CUDA) | `pip install 'whisper-batch[faster-whisper]'`. The model downloads on first use. VAD filter on. With one GPU, keep `-j` low (1–2). |
| `openai` | remote HTTP | Any server with an OpenAI-compatible `POST /audio/transcriptions` endpoint. Key from `OPENAI_API_KEY` (or `--api-key-env`), URL from `--api-base-url` / `OPENAI_BASE_URL`. Uses `verbose_json` for segment and word timestamps. A 16 kHz mono WAV chunk is about 1.9 MB per minute; the default 600 s chunk stays under the 25 MB upload limit that OpenAI's hosted API documents (other servers may differ). 429 and 5xx responses are retried. |
| `fake` | locally | Deterministic placeholder text; used by the tests. Not speech recognition. |

Costs: whisper-batch does not estimate prices. Check your provider's current pricing.

Custom backend: implement `transcribe(wav_path, options) -> Transcript` and
`fingerprint() -> str`, then call `whisper_batch.register_backend("name", factory)`.

## Outputs

- **TXT**: one segment per line (prefixed by a speaker label if present).
- **SRT / VTT**: cues wrapped to `--max-chars` per line and `--max-lines` per cue. Long
  segments are split into several cues. Cue times come from word timestamps when available,
  otherwise they are interpolated by character count. Overlapping cues are clamped.
- **JSON**: `source`, `sha256`, `backend`, `generator`, `language`, `duration`, `text`, and
  `segments[]` with `start`, `end`, `text`, `speaker` and `words[]` (`start`, `end`, `word`,
  `probability`) when the backend provides them.

## Speaker labels (experimental)

`--diarize energy` is a **placeholder, not real diarization**. It splits segments into two
groups by average loudness. That can help when one voice is consistently louder (a close
interviewer mic and a distant guest), and is wrong in most other cases. The real feature is the
hook: any callable `hook(wav_path, segments) -> segments` that sets `Segment.speaker` can be
passed as `Config(diarizer=...)`, for example a wrapper around a diarization model you
trust.

## Python API

```python
from pathlib import Path
from whisper_batch import Config, WrapOptions, get_backend, run

backend = get_backend("faster-whisper", model="small", device="auto")
summary = run(
    Config(input_dir=Path("recordings"), out_dir=Path("transcripts"),
           formats=("srt", "json"), language="en", workers=2,
           wrap=WrapOptions(max_chars=42, max_lines=2)),
    backend,
)
print(summary.format_text())
```

## Data handling

- With `faster-whisper` everything stays on your machine. whisper-batch has no telemetry.
- With `openai`, audio chunks are **uploaded** to the configured server. Read its data policy first.
- API keys come only from environment variables. They are never written to the manifest,
  logs or outputs.
- Temporary WAV files go to the system temp directory and are deleted after each file.
- Transcripts may contain personal data. Protect the output folder accordingly.

## Limitations

- In this repository's tests, only the `fake` backend runs end to end. The faster-whisper and
  OpenAI backends are tested against mocks (an injected model object and a fake HTTP
  function). They have not been exercised against a real model or the live API in CI.
- Chunk boundaries are cut at the quietest 100 ms within 5 s of the limit, with no overlap. A word
  can still be cut, and the model gets no context from the previous chunk.
- The manifest is safe for parallel workers inside one process, but not for two whisper-batch
  processes writing to the same output folder at once.
- Hashing large videos on the first run takes time (each file is read once).
- `--diarize energy` is experimental (see above).
- No translation task, no VAD-only pre-segmentation, no GPU scheduling across processes yet.

## Roadmap

- A real diarization adapter (for example pyannote) behind an optional extra.
- Overlapping chunks with de-duplication of the overlap text.
- More backends (whisper.cpp server, Deepgram/AssemblyAI-style HTTP APIs) via the registry.
- `--translate` (Whisper translate task) and per-folder language hints.
- A lock file to guard against concurrent runs on the same output folder.

See [docs/good-first-issues.md](docs/good-first-issues.md) for starter tasks.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please don't attach private recordings to issues.

## License

Apache-2.0. Copyright 2026 Anand Mishra.
