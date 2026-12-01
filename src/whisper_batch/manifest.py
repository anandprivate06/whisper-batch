"""Resumable state: a JSON manifest with per-file status and content hashes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STATE_DIR = ".whisper-batch"
MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1


def sha256_file(path: Path, *, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class FileRecord:
    status: str  # "done" | "failed"
    sha256: str
    size: int
    mtime_ns: int
    fingerprint: str = ""
    outputs: list[str] = field(default_factory=list)
    duration: float | None = None
    attempts: int = 0
    error: str | None = None
    updated_at: float = 0.0


class Manifest:
    """Thread-safe manifest stored at ``<out>/.whisper-batch/manifest.json``."""

    def __init__(self, out_dir: Path) -> None:
        self.dir = out_dir / STATE_DIR
        self.path = self.dir / MANIFEST_NAME
        self._lock = threading.Lock()
        self.records: dict[str, FileRecord] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"manifest {self.path} is corrupt ({exc.msg}); move it away to start fresh"
            ) from exc
        if data.get("version") != MANIFEST_VERSION:
            raise ValueError(f"unsupported manifest version in {self.path}")
        known = set(FileRecord.__dataclass_fields__)
        for rel, rec in data.get("files", {}).items():
            self.records[rel] = FileRecord(**{k: v for k, v in rec.items() if k in known})

    def get(self, rel: str) -> FileRecord | None:
        with self._lock:
            return self.records.get(rel)

    def file_hash(self, rel: str, path: Path) -> str:
        """Content hash, reusing the stored one when size and mtime are unchanged."""
        st = path.stat()
        rec = self.get(rel)
        if rec and rec.sha256 and rec.size == st.st_size and rec.mtime_ns == st.st_mtime_ns:
            return rec.sha256
        return sha256_file(path)

    def put(self, rel: str, record: FileRecord) -> None:
        record.updated_at = time.time()
        with self._lock:
            self.records[rel] = record
            self._save_locked()

    def _save_locked(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": MANIFEST_VERSION,
            "files": {k: asdict(v) for k, v in sorted(self.records.items())},
        }
        fd, tmp = tempfile.mkstemp(prefix=".manifest-", dir=self.dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=1)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
