"""Minimal dependency-free progress bar for stderr."""

from __future__ import annotations

import sys
import threading
import time
from typing import TextIO


class Progress:
    def __init__(
        self, total: int, *, enabled: bool = True, stream: TextIO | None = None, width: int = 28
    ) -> None:
        self.total = total
        self.done = 0
        self.stream = stream or sys.stderr
        self.enabled = enabled
        self.width = width
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._last = ""

    def advance(self, label: str = "") -> None:
        with self._lock:
            self.done += 1
            self._render(label)

    def _render(self, label: str) -> None:
        if not self.enabled or self.total <= 0:
            return
        frac = self.done / self.total
        filled = int(self.width * frac)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.monotonic() - self._t0
        label = label if len(label) <= 40 else "..." + label[-37:]
        line = f"\r[{bar}] {self.done}/{self.total} {elapsed:6.1f}s {label}"
        pad = max(0, len(self._last) - len(line))
        self.stream.write(line + " " * pad)
        self.stream.flush()
        self._last = line

    def close(self) -> None:
        if self.enabled and self.total > 0:
            self.stream.write("\n")
            self.stream.flush()
