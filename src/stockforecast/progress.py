"""One-line-per-item progress output with elapsed time and a simple ETA."""

from __future__ import annotations

import time
from typing import Callable


def _duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class ProgressPrinter:
    """Print ``[index/total] TICKER: <label>=N, elapsed X, ETA Y`` once per finished item."""

    def __init__(
        self,
        total: int,
        label: str = "items written",
        echo: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.total = total
        self.label = label
        self.echo = echo
        self.clock = clock
        self.started = clock()
        self.done = 0

    def line(self, name: str, items: int) -> str:
        self.done += 1
        elapsed = self.clock() - self.started
        remaining = max(self.total - self.done, 0)
        eta = elapsed / self.done * remaining if self.done else 0.0
        return (
            f"[{self.done}/{self.total}] {name}: {self.label}={items}, "
            f"elapsed {_duration(elapsed)}, ETA {_duration(eta)}"
        )

    def __call__(self, name: str, items: int) -> None:
        self.echo(self.line(name, items))
