"""Coverage-ledger windows: decide whether a zero count is a real zero."""

from __future__ import annotations

from datetime import date

from stockforecast.asof.visible import Segment, ledger_status
from stockforecast.store import Store

LEDGER_FIRST_DAY = date(1900, 1, 1)
LEDGER_LAST_DAY = date(9998, 12, 31)
TRUNCATED = "TRUNCATED"


class LedgerView:
    """Load one identity's coverage ledger once and answer window questions.

    The ledger records which date ranges a fetcher attempted and with what
    result. It contains no values, so reading it can never leak data; it only
    tells a feature whether the absence of rows in a window means "nothing
    happened" (status OK) or "we do not know" (MISSING, ERROR, never attempted).
    TRUNCATED ranges hold stored rows that are known to be incomplete (provider
    cap): they are not gaps, and ``truncated`` lists them separately.
    """

    def __init__(self, store: Store, scope: str, dataset: str, key: str) -> None:
        self.scope = scope
        self.dataset = dataset
        self.key = key
        self.segments: list[Segment] = ledger_status(
            store, scope, dataset, key, LEDGER_FIRST_DAY, LEDGER_LAST_DAY
        )

    def overlapping(self, start: date, end: date) -> list[Segment]:
        """Return the ledger segments overlapping an inclusive window, clipped to it."""
        if start > end:
            raise ValueError("start must be on or before end")
        return [
            Segment(max(item.start, start), min(item.end, end), item.status, item.reason)
            for item in self.segments
            if item.start <= end and item.end >= start
        ]

    def gaps(self, start: date, end: date) -> list[Segment]:
        """Return the parts of an inclusive window that are neither OK nor TRUNCATED."""
        return [
            item
            for item in self.overlapping(start, end)
            if item.status not in ("OK", TRUNCATED)
        ]

    def truncated(self, start: date, end: date) -> list[Segment]:
        """Return the TRUNCATED parts of an inclusive window (rows stored, incomplete)."""
        return [item for item in self.overlapping(start, end) if item.status == TRUNCATED]

    def window_reason(self, start: date, end: date) -> str | None:
        """None if the whole window is ledger OK, else a reason naming each gap."""
        gaps = self.gaps(start, end)
        if not gaps:
            return None
        parts = []
        for item in gaps:
            detail = f" ({item.reason})" if item.reason else ""
            parts.append(f"{item.status} {item.start}..{item.end}{detail}")
        return (
            f"ledger for {self.dataset} {self.key} not OK over window {start}..{end}: "
            + "; ".join(parts)
        )

    def summary(self, start: date, end: date) -> str:
        """One line describing the window's ledger state, for explain output."""
        return ", ".join(
            f"{item.status} {item.start}..{item.end}" for item in self.overlapping(start, end)
        )


__all__ = ["LEDGER_FIRST_DAY", "LEDGER_LAST_DAY", "LedgerView"]
