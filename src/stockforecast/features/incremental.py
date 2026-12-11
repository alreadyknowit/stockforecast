"""Incremental feature builds: decide which (ticker, as_of) rows to compute.

A stored row is skipped unless it is affected:

- ``new``: no stored row for (ticker, as_of), or a selected module is absent.
- ``config``: configs/features.yaml changed since the row was computed (its stored
  hash differs; a row without a hash, written before hashes existed, counts as
  changed when the file's modification time is later than its computed_at;
  otherwise it is adopted: the current hash is stamped on it).
- ``late_data``: an input observation of the ticker, its sector ETF, or any global
  dataset (benchmarks, FRED, SPF) has ``fetched_at > computed_at`` and
  ``available_time <= as_of``: history that arrived after the row was computed
  but was visible at its cutoff (late fetches, newly added tickers, new vintages).
- ``sentiment``: a FinBERT score of a headline visible at the cutoff was written
  after the row was computed (news module only).
- ``full``: ``--full`` forces every row.

Cross-sectional (xs) rows of an as_of are recomputed when any configured ticker's
base row for that as_of was computed after the as_of's xs rows (``base_recomputed``),
when the config changed, when a ticker with xs rows left the universe, or when
the as_of has base rows but no xs rows yet (``new``).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.asof.arrivals import observation_arrivals, sentiment_arrivals
from stockforecast.features.types import GLOBAL_MODULES, GLOBAL_TICKER, TICKER_MODULES, XS_MODULE
from stockforecast.settings import PROJECT_ROOT
from stockforecast.store import Store

FEATURE_CONFIG_PATH = PROJECT_ROOT / "configs" / "features.yaml"
GLOBAL_LABEL = "GLOBAL"
REASONS = ("full", "config", "late_data", "sentiment", "base_recomputed", "universe")


def feature_config_hash(path: Path | None = None) -> str:
    """sha256 (first 16 hex digits) of configs/features.yaml."""
    data = Path(path or FEATURE_CONFIG_PATH).read_bytes()
    return hashlib.sha256(data).hexdigest()[:16]


def feature_config_mtime(path: Path | None = None) -> datetime:
    """Modification time of configs/features.yaml as naive UTC."""
    stamp = Path(path or FEATURE_CONFIG_PATH).stat().st_mtime
    return datetime.fromtimestamp(stamp, tz=timezone.utc).replace(tzinfo=None)


def _naive(value: Any) -> datetime:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp.to_pydatetime()


@dataclass
class FeaturePlan:
    """What an incremental build computes, and why."""

    work: dict[str, list[tuple[date, datetime]]] = field(default_factory=dict)
    skipped: int = 0
    new: int = 0
    recomputed: Counter[str] = field(default_factory=Counter)
    adopt: dict[str, list[datetime]] = field(default_factory=dict)  # ticker -> as_of
    by_label: dict[str, Counter[str]] = field(default_factory=dict)

    @property
    def rows_to_compute(self) -> int:
        return sum(len(items) for items in self.work.values())

    def _add(self, label: str, category: str) -> None:
        self.by_label.setdefault(label, Counter())[category] += 1

    def summary_line(self) -> str:
        reasons = ", ".join(f"{name}={count}" for name, count in sorted(self.recomputed.items()))
        return (
            f"Incremental: skipped={self.skipped} recomputed={sum(self.recomputed.values())}"
            f" ({reasons or 'none'}) new={self.new}"
        )


def _summary_index(summary: pd.DataFrame) -> dict[tuple[str, datetime], Any]:
    return {
        (str(row.ticker), _naive(row.as_of)): row for row in summary.itertuples(index=False)
    }


def _late(arrivals: pd.DataFrame, computed: list[datetime], cutoffs: list[datetime]) -> np.ndarray:
    """Per row: is there an arrival with fetched_at > computed_at and available_time <= as_of?"""
    if arrivals.empty or not computed:
        return np.zeros(len(computed), dtype=bool)
    fetched = pd.to_datetime(arrivals["fetched_at"]).to_numpy("datetime64[us]")
    available = pd.to_datetime(arrivals["available_time"]).to_numpy("datetime64[us]")
    c = np.array(computed, dtype="datetime64[us]")
    x = np.array(cutoffs, dtype="datetime64[us]")
    return ((fetched[None, :] > c[:, None]) & (available[None, :] <= x[:, None])).any(axis=1)


def _hash_list(value: Any) -> list[str]:
    """Stored hash list of a summary row (NULL when every row is hash-less)."""
    if value is None or (not hasattr(value, "__iter__") and pd.isna(value)):
        return []
    return [str(item) for item in value]


def _config_state(row: Any, config_hash: str, config_mtime: datetime) -> str:
    """'ok', 'changed', or 'adopt' (hash-less rows computed after the last config edit)."""
    hashes = _hash_list(row.hashes)
    if any(item != config_hash for item in hashes):
        return "changed"
    if int(row.legacy_rows) > 0:
        return "changed" if config_mtime > _naive(row.computed_at) else "adopt"
    return "ok"


def plan_feature_build(
    store: Store,
    ticker_configs: list[Any],
    grid: list[tuple[date, datetime]],
    modules: set[str],
    config_hash: str,
    config_mtime: datetime,
    full: bool = False,
    news_revision: str | None = None,
) -> FeaturePlan:
    """Plan the (label, as_of) rows of a base build (global row + per-ticker modules)."""
    plan = FeaturePlan()
    global_modules = modules & GLOBAL_MODULES
    ticker_modules = modules & TICKER_MODULES
    labels: list[tuple[str, str, set[str], str | None]] = []
    if global_modules:
        labels.append((GLOBAL_LABEL, GLOBAL_TICKER, global_modules, None))
    if ticker_modules:
        for config in ticker_configs:
            labels.append(
                (config.ticker.upper(), config.ticker.upper(), ticker_modules,
                 str(config.sector_etf).upper())
            )
    if not labels or not grid:
        return plan
    summary = store.feature_row_summary(modules)
    index = _summary_index(summary)
    cutoffs = [(day, cutoff, _naive(cutoff)) for day, cutoff in grid]
    stored_times = [
        _naive(index[(key, naive)].computed_at)
        for _, key, _, _ in labels
        for _, _, naive in cutoffs
        if (key, naive) in index
    ]
    arrivals = pd.DataFrame(columns=["scope", "key", "fetched_at", "available_time"])
    scores = arrivals
    if stored_times and not full:
        since = min(stored_times)
        arrivals = observation_arrivals(store, since)
        if "news" in ticker_modules and news_revision:
            scores = sentiment_arrivals(store, since, news_revision)
    global_arrivals = arrivals.loc[arrivals["scope"] == "global"]
    for label, key, wanted, sector_etf in labels:
        work: list[tuple[date, datetime]] = []
        existing: list[tuple[date, datetime, datetime, Any]] = []
        for day, cutoff, naive in cutoffs:
            row = index.get((key, naive))
            if row is None or not wanted <= {str(item) for item in row.modules}:
                plan.new += 1
                plan._add(label, "new")
                work.append((day, cutoff))
            elif full:
                plan.recomputed["full"] += 1
                plan._add(label, "full")
                work.append((day, cutoff))
            else:
                existing.append((day, cutoff, naive, row))
        if existing:
            if key == GLOBAL_TICKER:
                relevant = global_arrivals
            else:
                relevant = arrivals.loc[
                    (arrivals["scope"] == "global")
                    | ((arrivals["scope"] == "ticker") & (arrivals["key"] == key))
                    | ((arrivals["scope"] == "sector") & (arrivals["key"] == sector_etf))
                ]
            computed = [_naive(item[3].computed_at) for item in existing]
            naive_cutoffs = [item[2] for item in existing]
            late = _late(relevant, computed, naive_cutoffs)
            if "news" in wanted and not scores.empty:
                sentiment = _late(scores.loc[scores["key"] == key], computed, naive_cutoffs)
            else:
                sentiment = np.zeros(len(existing), dtype=bool)
            for position, (day, cutoff, naive, row) in enumerate(existing):
                state = _config_state(row, config_hash, config_mtime)
                reason = None
                if state == "changed":
                    reason = "config"
                elif late[position]:
                    reason = "late_data"
                elif sentiment[position]:
                    reason = "sentiment"
                if reason is None:
                    plan.skipped += 1
                    plan._add(label, "skipped")
                    if state == "adopt":
                        plan.adopt.setdefault(key, []).append(naive)
                else:
                    plan.recomputed[reason] += 1
                    plan._add(label, reason)
                    work.append((day, cutoff))
        if work:
            plan.work[label] = work
    return plan


@dataclass
class XsPlan:
    """The as_of cutoffs whose xs rows are (re)computed, and why."""

    as_ofs: list[datetime] = field(default_factory=list)  # naive UTC
    skipped: int = 0
    new: int = 0
    recomputed: Counter[str] = field(default_factory=Counter)
    adopt: list[datetime] = field(default_factory=list)

    def summary_line(self) -> str:
        reasons = ", ".join(f"{name}={count}" for name, count in sorted(self.recomputed.items()))
        return (
            f"Incremental (xs as_of dates): skipped={self.skipped} "
            f"recomputed={sum(self.recomputed.values())} ({reasons or 'none'}) new={self.new}"
        )


def plan_cross_section(
    store: Store,
    tickers: list[str],
    base_modules: set[str],
    config_hash: str,
    config_mtime: datetime,
    full: bool = False,
) -> XsPlan:
    """Plan the as_of dates whose cross-sectional rows need computing."""
    plan = XsPlan()
    universe = {ticker.upper() for ticker in tickers}
    base = store.feature_row_summary(base_modules)
    base = base.loc[base["ticker"].isin(list(universe))]
    if base.empty:
        return plan
    base_latest = base.groupby("as_of")["computed_max"].max()
    xs = store.feature_row_summary({XS_MODULE})
    xs_index: dict[datetime, dict[str, Any]] = {}
    for as_of_value, group in xs.groupby("as_of"):
        hashes = sorted({h for items in group["hashes"] for h in _hash_list(items)})
        xs_index[_naive(as_of_value)] = {
            "computed_at": _naive(group["computed_at"].min()),
            "tickers": set(group["ticker"].astype(str)),
            "hashes": hashes,
            "legacy_rows": int(group["legacy_rows"].sum()),
        }
    for as_of_value in sorted(base_latest.index):
        naive = _naive(as_of_value)
        stored = xs_index.get(naive)
        if stored is None:
            plan.new += 1
            plan.as_ofs.append(naive)
            continue
        reason = None
        if full:
            reason = "full"
        elif any(item != config_hash for item in stored["hashes"]) or (
            stored["legacy_rows"] > 0 and config_mtime > stored["computed_at"]
        ):
            reason = "config"
        elif _naive(base_latest[as_of_value]) > stored["computed_at"]:
            reason = "base_recomputed"
        elif stored["tickers"] - universe:
            reason = "universe"
        if reason is None:
            plan.skipped += 1
            if stored["legacy_rows"] > 0:
                plan.adopt.append(naive)
        else:
            plan.recomputed[reason] += 1
            plan.as_ofs.append(naive)
    return plan


__all__ = [
    "FEATURE_CONFIG_PATH",
    "FeaturePlan",
    "REASONS",
    "XsPlan",
    "feature_config_hash",
    "feature_config_mtime",
    "plan_cross_section",
    "plan_feature_build",
]
