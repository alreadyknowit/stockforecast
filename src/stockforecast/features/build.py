"""Compute and persist feature values (shared by `features build`, `build-xs` and `predict`).

There is one feature path: the same FeatureService computations and the same
storage rows are used whether the grid is the full training grid or a single
as_of that a prediction needs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from stockforecast.features.service import (
    FeatureService,
    global_rows_for_storage,
    quarter_rows_for_storage,
    rows_for_storage,
    xs_rows_for_storage,
)
from stockforecast.features.types import GLOBAL_MODULES, GLOBAL_TICKER, TICKER_MODULES, XS_MODULE
from stockforecast.store import Store

BUILD_MODULES = sorted(TICKER_MODULES | GLOBAL_MODULES)
XS_BASE_MODULES = ("events", "fundamental", "news", "technical", "valuation")
GLOBAL_LABEL = "GLOBAL"

RowsCallback = Callable[[str, list[dict[str, Any]]], None]


def _noop(label: str, rows: list[dict[str, Any]]) -> None:
    return None


def _utc_naive(value: datetime) -> pd.Timestamp:
    """A cutoff as the UTC-naive timestamp the store keeps in feature_values.as_of."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def build_feature_values(
    store: Store,
    service: FeatureService,
    ticker_configs: list[Any],
    grid: list[tuple[date, datetime]],
    modules: set[str],
    run_id: str,
    write: bool = True,
    on_rows: RowsCallback = _noop,
    plan: dict[str, list[tuple[date, datetime]]] | None = None,
    config_hash: str | None = None,
    on_label: Callable[[str], None] | None = None,
) -> int:
    """Compute global and per-ticker modules on ``grid`` [(grid_date, cutoff)]; return row count.

    ``plan`` (label -> grid items; label GLOBAL or the ticker) restricts the work of
    an incremental build; labels missing from it compute nothing. Every written row
    carries ``config_hash`` (default: the current configs/features.yaml hash).
    Each ticker (and the global row) is written in its own transaction.
    """
    if config_hash is None:
        from stockforecast.features.incremental import feature_config_hash

        config_hash = feature_config_hash()

    def items(label: str) -> list[tuple[date, datetime]]:
        return grid if plan is None else plan.get(label, [])

    global_modules = modules & GLOBAL_MODULES
    ticker_modules = modules & TICKER_MODULES
    row_count = 0
    if global_modules and items(GLOBAL_LABEL):
        if write:
            store.connection.execute("BEGIN TRANSACTION")
        for grid_date, cutoff in items(GLOBAL_LABEL):
            global_rows = global_rows_for_storage(
                grid_date, service.compute_global(cutoff), global_modules, run_id
            )
            row_count += len(global_rows)
            on_rows(GLOBAL_LABEL, global_rows)
            if write:
                store.replace_feature_values(GLOBAL_TICKER, cutoff, global_rows, config_hash)
        if write:
            store.connection.execute("COMMIT")
        if on_label is not None:
            on_label(GLOBAL_LABEL)
    if not ticker_modules:
        return row_count
    for ticker_config in ticker_configs:
        ticker = ticker_config.ticker.upper()
        ticker_items = items(ticker)
        if not ticker_items:
            continue
        if write:
            store.connection.execute("BEGIN TRANSACTION")
        for grid_date, cutoff in ticker_items:
            computation = service.compute(
                ticker,
                cutoff,
                ticker_config.sector,
                sector_etf=ticker_config.sector_etf,
                aliases=getattr(ticker_config, "aliases", None),
            )
            feature_rows = rows_for_storage(
                ticker, grid_date, cutoff, computation, ticker_modules, run_id
            )
            row_count += len(feature_rows)
            on_rows(ticker, feature_rows)
            if write:
                store.replace_feature_values(ticker, cutoff, feature_rows, config_hash)
                if ticker_modules & {"fundamental", "valuation"}:
                    store.replace_quarterly_flows(
                        ticker,
                        grid_date,
                        cutoff,
                        quarter_rows_for_storage(computation.fundamental_context),
                        run_id,
                    )
        if write:
            store.connection.execute("COMMIT")
        if on_label is not None:
            on_label(ticker)
    return row_count


def xs_base_features(service: FeatureService, base_modules: set[str]) -> list[str]:
    registry = service.registry
    return sorted(
        spec.base_feature
        for spec in registry.values()
        if spec.module == XS_MODULE
        and spec.base_feature
        and registry[spec.base_feature].module in base_modules
    )


@dataclass
class XsResult:
    as_of_dates: int = 0
    tickers: int = 0
    row_count: int = 0
    universe: dict[str, list[int]] = field(default_factory=dict)


def build_cross_section(
    store: Store,
    service: FeatureService,
    sectors: dict[str, str],
    base_modules: set[str],
    run_id: str,
    write: bool = True,
    on_rows: RowsCallback = _noop,
    as_of: datetime | None = None,
    as_ofs: list[datetime] | None = None,
    config_hash: str | None = None,
) -> XsResult | None:
    """Rank stored same-date base values across ``sectors``' tickers; None if nothing stored.

    ``as_of`` (optional) restricts the work to that one cutoff; ``as_ofs`` (optional,
    incremental builds) to those cutoffs. When recomputing an as_of, xs rows of
    tickers no longer in ``sectors`` are removed for it.
    """
    if config_hash is None:
        from stockforecast.features.incremental import feature_config_hash

        config_hash = feature_config_hash()
    base_features = xs_base_features(service, base_modules)
    if as_ofs is not None:
        if not as_ofs:
            return None
        if len(as_ofs) <= 20:
            stored = pd.concat(
                [store.read_feature_values(as_of=item) for item in as_ofs], ignore_index=True
            )
        else:
            stored = store.read_feature_values()
            # Stored as_of values are UTC-naive; the incremental plan passes UTC-aware
            # cutoffs, so normalize them or nothing would match.
            wanted = {_utc_naive(item) for item in as_ofs}
            stored = stored.loc[pd.to_datetime(stored["as_of"]).isin(wanted)]
    else:
        stored = store.read_feature_values(as_of=as_of)
    stored = stored.loc[
        stored["ticker"].isin(list(sectors)) & stored["feature"].isin(base_features)
    ]
    if stored.empty:
        return None
    result = XsResult(
        as_of_dates=int(stored["as_of"].nunique()), tickers=int(stored["ticker"].nunique())
    )
    if write:
        store.connection.execute("BEGIN TRANSACTION")
    for as_of_value, group in stored.groupby("as_of", sort=True):
        cutoff = pd.Timestamp(as_of_value).to_pydatetime().replace(tzinfo=timezone.utc)
        grid_date = pd.Timestamp(group["grid_date"].iloc[0]).date()
        base = base_values(group, sectors)
        xs = service_cross_section(service, base, sectors, base_modules)
        for ticker, values in xs.items():
            rows = xs_rows_for_storage(grid_date, values, run_id)
            result.row_count += len(rows)
            on_rows(ticker, rows)
            for name, value in values.items():
                if name.startswith("xs_rank__") and "universe_size" in value.details:
                    result.universe.setdefault(name, []).append(
                        int(value.details["universe_size"])
                    )
            if write:
                store.replace_feature_values(ticker, cutoff, rows, config_hash)
        if write:
            store.delete_xs_rows_outside(cutoff, list(sectors))
    if write:
        store.connection.execute("COMMIT")
    return result


def base_values(
    group: pd.DataFrame, sectors: dict[str, str]
) -> dict[str, dict[str, tuple[float | None, str | None]]]:
    """Stored base feature values of one as_of: ticker -> feature -> (value, reason)."""
    base: dict[str, dict[str, tuple[float | None, str | None]]] = {
        ticker: {} for ticker in sectors
    }
    for row in group.itertuples(index=False):
        if str(row.ticker) not in base:
            continue
        value = None if pd.isna(row.value) else float(row.value)
        base[str(row.ticker)][str(row.feature)] = (value, row.reason)
    return {ticker: values for ticker, values in base.items() if values}


def service_cross_section(
    service: FeatureService,
    base: dict[str, dict[str, tuple[float | None, str | None]]],
    sectors: dict[str, str],
    base_modules: set[str],
) -> dict[str, Any]:
    from stockforecast.features.cross_section import compute_cross_section

    return compute_cross_section(base, sectors, service.settings, service.registry, base_modules)


__all__ = [
    "BUILD_MODULES",
    "GLOBAL_LABEL",
    "XS_BASE_MODULES",
    "XsResult",
    "base_values",
    "build_cross_section",
    "build_feature_values",
    "service_cross_section",
    "xs_base_features",
]
