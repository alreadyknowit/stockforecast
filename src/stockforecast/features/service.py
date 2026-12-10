"""As-of orchestration for per-ticker, global, and cross-sectional feature modules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from stockforecast.asof import (
    AsOfPanel,
    LedgerView,
    NewsSentimentLookup,
    attach_index,
    ledger_status,
    visible_calendar,
)
from stockforecast.features.cross_section import compute_cross_section
from stockforecast.features.events import compute_events
from stockforecast.features.fed import FedInputs, SpfMapping, compute_fed, read_spf_mapping
from stockforecast.features.fundamental import (
    FundamentalContext,
    compute_fundamentals,
)
from stockforecast.features.macro import MACRO_SERIES, MacroInputs, compute_macro
from stockforecast.features.market import compute_market, compute_technical_rel
from stockforecast.features.news import compute_news
from stockforecast.features.registry import (
    feature_registry,
    load_feature_config,
    load_fundamentals_map,
)
from stockforecast.features.series import SeriesView
from stockforecast.features.technical import compute_technical, price_frame
from stockforecast.features.types import GLOBAL_TICKER, XS_MODULE, FeatureSpec, FeatureValue
from stockforecast.features.valuation import compute_valuation
from stockforecast.settings import PROJECT_ROOT
from stockforecast.store import Store

LEDGER_START = date(1900, 1, 1)


@dataclass
class FeatureComputation:
    values: dict[str, FeatureValue]
    registry: dict[str, FeatureSpec]
    fundamental_context: FundamentalContext
    dcf_details: dict[str, Any]
    technical_prices: pd.DataFrame
    visible_prices: pd.DataFrame
    split_rescaling_rows: pd.DataFrame
    treasury_rows: pd.DataFrame


@dataclass
class GlobalComputation:
    values: dict[str, FeatureValue]
    registry: dict[str, FeatureSpec]
    spf_mapping: SpfMapping


class FeatureService:
    """Compute features for one ticker (or the global row) at one point-in-time cutoff."""

    def __init__(
        self,
        store: Store,
        config_dir: Path | str | None = None,
        spf_columns_doc: Path | str | None = None,
    ) -> None:
        self.store = store
        self.settings = load_feature_config(config_dir)
        self.mapping = load_fundamentals_map(config_dir)
        self.registry = feature_registry(self.settings)
        self._panels: dict[tuple[str, str, str], AsOfPanel] = {}
        self._ledger_views: dict[tuple[str, str, str], LedgerView] = {}
        self._index_frames: dict[tuple[str, str, datetime], pd.DataFrame] = {}
        self._sentiment: dict[str, NewsSentimentLookup] = {}
        self._ledgers: dict[str, list[tuple[date, date, str, str | None]]] = {}
        doc = Path(spf_columns_doc or self.settings["fed"]["spf_columns_doc"])
        self.spf_columns_doc = doc if doc.is_absolute() else PROJECT_ROOT / doc
        self._spf_mapping: SpfMapping | None = None

    @property
    def spf_mapping(self) -> SpfMapping:
        if self._spf_mapping is None:
            self._spf_mapping = read_spf_mapping(self.spf_columns_doc)
        return self._spf_mapping

    def _ledger_reason(self, series_id: str, day: date) -> str | None:
        """Explain a gap from the coverage ledger (why data is absent), never a value."""
        if series_id not in self._ledgers:
            self._ledgers[series_id] = [
                (segment.start, segment.end, segment.status, segment.reason)
                for segment in ledger_status(
                    self.store,
                    "global",
                    "fred_series",
                    series_id,
                    LEDGER_START,
                    date.today() + timedelta(days=1),
                )
            ]
        for start, end, status, reason in self._ledgers[series_id]:
            if start <= day <= end and status != "OK":
                detail = f": {reason}" if reason else ""
                return f"ledger {status} for {series_id} {start}..{end}{detail}"
        return None

    def compute_global(self, as_of: datetime) -> GlobalComputation:
        """Compute the macro, fed, and market modules once for an as_of (ticker '*')."""
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        cutoff = as_of.astimezone(timezone.utc)
        series = {
            series_id: SeriesView(
                series_id,
                self._panel("global", "fred_series", series_id).at(cutoff),
                cutoff,
                field=series_id,
            )
            for series_id in MACRO_SERIES
        }
        macro = compute_macro(
            MacroInputs(as_of=cutoff, series=series, ledger_reason=self._ledger_reason),
            self.settings,
            self.registry,
        )
        fed_config = self.settings["fed"]
        spf_rows = {
            str(code): self._panel("global", "spf_mean_level", str(code)).at(cutoff)
            for code in fed_config["spf_variables"].values()
        }
        sep_rows = {
            str(series_id): self._panel("global", "fred_series", str(series_id)).at(cutoff)
            for series_id in {
                fed_config["sep_median"],
                fed_config["sep_median_longrun"],
                *fed_config["sep_age_series"],
            }
        }
        fed = compute_fed(
            FedInputs(
                as_of=cutoff,
                spf_rows=spf_rows,
                sep_rows=sep_rows,
                spf_mapping=self.spf_mapping,
            ),
            macro,
            self.settings,
            self.registry,
        )
        market_config = self.settings["market"]
        spy = self.index_frame("global", str(market_config["spy"]), cutoff)
        qqq = self.index_frame("global", str(market_config["qqq"]), cutoff)
        market = compute_market(cutoff.date(), spy, qqq, self.settings, self.registry)
        return GlobalComputation(
            values={**macro, **fed, **market},
            registry=self.registry,
            spf_mapping=self.spf_mapping,
        )

    def compute_cross_section(
        self,
        as_of: datetime,
        tickers: list[Any],
        modules: set[str] | None = None,
    ) -> tuple[dict[str, dict[str, FeatureValue]], dict[str, dict[str, FeatureValue]]]:
        """Compute base features for every configured ticker, then same-date xs features.

        Returns (base values by ticker, xs values by ticker). Used by explain and
        leak-check; ``features build-xs`` reads the stored values instead.
        """
        base: dict[str, dict[str, FeatureValue]] = {}
        sectors: dict[str, str] = {}
        for item in tickers:
            symbol = item.ticker.upper()
            base[symbol] = self.compute(
                symbol,
                as_of,
                item.sector,
                sector_etf=getattr(item, "sector_etf", None),
                aliases=getattr(item, "aliases", None),
            ).values
            sectors[symbol] = item.sector
        xs = compute_cross_section(
            {
                ticker: {name: (value.value, value.reason) for name, value in values.items()}
                for ticker, values in base.items()
            },
            sectors,
            self.settings,
            self.registry,
            modules,
        )
        return base, xs

    def _panel(self, scope: str, dataset: str, key: str) -> AsOfPanel:
        identity = (scope, dataset, key.upper())
        if identity not in self._panels:
            self._panels[identity] = AsOfPanel(
                self.store, scope, dataset, key.upper()
            )
        return self._panels[identity]

    def index_frame(self, scope: str, key: str, cutoff: datetime) -> pd.DataFrame:
        """Wide visible price frame plus the total-return index columns.

        The index (``asof.returns``) chains raw close and dividends on one
        split basis; SPY's visible sessions are the trading calendar, so a
        day SPY traded but this symbol has no close breaks the chain.
        """
        identity = (scope, key.upper(), cutoff)
        if identity in self._index_frames:
            return self._index_frames[identity]
        if self._index_frames and next(iter(self._index_frames))[2] != cutoff:
            self._index_frames.clear()
        panel = self._panel(scope, "price_daily", key)
        calendar = None
        if not (scope == "global" and key.upper() == "SPY"):
            calendar = visible_calendar(self._panel("global", "price_daily", "SPY").at(cutoff))
        index = panel.total_return_index(
            cutoff,
            end=cutoff.date(),
            calendar=calendar,
            ledger=self.ledger_view(scope, "price_daily", key),
        )
        frame = attach_index(price_frame(panel.at(cutoff), cutoff.date()), index)
        self._index_frames[identity] = frame
        return frame

    def ledger_view(self, scope: str, dataset: str, key: str) -> LedgerView:
        identity = (scope, dataset, key.upper())
        if identity not in self._ledger_views:
            self._ledger_views[identity] = LedgerView(self.store, scope, dataset, key.upper())
        return self._ledger_views[identity]

    def sentiment(self, ticker: str) -> NewsSentimentLookup:
        ticker = ticker.upper()
        if ticker not in self._sentiment:
            self._sentiment[ticker] = NewsSentimentLookup(
                self.store, ticker, str(self.settings["news"]["model_revision"])
            )
        return self._sentiment[ticker]

    def compute(
        self,
        ticker: str,
        as_of: datetime,
        sector: str,
        sector_etf: str | None = None,
        aliases: list[str] | None = None,
    ) -> FeatureComputation:
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        cutoff = as_of.astimezone(timezone.utc)
        ticker = ticker.upper()
        price_panel = self._panel("ticker", "price_daily", ticker)
        visible_prices = price_panel.at(cutoff)
        price_data = self.index_frame("ticker", ticker, cutoff)
        spy_data = self.index_frame("global", "SPY", cutoff)
        technical = compute_technical(
            ticker,
            cutoff.date(),
            price_data,
            spy_data,
            self.settings,
            self.registry,
        )

        fact_rows = self._panel("ticker", "edgar_fact", ticker).at(cutoff)
        filing_rows = self._panel("ticker", "edgar_filing", ticker).at(cutoff)
        fundamental_values, context = compute_fundamentals(
            cutoff.date(),
            fact_rows,
            filing_rows,
            self.mapping,
            self.settings["fundamental"],
        )
        treasury_rows = self._panel("global", "fred_series", "DGS10").at(cutoff)
        future_splits = price_panel.split_rescaling_rows(cutoff.date())
        valuation_values, dcf_details = compute_valuation(
            ticker,
            sector,
            cutoff.date(),
            cutoff,
            price_data,
            visible_prices,
            future_splits,
            treasury_rows,
            context,
            {**technical, **fundamental_values},
            self.settings,
            self.registry,
        )
        sector_data = (
            self.index_frame("sector", sector_etf, cutoff) if sector_etf else pd.DataFrame()
        )
        relative = compute_technical_rel(
            ticker,
            cutoff.date(),
            price_data,
            spy_data,
            sector_etf,
            sector_data,
            self.settings,
            self.registry,
        )
        events = compute_events(
            ticker,
            cutoff,
            filing_rows,
            self.ledger_view("ticker", "edgar_filing", ticker),
            price_data,
            spy_data,
            self.ledger_view("global", "price_daily", self.settings["events"]["benchmark"]),
            self.settings,
            self.registry,
        )
        news = compute_news(
            ticker,
            cutoff,
            self._panel("ticker", "news_company", ticker).at(cutoff),
            self.ledger_view("ticker", "news_company", ticker),
            self.sentiment(ticker),
            aliases,
            self.settings,
            self.registry,
        )
        return FeatureComputation(
            values={
                **technical,
                **fundamental_values,
                **valuation_values,
                **relative,
                **events,
                **news,
            },
            registry=self.registry,
            fundamental_context=context,
            dcf_details=dcf_details,
            technical_prices=price_data,
            visible_prices=visible_prices,
            split_rescaling_rows=future_splits,
            treasury_rows=treasury_rows,
        )


def quarter_rows_for_storage(context: FundamentalContext) -> list[dict[str, Any]]:
    """Flatten quarterly flow calculations for the rebuildable derived table."""
    rows: list[dict[str, Any]] = []
    for item, quarters in context.quarters.items():
        for row in quarters:
            rows.append(
                {
                    **row,
                    "source_facts": [
                        {
                            "period_end": source["event_time"],
                            "value": source["value"],
                            "accession": source["accession"],
                            "tag": source["tag"],
                            "duration": source["duration"],
                            "available_time": source["available_time"],
                        }
                        for source in row["inputs"]
                    ],
                }
            )
    return rows


def rows_for_storage(
    ticker: str,
    grid_date: date,
    as_of: datetime,
    computation: FeatureComputation,
    modules: set[str],
    run_id: str,
    computed_at: datetime | None = None,
) -> list[dict[str, Any]]:
    timestamp = computed_at or datetime.now(timezone.utc)
    return [
        {
            "grid_date": grid_date,
            "computed_at": timestamp,
            "run_id": run_id,
            "feature": name,
            "module": result_module,
            "value": value.value,
            "status": value.status,
            "reason": value.reason,
        }
        for name, value in computation.values.items()
        if (result_module := computation.registry[name].module) in modules
    ]


def global_rows_for_storage(
    grid_date: date,
    computation: GlobalComputation,
    modules: set[str],
    run_id: str,
    computed_at: datetime | None = None,
) -> list[dict[str, Any]]:
    timestamp = computed_at or datetime.now(timezone.utc)
    return [
        {
            "grid_date": grid_date,
            "computed_at": timestamp,
            "run_id": run_id,
            "feature": name,
            "module": module,
            "value": value.value,
            "status": value.status,
            "reason": value.reason,
        }
        for name, value in computation.values.items()
        if (module := computation.registry[name].module) in modules
    ]


def xs_rows_for_storage(
    grid_date: date,
    values: dict[str, FeatureValue],
    run_id: str,
    computed_at: datetime | None = None,
) -> list[dict[str, Any]]:
    timestamp = computed_at or datetime.now(timezone.utc)
    return [
        {
            "grid_date": grid_date,
            "computed_at": timestamp,
            "run_id": run_id,
            "feature": name,
            "module": XS_MODULE,
            "value": value.value,
            "status": value.status,
            "reason": value.reason,
        }
        for name, value in values.items()
    ]


__all__ = [
    "GLOBAL_TICKER",
    "FeatureComputation",
    "GlobalComputation",
    "global_rows_for_storage",
    "xs_rows_for_storage",
    "FeatureService",
    "quarter_rows_for_storage",
    "rows_for_storage",
]
