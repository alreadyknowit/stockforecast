"""As-of orchestration for the technical, fundamental, and valuation modules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from stockforecast.asof import AsOfPanel
from stockforecast.features.fundamental import (
    FundamentalContext,
    compute_fundamentals,
)
from stockforecast.features.registry import (
    feature_registry,
    load_feature_config,
    load_fundamentals_map,
)
from stockforecast.features.technical import compute_technical, price_frame
from stockforecast.features.types import FeatureSpec, FeatureValue
from stockforecast.features.valuation import compute_valuation
from stockforecast.store import Store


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


class FeatureService:
    """Compute features for one ticker and one point-in-time cutoff."""

    def __init__(
        self,
        store: Store,
        config_dir: Path | str | None = None,
    ) -> None:
        self.store = store
        self.settings = load_feature_config(config_dir)
        self.mapping = load_fundamentals_map(config_dir)
        self.registry = feature_registry(self.settings)
        self._panels: dict[tuple[str, str, str], AsOfPanel] = {}

    def _panel(self, scope: str, dataset: str, key: str) -> AsOfPanel:
        identity = (scope, dataset, key.upper())
        if identity not in self._panels:
            self._panels[identity] = AsOfPanel(
                self.store, scope, dataset, key.upper()
            )
        return self._panels[identity]

    def compute(
        self,
        ticker: str,
        as_of: datetime,
        sector: str,
    ) -> FeatureComputation:
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        cutoff = as_of.astimezone(timezone.utc)
        ticker = ticker.upper()
        price_panel = self._panel("ticker", "price_daily", ticker)
        visible_prices = price_panel.at(cutoff)
        price_data = price_frame(visible_prices, cutoff.date())
        spy_rows = self._panel("global", "price_daily", "SPY").at(cutoff)
        spy_data = price_frame(spy_rows, cutoff.date())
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
        return FeatureComputation(
            values={**technical, **fundamental_values, **valuation_values},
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


__all__ = [
    "FeatureComputation",
    "FeatureService",
    "quarter_rows_for_storage",
    "rows_for_storage",
]
