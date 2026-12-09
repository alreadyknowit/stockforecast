"""Cross-sectional ranks and sector-relative differences from same-date values only.

Input is one as_of's base feature values for every ticker. Nothing from another
date is read, so the result for a date cannot depend on any other date.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from stockforecast.features.types import XS_MODULE, FeatureSpec, FeatureValue

BaseValue = tuple[float | None, str | None]  # (value, reason when missing)


def _valid(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def compute_cross_section(
    base: dict[str, dict[str, BaseValue]],
    sectors: dict[str, str],
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
    modules: set[str] | None = None,
) -> dict[str, dict[str, FeatureValue]]:
    """Return ``{ticker: {xs_feature: FeatureValue}}`` for one as_of.

    ``base`` maps ticker -> feature -> (value or None, missing reason).
    """
    config = settings["xs"]
    min_universe = int(config["min_universe"])
    min_sector = int(config["min_sector_size"])
    result: dict[str, dict[str, FeatureValue]] = {ticker: {} for ticker in base}
    for name, spec in registry.items():
        if spec.module != XS_MODULE or spec.base_feature is None:
            continue
        base_spec = registry[spec.base_feature]
        if modules is not None and base_spec.module not in modules:
            continue
        feature = spec.base_feature
        values = {
            ticker: features[feature][0]
            for ticker, features in base.items()
            if feature in features and _valid(features[feature][0])
        }
        for ticker, features in base.items():
            own = features.get(feature)
            if own is None:
                result[ticker][name] = FeatureValue.missing(
                    f"{feature} not stored for {ticker} at this as_of"
                )
                continue
            if not _valid(own[0]):
                result[ticker][name] = FeatureValue.missing(
                    f"{feature} missing for {ticker}: {own[1] or 'no value'}"
                )
                continue
            value = float(own[0])  # type: ignore[arg-type]
            if name.startswith("xs_rank__"):
                count = len(values)
                if count < max(min_universe, 2):
                    result[ticker][name] = FeatureValue.missing(
                        f"universe too small (n={count} < min_universe={min_universe})",
                        universe_size=count,
                        tickers_without_value=len(base) - count,
                        universe_values=dict(sorted(values.items())),
                    )
                    continue
                less = sum(1 for other in values.values() if other < value)
                equal = sum(1 for other in values.values() if other == value)
                average_rank = less + (equal + 1) / 2.0
                result[ticker][name] = FeatureValue.ok(
                    (average_rank - 1.0) / (count - 1.0),
                    universe_size=count,
                    tickers_without_value=len(base) - count,
                    ticker_value=value,
                    sector=sectors.get(ticker),
                    universe_values=dict(sorted(values.items())),
                )
            else:
                sector = sectors.get(ticker)
                members = {
                    other: other_value
                    for other, other_value in values.items()
                    if sectors.get(other) == sector
                }
                if sector is None or len(members) < min_sector:
                    result[ticker][name] = FeatureValue.missing(
                        f"sector too small (n={len(members)} < min_sector_size={min_sector})"
                        f" for sector {sector}",
                        sector=sector,
                        sector_members=dict(sorted(members.items())),
                    )
                    continue
                median = statistics.median(members.values())
                result[ticker][name] = FeatureValue.ok(
                    value - median,
                    sector=sector,
                    sector_median=median,
                    sector_members=dict(sorted(members.items())),
                    ticker_value=value,
                )
    return result


__all__ = ["compute_cross_section"]
