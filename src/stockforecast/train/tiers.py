"""Missing-data tiers of features over a chosen set of dataset rows."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from stockforecast.train.model_config import TierThresholds

CORE = "core"
FLAGGED = "flagged"
EXPERIMENTAL = "experimental"


def tier_for_share(share: float | None, thresholds: TierThresholds) -> str:
    """Map a missing share to a tier; boundaries are inclusive."""
    if share is None:
        return EXPERIMENTAL
    if share <= thresholds.core_max_missing:
        return CORE
    if share <= thresholds.flagged_max_missing:
        return FLAGGED
    return EXPERIMENTAL


def feature_tiers(
    rows: pd.DataFrame,
    features: Iterable[str] | None = None,
    thresholds: TierThresholds | None = None,
) -> dict[str, dict[str, object]]:
    """Return {feature: {"missing_share", "missing", "rows", "tier"}} over ``rows``.

    Pure function: it only counts NULLs in the given rows (nothing is filled).
    ``features`` defaults to every column of ``rows``. With no rows the missing
    share is undefined (None) and the tier is experimental.
    """
    limits = thresholds or TierThresholds()
    names = list(features) if features is not None else list(rows.columns)
    total = len(rows)
    result: dict[str, dict[str, object]] = {}
    for name in names:
        missing = int(rows[name].isna().sum()) if total else 0
        share = missing / total if total else None
        result[name] = {
            "missing_share": share,
            "missing": missing,
            "rows": total,
            "tier": tier_for_share(share, limits),
        }
    return result


__all__ = ["CORE", "EXPERIMENTAL", "FLAGGED", "feature_tiers", "tier_for_share"]
