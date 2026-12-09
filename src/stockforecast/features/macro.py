"""Global macro features from FRED series as visible at the as-of cutoff.

Every value comes from the latest vintage of each observation known at as_of
(the as-of layer's per-observation rule), so revised series such as CPI use the
numbers the market could see then, never today's revised values. Nothing is
filled: a missing or stale input makes the feature NULL with a reason.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from stockforecast.asof import latest_known
from stockforecast.features.series import Obs, SeriesView, months_before
from stockforecast.features.types import FeatureSpec, FeatureValue
from stockforecast.store import Store

LedgerReason = Callable[[str, date], str | None]

# feature -> slow input series whose latest observation's age is emitted as <feature>_age_days
AGE_FEATURES: dict[str, str] = {
    "cpi_yoy": "CPIAUCSL",
    "core_cpi_yoy": "CPILFESL",
    "core_pce_yoy": "PCEPILFE",
    "cpi_3m_annualized": "CPIAUCSL",
    "real_10y_proxy": "CPIAUCSL",
    "unrate": "UNRATE",
    "unrate_chg_3m": "UNRATE",
    "payems_3m_avg_chg": "PAYEMS",
    "icsa_4w_avg": "ICSA",
    "icsa_yoy": "ICSA",
    "indpro_yoy": "INDPRO",
    "gdp_qoq_annualized": "GDPC1",
}


@dataclass
class MacroInputs:
    as_of: datetime
    series: dict[str, SeriesView]
    ledger_reason: LedgerReason


class _Macro:
    def __init__(self, inputs: MacroInputs, settings: dict[str, Any]) -> None:
        self.inputs = inputs
        self.config = settings["macro"]
        self.as_of_date = inputs.as_of.date()

    # ------------------------------------------------------------------ helpers
    def view(self, series_id: str) -> SeriesView:
        view = self.inputs.series.get(series_id)
        if view is None:
            raise KeyError(f"series {series_id} was not loaded for macro features")
        return view

    def max_age(self, series_id: str) -> float:
        overrides = self.config.get("max_age_days") or {}
        if series_id in overrides:
            return float(overrides[series_id])
        frequency = self.config["frequency"][series_id]
        return float(self.config["max_age_days_by_frequency"][frequency])

    def _no_data(self, series_id: str, day: date, fallback: str) -> FeatureValue:
        ledger = self.inputs.ledger_reason(series_id, day)
        reason = f"{fallback}; {ledger}" if ledger else fallback
        return FeatureValue.missing(reason, series=series_id, date=day.isoformat())

    def current(self, series_id: str) -> tuple[Obs | None, FeatureValue | None]:
        latest = self.view(series_id).latest()
        if latest is None:
            return None, self._no_data(
                series_id,
                self.as_of_date,
                f"no visible {series_id} observation on or before {self.as_of_date}",
            )
        limit = self.max_age(series_id)
        if latest.age_days > limit:
            failure = self._no_data(
                series_id,
                self.as_of_date,
                f"stale: age {latest.age_days:.1f} d > max {limit:g} d "
                f"({series_id} latest event {latest.event})",
            )
            failure.details["observation"] = latest.describe()
            return None, failure
        return latest, None

    def level(self, series_id: str) -> FeatureValue:
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        return FeatureValue.ok(latest.value, series=series_id, observations=[latest.describe()])

    def change(self, series_id: str, weeks: int, kind: str) -> FeatureValue:
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        target = latest.event - timedelta(days=7 * weeks)
        base = self.view(series_id).on_or_before(target)
        gap = int(self.config["change_base_max_gap_days"])
        if base is None or (target - base.event).days > gap:
            return self._no_data(
                series_id,
                target,
                f"no visible {series_id} observation within {gap} days on or before {target}",
            )
        details = {"series": series_id, "observations": [base.describe(), latest.describe()]}
        if kind == "diff":
            return FeatureValue.ok(latest.value - base.value, **details)
        if base.value <= 0:
            return FeatureValue.missing(f"{series_id} base value must be positive", **details)
        return FeatureValue.ok(100.0 * (latest.value / base.value - 1.0), **details)

    def period_growth(self, series_id: str, months: int, power: float) -> FeatureValue:
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        base_event = months_before(latest.event, months)
        base = self.view(series_id).exact(base_event)
        if base is None:
            return self._no_data(
                series_id, base_event, f"no visible {series_id} observation for {base_event}"
            )
        details = {"series": series_id, "observations": [base.describe(), latest.describe()]}
        if base.value <= 0 or latest.value <= 0:
            return FeatureValue.missing(f"{series_id} values must be positive", **details)
        return FeatureValue.ok(100.0 * ((latest.value / base.value) ** power - 1.0), **details)

    def month_diff(self, series_id: str, months: int) -> FeatureValue:
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        base_event = months_before(latest.event, months)
        base = self.view(series_id).exact(base_event)
        if base is None:
            return self._no_data(
                series_id, base_event, f"no visible {series_id} observation for {base_event}"
            )
        return FeatureValue.ok(
            latest.value - base.value,
            series=series_id,
            observations=[base.describe(), latest.describe()],
        )

    def pair(self, left_id: str, right_id: str, combine: Callable[[float, float], float]):
        left, failure = self.current(left_id)
        if failure:
            return failure
        right, failure = self.current(right_id)
        if failure:
            return failure
        assert left is not None and right is not None
        details = {"observations": [left.describe(), right.describe()]}
        if left.event != right.event:
            return FeatureValue.missing(
                f"latest {left_id} ({left.event}) and {right_id} ({right.event}) "
                "dates differ",
                **details,
            )
        return FeatureValue.ok(combine(left.value, right.value), **details)

    # ------------------------------------------------------------- composites
    def payems_avg_change(self) -> FeatureValue:
        series_id = "PAYEMS"
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        points: list[Obs] = []
        for months in range(4):
            event = months_before(latest.event, months)
            item = self.view(series_id).exact(event)
            if item is None:
                return self._no_data(
                    series_id, event, f"no visible {series_id} observation for {event}"
                )
            points.append(item)
        points.reverse()
        changes = [100.0 * (b.value / a.value - 1.0) for a, b in zip(points, points[1:])]
        return FeatureValue.ok(
            sum(changes) / len(changes),
            series=series_id,
            monthly_pct_changes=changes,
            observations=[item.describe() for item in points],
        )

    def icsa_average(self) -> FeatureValue:
        series_id = "ICSA"
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        points = []
        for weeks in range(4):
            event = latest.event - timedelta(days=7 * weeks)
            item = self.view(series_id).exact(event)
            if item is None:
                return self._no_data(
                    series_id, event, f"no visible {series_id} observation for week {event}"
                )
            points.append(item)
        return FeatureValue.ok(
            sum(item.value for item in points) / 4.0,
            series=series_id,
            observations=[item.describe() for item in reversed(points)],
        )

    def icsa_yoy(self) -> FeatureValue:
        series_id = "ICSA"
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        event = latest.event - timedelta(days=364)
        base = self.view(series_id).exact(event)
        if base is None:
            return self._no_data(
                series_id, event, f"no visible {series_id} observation for week {event}"
            )
        if base.value <= 0:
            return FeatureValue.missing("ICSA base value must be positive")
        return FeatureValue.ok(
            100.0 * (latest.value / base.value - 1.0),
            series=series_id,
            observations=[base.describe(), latest.describe()],
        )

    def vix_percentile(self) -> FeatureValue:
        series_id = "VIXCLS"
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        count = int(self.config["vix_percentile_observations"])
        window = self.view(series_id).last_n(count, latest.event)
        if len(window) < count:
            return FeatureValue.missing(
                f"need {count} visible {series_id} observations, have {len(window)}"
            )
        current = latest.value
        less = sum(1 for item in window if item.value < current)
        equal = sum(1 for item in window if item.value == current)
        average_rank = less + (equal + 1) / 2.0  # 1-based rank, ties averaged
        return FeatureValue.ok(
            (average_rank - 1.0) / (count - 1.0),
            series=series_id,
            window_start=window[0].event.isoformat(),
            window_end=window[-1].event.isoformat(),
            observations=[latest.describe()],
        )

    def uncertainty(self, series_id: str, ratio: bool) -> FeatureValue:
        latest, failure = self.current(series_id)
        if failure:
            return failure
        assert latest is not None
        coverage = float(self.config["uncertainty_min_coverage"])
        means = []
        windows = [int(self.config["uncertainty_short_days"])]
        if ratio:
            windows.append(int(self.config["uncertainty_long_days"]))
        details: dict[str, Any] = {"series": series_id, "latest": latest.describe()}
        for days in windows:
            start = latest.event - timedelta(days=days)
            items = self.view(series_id).window(start, latest.event)
            needed = int(coverage * days + 0.999999)
            if len(items) < needed:
                return self._no_data(
                    series_id,
                    start + timedelta(days=1),
                    f"need {needed} visible {series_id} observations in the {days}-day "
                    f"window ending {latest.event}, have {len(items)}",
                )
            mean = sum(item.value for item in items) / len(items)
            means.append(mean)
            details[f"mean_{days}d"] = mean
            details[f"count_{days}d"] = len(items)
        if not ratio:
            return FeatureValue.ok(means[0], **details)
        if means[1] <= 0:
            return FeatureValue.missing(f"{series_id} long-window mean must be positive")
        return FeatureValue.ok(means[0] / means[1], **details)


def compute_macro(
    inputs: MacroInputs,
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
) -> dict[str, FeatureValue]:
    """Compute every registered macro feature for one as_of."""
    macro = _Macro(inputs, settings)
    values: dict[str, FeatureValue] = {}
    for series_id, name in (
        ("DGS3MO", "dgs3mo"),
        ("DGS2", "dgs2"),
        ("DGS10", "dgs10"),
        ("T10Y2Y", "t10y2y"),
        ("T10Y3M", "t10y3m"),
        ("DFF", "dff"),
        ("T5YIE", "t5yie"),
        ("UNRATE", "unrate"),
        ("VIXCLS", "vix"),
        ("BAMLH0A0HYM2", "hy_spread"),
    ):
        values[name] = macro.level(series_id)
    values["fed_target_mid"] = macro.pair("DFEDTARU", "DFEDTARL", lambda u, lo: (u + lo) / 2.0)
    for series_id, prefix in (("DGS10", "dgs10"), ("DGS2", "dgs2")):
        values[f"{prefix}_chg_4w"] = macro.change(series_id, 4, "diff")
        values[f"{prefix}_chg_12w"] = macro.change(series_id, 12, "diff")
    values["mkt_rate_expect_2y_minus_3m"] = macro.pair("DGS2", "DGS3MO", lambda a, b: a - b)
    values["cpi_yoy"] = macro.period_growth("CPIAUCSL", 12, 1.0)
    values["core_cpi_yoy"] = macro.period_growth("CPILFESL", 12, 1.0)
    values["core_pce_yoy"] = macro.period_growth("PCEPILFE", 12, 1.0)
    values["cpi_3m_annualized"] = macro.period_growth("CPIAUCSL", 3, 4.0)
    dgs10, cpi = values["dgs10"], values["cpi_yoy"]
    if dgs10.status != "OK":
        values["real_10y_proxy"] = FeatureValue.missing(f"dgs10 missing: {dgs10.reason}")
    elif cpi.status != "OK":
        values["real_10y_proxy"] = FeatureValue.missing(f"cpi_yoy missing: {cpi.reason}")
    else:
        assert dgs10.value is not None and cpi.value is not None
        values["real_10y_proxy"] = FeatureValue.ok(
            dgs10.value - cpi.value, dgs10=dgs10.details, cpi_yoy=cpi.details
        )
    values["unrate_chg_3m"] = macro.month_diff("UNRATE", 3)
    values["payems_3m_avg_chg"] = macro.payems_avg_change()
    values["icsa_4w_avg"] = macro.icsa_average()
    values["icsa_yoy"] = macro.icsa_yoy()
    values["indpro_yoy"] = macro.period_growth("INDPRO", 12, 1.0)
    values["gdp_qoq_annualized"] = macro.period_growth("GDPC1", 3, 4.0)
    values["vix_chg_4w"] = macro.change("VIXCLS", 4, "diff")
    values["vix_pctile_252d"] = macro.vix_percentile()
    values["hy_spread_chg_4w"] = macro.change("BAMLH0A0HYM2", 4, "diff")
    values["dollar_chg_12w"] = macro.change("DTWEXBGS", 12, "pct")
    values["wti_chg_12w"] = macro.change("DCOILWTICO", 12, "pct")
    values["brent_chg_12w"] = macro.change("DCOILBRENTEU", 12, "pct")
    values["usepu_4w_mean"] = macro.uncertainty("USEPUINDXD", ratio=False)
    values["usepu_ratio_52w"] = macro.uncertainty("USEPUINDXD", ratio=True)
    values["wlemu_4w_mean"] = macro.uncertainty("WLEMUINDXD", ratio=False)
    values["wlemu_ratio_52w"] = macro.uncertainty("WLEMUINDXD", ratio=True)

    for feature, series_id in AGE_FEATURES.items():
        latest = macro.view(series_id).latest()
        if latest is None:
            values[f"{feature}_age_days"] = macro._no_data(
                series_id,
                macro.as_of_date,
                f"no visible {series_id} observation on or before {macro.as_of_date}",
            )
        else:
            values[f"{feature}_age_days"] = FeatureValue.ok(
                latest.age_days,
                series=series_id,
                max_age_days=macro.max_age(series_id),
                observation=latest.describe(),
            )

    expected = {name for name, spec in registry.items() if spec.module == "macro"}
    unexpected = set(values) - expected
    if unexpected:
        raise KeyError(f"macro features not in the registry: {sorted(unexpected)}")
    absent = expected - set(values)
    if absent:
        raise KeyError(f"registered macro features without a calculation: {sorted(absent)}")
    return values


MACRO_SERIES = (
    "DFF",
    "DFEDTARU",
    "DFEDTARL",
    "DGS3MO",
    "DGS2",
    "DGS10",
    "T10Y2Y",
    "T10Y3M",
    "T5YIE",
    "VIXCLS",
    "DTWEXBGS",
    "DCOILWTICO",
    "DCOILBRENTEU",
    "BAMLH0A0HYM2",
    "USEPUINDXD",
    "WLEMUINDXD",
    "CPIAUCSL",
    "CPILFESL",
    "PCEPILFE",
    "UNRATE",
    "PAYEMS",
    "ICSA",
    "INDPRO",
    "GDPC1",
)


def fred_series_titles(store: Store, series_ids: list[str]) -> dict[str, str | None]:
    """Read each series' title from its latest stored fred_meta row (no assumptions)."""
    now = datetime.now(timezone.utc)
    titles: dict[str, str | None] = {}
    for series_id in series_ids:
        rows = latest_known(store, now, "global", "fred_meta", series_id, field="meta")
        title = None
        if not rows.empty:
            try:
                title = json.loads(str(rows["value_text"].iloc[0])).get("title")
            except (ValueError, AttributeError):
                title = None
        titles[series_id] = title
    return titles


__all__ = [
    "AGE_FEATURES",
    "MACRO_SERIES",
    "MacroInputs",
    "compute_macro",
    "fred_series_titles",
]
