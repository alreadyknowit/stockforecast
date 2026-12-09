"""Global Fed-expectation features from SPF, SEP, and market-implied inputs.

SPF column suffix meanings are never guessed: they are read from
docs/spf_columns.md. If that document is missing, says UNVERIFIED, or does not
name the current- and next-quarter suffixes, every SPF feature is NULL with a
"skipped" reason and only the SEP features are computed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from stockforecast.features.series import SeriesView, utc_naive
from stockforecast.features.types import FeatureSpec, FeatureValue

SPF_FEATURES = (
    "spf_tbill_chg_1q",
    "spf_tbond_chg_1q",
    "spf_unemp_chg_1q",
    "spf_rgdp_growth_next_q_annualized",
    "spf_tbill_fwd_minus_spot",
    "spf_survey_age_days",
)
_SUFFIX_ROW = re.compile(r"^\|\s*`([0-9A-Za-z]+)`\s*\|(.*)$")
_HORIZON = re.compile(r"\(`t(?:\s*([+\-−])\s*(\d+))?`\)")


@dataclass(frozen=True)
class SpfMapping:
    """Verified suffixes for the survey quarter (t) and the next quarter (t+1)."""

    current_suffix: str | None
    next_suffix: str | None
    source: str
    skip_reason: str | None = None

    @property
    def usable(self) -> bool:
        return self.skip_reason is None


def read_spf_mapping(path: Path) -> SpfMapping:
    """Parse the suffix table in docs/spf_columns.md without assuming any meaning."""
    if not path.is_file():
        return SpfMapping(None, None, str(path), f"SPF skipped: {path} not found")
    text = path.read_text(encoding="utf-8")
    if "UNVERIFIED" in text.upper():
        return SpfMapping(
            None, None, str(path), f"SPF skipped: {path} marks the suffix meanings UNVERIFIED"
        )
    offsets: dict[int, str] = {}
    for line in text.splitlines():
        row = _SUFFIX_ROW.match(line.strip())
        if row is None:
            continue
        horizon = _HORIZON.search(row.group(2))
        if horizon is None:
            continue
        sign, number = horizon.group(1), horizon.group(2)
        offset = 0 if number is None else int(number) * (1 if sign == "+" else -1)
        offsets.setdefault(offset, row.group(1))
    if 0 not in offsets or 1 not in offsets:
        return SpfMapping(
            None,
            None,
            str(path),
            f"SPF skipped: {path} does not document the suffixes for quarters t and t+1",
        )
    return SpfMapping(offsets[0], offsets[1], str(path))


@dataclass
class FedInputs:
    as_of: datetime
    spf_rows: dict[str, pd.DataFrame]
    sep_rows: dict[str, pd.DataFrame]
    spf_mapping: SpfMapping


def _survey_id(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text).get("survey")
    except (ValueError, AttributeError):
        return None


@dataclass
class _Survey:
    variable: str
    survey: str | None
    deadline: date
    released: datetime
    values: dict[str, float]


def _latest_survey(variable: str, rows: pd.DataFrame, as_of: datetime) -> _Survey | None:
    """The latest visible survey (by deadline) for one SPF variable; older surveys unused."""
    if rows.empty:
        return None
    cutoff = utc_naive(as_of)
    visible = rows.loc[pd.to_datetime(rows["available_time"]) <= cutoff]
    if visible.empty:
        return None
    deadline = pd.to_datetime(visible["event_time"]).max()
    survey = visible.loc[pd.to_datetime(visible["event_time"]) == deadline]
    values = {
        str(field).split(":", 1)[-1]: float(value)
        for field, value in zip(survey["field"], survey["value_num"])
        if value is not None and not pd.isna(value)
    }
    return _Survey(
        variable=variable,
        survey=next((s for s in map(_survey_id, survey["value_text"]) if s), None),
        deadline=deadline.date(),
        released=pd.to_datetime(survey["available_time"]).max().to_pydatetime(),
        values=values,
    )


def _survey_details(survey: _Survey, as_of: datetime) -> dict[str, Any]:
    return {
        "variable": survey.variable,
        "survey": survey.survey,
        "deadline": survey.deadline.isoformat(),
        "release_available_time": survey.released.isoformat(sep=" "),
        "age_days": round((utc_naive(as_of) - survey.released).total_seconds() / 86400.0, 3),
    }


def compute_fed(
    inputs: FedInputs,
    macro_values: dict[str, FeatureValue],
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
) -> dict[str, FeatureValue]:
    config = settings["fed"]
    values: dict[str, FeatureValue] = {}
    as_of = inputs.as_of
    cutoff = utc_naive(as_of)
    mapping = inputs.spf_mapping

    # ------------------------------------------------------------------ SPF
    if not mapping.usable:
        for name in SPF_FEATURES:
            values[name] = FeatureValue.missing(str(mapping.skip_reason))
    else:
        variables = config["spf_variables"]
        surveys = {
            role: _latest_survey(code, inputs.spf_rows.get(code, pd.DataFrame()), as_of)
            for role, code in variables.items()
        }

        def forecast_pair(role: str) -> tuple[_Survey | None, FeatureValue | None]:
            code = variables[role]
            survey = surveys[role]
            if survey is None:
                return None, FeatureValue.missing(f"no visible SPF {code} survey")
            current_field = f"{code}{mapping.current_suffix}"
            next_field = f"{code}{mapping.next_suffix}"
            absent = [f for f in (current_field, next_field) if f not in survey.values]
            if absent:
                return None, FeatureValue.missing(
                    f"latest visible SPF survey {survey.survey} lacks {', '.join(absent)}",
                    **_survey_details(survey, as_of),
                )
            return survey, None

        for role, name in (
            ("tbill", "spf_tbill_chg_1q"),
            ("tbond", "spf_tbond_chg_1q"),
            ("unemp", "spf_unemp_chg_1q"),
        ):
            survey, failure = forecast_pair(role)
            if failure:
                values[name] = failure
                continue
            assert survey is not None
            code = variables[role]
            current = survey.values[f"{code}{mapping.current_suffix}"]
            following = survey.values[f"{code}{mapping.next_suffix}"]
            values[name] = FeatureValue.ok(
                following - current,
                **_survey_details(survey, as_of),
                current_quarter=current,
                next_quarter=following,
                suffixes=[mapping.current_suffix, mapping.next_suffix],
            )

        survey, failure = forecast_pair("rgdp")
        if failure:
            values["spf_rgdp_growth_next_q_annualized"] = failure
        else:
            assert survey is not None
            code = variables["rgdp"]
            current = survey.values[f"{code}{mapping.current_suffix}"]
            following = survey.values[f"{code}{mapping.next_suffix}"]
            if current <= 0 or following <= 0:
                values["spf_rgdp_growth_next_q_annualized"] = FeatureValue.missing(
                    "SPF RGDP levels must be positive"
                )
            else:
                values["spf_rgdp_growth_next_q_annualized"] = FeatureValue.ok(
                    100.0 * ((following / current) ** 4 - 1.0),
                    **_survey_details(survey, as_of),
                    current_quarter_level=current,
                    next_quarter_level=following,
                )

        survey, failure = forecast_pair("tbill")
        spot = macro_values.get("dgs3mo")
        if failure:
            values["spf_tbill_fwd_minus_spot"] = failure
        elif spot is None or spot.status != "OK" or spot.value is None:
            values["spf_tbill_fwd_minus_spot"] = FeatureValue.missing(
                f"dgs3mo missing: {spot.reason if spot else 'not computed'}"
            )
        else:
            assert survey is not None
            following = survey.values[f"{variables['tbill']}{mapping.next_suffix}"]
            values["spf_tbill_fwd_minus_spot"] = FeatureValue.ok(
                following - spot.value,
                **_survey_details(survey, as_of),
                next_quarter_forecast=following,
                dgs3mo=spot.details,
            )

        tbill = surveys["tbill"]
        if tbill is None:
            values["spf_survey_age_days"] = FeatureValue.missing(
                f"no visible SPF {variables['tbill']} survey"
            )
        else:
            details = _survey_details(tbill, as_of)
            values["spf_survey_age_days"] = FeatureValue.ok(details["age_days"], **details)

    # ------------------------------------------------------------------ SEP
    median_id = str(config["sep_median"])
    median = SeriesView(
        median_id, inputs.sep_rows.get(median_id, pd.DataFrame()), as_of, future_events=True
    )
    target = macro_values.get("fed_target_mid")
    for offset, name in ((0, "sep_ff_cur_year_minus_now"), (1, "sep_ff_next_year_minus_now")):
        year = as_of.date().year + offset
        projection = median.exact(date(year, 1, 1))
        if projection is None:
            values[name] = FeatureValue.missing(
                f"no visible {median_id} projection for {year} at as_of"
            )
        elif target is None or target.status != "OK" or target.value is None:
            values[name] = FeatureValue.missing(
                f"fed_target_mid missing: {target.reason if target else 'not computed'}"
            )
        else:
            values[name] = FeatureValue.ok(
                projection.value - target.value,
                projection_year=year,
                projection=projection.value,
                vintage_available_time=projection.available.isoformat(sep=" "),
                vintage_release_date=projection.available.date().isoformat(),
                fed_target_mid=target.value,
            )

    longrun_id = str(config["sep_median_longrun"])
    longrun = SeriesView(
        longrun_id, inputs.sep_rows.get(longrun_id, pd.DataFrame()), as_of
    ).latest()
    if longrun is None:
        values["sep_ff_longrun"] = FeatureValue.missing(f"no visible {longrun_id} observation")
    else:
        values["sep_ff_longrun"] = FeatureValue.ok(
            longrun.value,
            event_time=longrun.event.isoformat(),
            vintage_available_time=longrun.available.isoformat(sep=" "),
            vintage_release_date=longrun.available.date().isoformat(),
        )

    newest: tuple[datetime, str] | None = None
    for series_id in config["sep_age_series"]:
        rows = inputs.sep_rows.get(str(series_id), pd.DataFrame())
        if rows.empty:
            continue
        visible = pd.to_datetime(rows["available_time"])
        visible = visible.loc[visible <= cutoff]
        if visible.empty:
            continue
        candidate = (visible.max().to_pydatetime(), str(series_id))
        if newest is None or candidate[0] > newest[0]:
            newest = candidate
    if newest is None:
        values["sep_age_days"] = FeatureValue.missing("no visible SEP observation")
    else:
        values["sep_age_days"] = FeatureValue.ok(
            (cutoff - newest[0]).total_seconds() / 86400.0,
            newest_available_time=newest[0].isoformat(sep=" "),
            series=newest[1],
        )

    expected = {name for name, spec in registry.items() if spec.module == "fed"}
    if set(values) != expected:
        raise KeyError(f"fed feature mismatch: {sorted(set(values) ^ expected)}")
    return values


__all__ = ["FedInputs", "SPF_FEATURES", "SpfMapping", "compute_fed", "read_spf_mapping"]
