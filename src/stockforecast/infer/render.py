"""Human-readable output of a forecast (terminal lines and markdown) and of live scoring."""

from __future__ import annotations

from typing import Any

import pandas as pd

from stockforecast.evaluate.intervals import level_tag
from stockforecast.infer.predict import Forecast, ScoreResult


def _num(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "NA"
    return f"{float(value):.{digits}f}"


def _signed(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "NA"
    return f"{float(value):+.{digits}f}"


def _pct(value: Any) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "NA"
    return f"{float(value):.0%}"


def forecast_sections(forecast: Forecast, horizon_weeks: int) -> list[tuple[str, list[str]]]:
    """(title, lines) sections of one ticker's forecast, in printing order."""
    f = forecast
    age = "NA" if f.model_age_days is None else f"{f.model_age_days:.1f} days"
    header = [
        f"Ticker: {f.ticker}   sector: {f.sector} (sector ETF {f.sector_etf})"
        + ("   [OUTSIDE THE TRAINING UNIVERSE]" if f.outside else ""),
        f"Model: {f.model_id} (age {age})",
        f"as_of: {f.as_of} (grid Friday; cutoff {f.as_of_time:%Y-%m-%d %H:%M} UTC)",
        f"Base day: {f.base_day}   base close (raw): {_num(f.base_close)}",
        f"Target week: {f.target_week_start}..{f.target_week_end} (Monday-Friday week ending "
        f"Friday as_of + {horizon_weeks} weeks)",
    ]
    header += [f"WARNING: {item}" for item in f.warnings]
    header += f.checks
    sections: list[tuple[str, list[str]]] = [("Header", header)]
    if f.status != "OK":
        sections.append(("Forecast", [f"{f.status}: {f.reason}"]))
    else:
        lines = [
            f"y_total_hat  {_signed(f.y_total_hat)}  (12-week log return of the target-week "
            "average total-return index over base day)",
            f"y_spy_hat    {_signed(f.y_spy_hat)}",
            f"y_excess_hat {_signed(f.y_excess_hat)}",
            f"price_hat    ~{_num(f.price_hat)}  (approximation: base close x exp(y_total_hat); "
            "the target is a total return, so dividends inside the horizon are not removed)",
        ]
        iv = f.intervals
        if iv.get("status") == "OK":
            lines.append(
                f"Intervals ({iv.get('method')}: {iv['n_residuals']} lagged residuals visible at "
                f"as_of, integrity scale s = {iv['s']:.3f} with k = {iv['k']:g}):"
            )
            for level in iv["levels"]:
                tag = level_tag(level)
                history = f.coverage_history.get(f"{level:g}")
                note = (
                    f"historically covered {_pct(history)}"
                    if history is not None
                    else "historical coverage unknown (no evaluation)"
                )
                lines.append(
                    f"  {level:.0%} interval: {_num(iv[f'price_lower_{tag}'])} .. "
                    f"{_num(iv[f'price_upper_{tag}'])}   (log {_signed(iv[f'lower_{tag}'])}.."
                    f"{_signed(iv[f'upper_{tag}'])}); {note}"
                )
        else:
            lines.append(f"Intervals: none ({iv.get('status')}: {iv.get('reason')})")
        sections.append(("Forecast", lines))
        lines = []
        for part, label in (("excess", "excess part (y_excess_hat)"), ("spy", "spy part "
                                                                          "(y_spy_hat)")):
            block = f.contributions.get(part)
            if not block:
                continue
            lines.append(
                f"{label}: weights fit {block['fit_grid_date']} [{block['status']}]"
            )
            for entry in block["modules"]:
                tag = " (disabled)" if entry["disabled"] else ""
                lines.append(
                    f"  {entry['module']:<22} w {entry['weight']:.3f} x pred "
                    f"{_signed(entry['prediction'])} = {_signed(entry['contribution'])}{tag}"
                )
            lines.append(f"  {'w_zero (no change)':<22} {block['w_zero']:.3f}")
        sections.append(("Contributions", lines))
    lines = [
        f"weight_coverage {_num(f.weight_coverage)}   integrity_score "
        f"{_num(f.integrity_score)} (share of core features present; core list from "
        f"{f.integrity_source})",
        "Share of features present per module: "
        + (
            ", ".join(
                f"{module} {item['present']}/{item['used']} ({_pct(item['share'])})"
                for module, item in f.module_presence.items()
            )
            or "no predictor uses features"
        ),
        f"Missing features used by the model ({len(f.missing_used)}):",
    ]
    lines += [
        f"  {item['feature']} [{item['module']}]: {item['reason']}" for item in f.missing_used
    ] or ["  none"]
    lines.append(
        f"Other registry features missing (not used by the model): {len(f.missing_other)} "
        "(listed in the .json file)"
    )
    sections.append(("Integrity", lines))
    fr = f.freshness
    sections.append(
        (
            "Data freshness (visible at as_of)",
            [
                f"latest price date: {fr.get('latest_price_date')}",
                f"latest 10-K/10-Q filing: {fr.get('latest_10k_10q')}",
                f"latest 8-K: {fr.get('latest_8k')}",
                f"latest macro observation: {fr.get('latest_macro_observation')}",
                f"news items in the last 7 days: {fr.get('news_last_7_days')}; "
                f"news_history_start: {fr.get('news_history_start')}",
            ],
        )
    )
    sections.append(("Skill", [f.disclaimer]))
    return sections


def terminal_lines(forecast: Forecast, horizon_weeks: int) -> list[str]:
    lines = [f"===== {forecast.ticker} ====="]
    for title, body in forecast_sections(forecast, horizon_weeks):
        if title != "Header":
            lines.append(f"-- {title} --")
        lines += body
    return lines


def markdown(forecast: Forecast, horizon_weeks: int) -> str:
    lines = [f"# Forecast {forecast.ticker} as of {forecast.as_of}", ""]
    for title, body in forecast_sections(forecast, horizon_weeks):
        lines += [f"## {title}", ""]
        lines += [f"- {line}" if not line.startswith("  ") else f"  - {line.strip()}"
                  for line in body]
        lines.append("")
    return "\n".join(lines)


def score_lines(result: ScoreResult) -> list[str]:
    lines: list[str] = []
    if result.scored.empty:
        lines.append("Scored predictions: none yet.")
    else:
        table = result.scored.copy()
        shown = pd.DataFrame(
            {
                "ticker": table["ticker"],
                "as_of": table["as_of"],
                "target_week": table["target_week"],
                "model": table["model_id"],
                "base": table["base_close"].map(lambda v: f"{v:.2f}"),
                "price_hat": table["price_hat"].map(lambda v: f"{v:.2f}"),
                "realized": table["realized_avg_close"].map(lambda v: f"{v:.2f}"),
                "err%": table["error_pct"].map(lambda v: f"{v:+.2f}"),
                "no_change_err%": table["no_change_error_pct"].map(lambda v: f"{v:+.2f}"),
                "in_sample": table["in_sample"].map(
                    lambda v: "NA" if v is None else ("YES" if v else "no")
                ),
                **{
                    f"in{tag}": table[f"covered_{tag}"].map(
                        lambda v: "NA" if v is None or v != v else ("yes" if v else "no")
                    )
                    for tag in ("50", "80", "90")
                },
            }
        )
        lines.append(
            "Scored predictions (realized = mean raw close over the target week's SPY trading "
            "days, every day required; err% = price_hat / realized - 1):"
        )
        lines += shown.to_string(index=False).splitlines()
        totals = result.totals
        lines.append("")
        lines.append(
            f"Totals: {totals['count']} scored; MAE {totals['mae_pct']:.2f}% (model) vs "
            f"{totals['no_change_mae_pct']:.2f}% (no-change forecast = base close)"
        )
        if totals.get("in_sample"):
            lines.append(
                f"  {totals['in_sample']} of them in-sample (the label was in the model's "
                "training data): their errors say nothing about skill"
            )
        for tag in ("50", "80", "90"):
            item = totals[f"coverage_{tag}"]
            covered = "NA" if item["covered"] is None else f"{item['covered']:.0%}"
            lines.append(
                f"  {item['nominal']:.0%} interval covered {covered} of {item['n']} "
                f"(nominal {item['nominal']:.0%}); no-change forecast: no interval"
            )
    if not result.unscorable.empty:
        lines.append("")
        lines.append("Target week passed but not scorable:")
        for row in result.unscorable.itertuples(index=False):
            lines.append(f"  {row.ticker} as_of {row.as_of} ({row.model_id}): {row.reason}")
    lines.append("")
    if result.pending.empty:
        lines.append("Pending predictions: none.")
    else:
        lines.append(f"Pending predictions ({len(result.pending)}):")
        for row in result.pending.itertuples(index=False):
            lines.append(
                f"  {row.ticker} as_of {row.as_of} target week {row.target_week} "
                f"({row.model_id}): scorable from {row.scorable_from}"
            )
    return lines


__all__ = ["forecast_sections", "markdown", "score_lines", "terminal_lines"]
