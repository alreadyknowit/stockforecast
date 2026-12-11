"""Section 1: system overview (pipeline, universe, data coverage, feature missingness)."""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from stockforecast.evaluate.visual.context import Context, Missing, fmt, pct
from stockforecast.evaluate.visual.style import (
    INK,
    INK_2,
    SEQUENTIAL,
    SERIES,
    color_of,
    label_of,
)
from stockforecast.features.types import FeatureSpec

SOURCES = (
    "Yahoo fiyatları",
    "SEC EDGAR",
    "FRED/ALFRED",
    "Philadelphia Fed SPF",
    "FOMC SEP",
    "Finnhub haberleri",
)
NEWS_SOURCE = "Finnhub haberleri"


def feature_sources(spec: FeatureSpec) -> set[str]:
    """Data sources a registry feature is computed from (its declared inputs)."""
    inputs = set(spec.inputs)
    sep = any(series.startswith("FEDTAR") for series in spec.series)
    found: set[str] = set()
    if "price_daily" in inputs:
        found.add("Yahoo fiyatları")
    if inputs & {"edgar_fact", "edgar_filing"}:
        found.add("SEC EDGAR")
    if "fred_series" in inputs:
        found.add("FOMC SEP" if sep else "FRED/ALFRED")
    if "spf_mean_level" in inputs:
        found.add("Philadelphia Fed SPF")
    if inputs & {"news_company", "news_sentiment"}:
        found.add(NEWS_SOURCE)
    return found


def source_features(ctx: Context) -> dict[str, list[str]]:
    registry = ctx.inputs.registry
    columns = set(ctx.prepared.columns)
    result: dict[str, list[str]] = {name: [] for name in SOURCES}
    for name, spec in registry.items():
        if name not in columns or spec.module == "xs":
            continue
        for source in feature_sources(spec):
            result[source].append(name)
    return result


# --------------------------------------------------------------------------- 1a


def _box(ax, x, y, w, h, text, face, edge=INK_2, size=7.5, weight="normal"):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=face, edgecolor=edge, linewidth=1.0,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, weight=weight,
            wrap=True)


def _arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, color=INK_2,
                        linewidth=1.0, shrinkA=2, shrinkB=2)
    )


def pipeline_diagram(ctx: Context):
    inputs = ctx.inputs
    module_counts = Counter(spec.module for spec in inputs.registry.values())
    manifest = inputs.manifest
    n_rows = int(manifest.get("rows", {}).get("total", len(inputs.dataset)))
    n_tickers = len(manifest.get("tickers", [])) or inputs.dataset["ticker"].nunique()
    n_weeks = int(manifest.get("grid", {}).get("weeks", len(ctx.grid)))
    groups = Counter(inputs.feature_groups.values())

    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    pale = "#eef4fc"
    # column 1: sources
    for i, source in enumerate(SOURCES):
        y = 5.6 - i * 0.95
        _box(ax, 1.0, y, 1.8, 0.7, source, "#f5f5f5")
        _arrow(ax, (1.9, y), (2.55, 3.1))
    _box(ax, 3.25, 3.1, 1.3, 2.0,
         "Depo (DuckDB)\nher gözlem:\nevent_time\n+ available_time", pale, size=7.5)
    _arrow(ax, (3.9, 3.1), (4.35, 3.1))
    _box(ax, 4.95, 3.1, 1.1, 1.3, "As-of katmanı\navailable_time\n≤ tarih", pale)
    _arrow(ax, (5.5, 3.1), (5.95, 3.1))
    shown = [m for m in ("technical", "technical_rel", "fundamental", "valuation", "events",
                         "news", "macro", "fed", "market", "xs") if module_counts.get(m)]
    lines = "\n".join(f"{m}: {module_counts[m]}" for m in shown)
    _box(ax, 6.75, 3.1, 1.5, 3.6,
         f"Özellik modülleri\n(registry)\n\n{lines}\n\ntoplam {len(inputs.registry)}", pale,
         size=7)
    _arrow(ax, (7.5, 3.1), (7.95, 3.1))
    _box(ax, 8.6, 3.1, 1.2, 1.6,
         f"Veri seti\n{n_rows:,} satır\n{n_tickers} hisse\n{n_weeks} ızgara haftası"
         .replace(",", "."), pale)
    _arrow(ax, (9.2, 3.1), (9.55, 4.6))
    group_text = "\n".join(f"{label_of(g)}: {n}" for g, n in groups.items())
    _box(ax, 10.3, 4.85, 1.45, 2.3, f"Walk-forward\nmodül tahmincileri\n\n{group_text}", pale,
         size=6.8)
    _arrow(ax, (10.3, 3.7), (10.3, 3.25))
    _box(ax, 10.3, 2.85, 1.45, 0.75, "Gecikmeli, kısıtlı\nbirleştirme (w ≥ 0)", pale, size=7)
    _arrow(ax, (10.3, 2.47), (10.3, 2.05))
    _box(ax, 10.3, 1.7, 1.45, 0.65, "Final model", "#dbe9fb", weight="bold")
    _arrow(ax, (10.3, 1.37), (10.3, 0.95))
    _box(ax, 10.3, 0.6, 1.9, 0.6, "eval  ·  predict  ·  refresh", "#f5f5f5")
    ax.set_title("Veri akışı: kaynaktan tahmine", loc="left", color=INK)
    caption = (
        f"Kutular soldan sağa veri akışını gösterir. Registry'de {len(inputs.registry)} özellik "
        f"{len(shown)} modülde; veri seti {f'{n_rows:,}'.replace(',', '.')} satır, {n_tickers} "
        f"hisse ve {n_weeks} haftalık ızgaradan oluşuyor. Her gözlem available_time ile saklanır "
        "ve modeller yalnızca o tarihte bilinebilen verileri görür."
    )
    return fig, caption


# --------------------------------------------------------------------------- 1b


def universe(ctx: Context):
    tickers = ctx.inputs.manifest.get("tickers") or []
    if not tickers:
        raise Missing("Manifestte hisse listesi yok; evren grafiği çizilemedi.")
    sectors = Counter(str(item.get("sector")) for item in tickers)
    order = sorted(sectors, key=lambda s: (-sectors[s], s))
    frame = ctx.prepared
    last = max(frame["grid_date"])
    caps = pd.Series(dtype="float64")
    if "log_market_cap" in frame:
        values = frame.loc[frame["grid_date"] == last, "log_market_cap"].dropna()
        caps = np.exp(values.astype("float64")) / 1e9
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.barh(order[::-1], [sectors[s] for s in order[::-1]], color=SERIES[0], height=0.65)
    for y, s in enumerate(order[::-1]):
        ax.text(sectors[s] + 0.2, y, str(sectors[s]), va="center", fontsize=7.5, color=INK)
    ax.set_xlabel("hisse sayısı")
    ax.set_title("Sektöre göre hisse sayısı", loc="left")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    if caps.empty:
        ax.text(0.5, 0.5, "log_market_cap bu tarihte yok", ha="center", transform=ax.transAxes)
        cap_text = "piyasa değeri verisi yok"
    else:
        bins = np.logspace(np.log10(caps.min() * 0.9), np.log10(caps.max() * 1.1), 25)
        ax.hist(caps, bins=bins, color=SERIES[0], edgecolor="white", linewidth=1.0)
        ax.set_xscale("log")
        ax.axvline(float(caps.median()), color=INK, linestyle="--", linewidth=1.0)
        ax.text(float(caps.median()), ax.get_ylim()[1] * 0.95, " medyan", fontsize=7.5)
        cap_text = (
            f"{len(caps)} hissenin medyan piyasa değeri {fmt(float(caps.median()), 1)} milyar $ "
            f"(en küçük {fmt(float(caps.min()), 3)}, en büyük {fmt(float(caps.max()), 0)})"
        )
    ax.set_xlabel("piyasa değeri (milyar $, log ölçek)")
    ax.set_ylabel("hisse sayısı")
    ax.set_title(f"Piyasa değeri dağılımı, {last}", loc="left")
    caption = (
        f"Solda evrendeki {len(tickers)} hissenin {len(sectors)} sektöre dağılımı (en büyük: "
        f"{order[0]}, {sectors[order[0]]} hisse). Sağda son ızgara tarihi {last} için "
        f"log_market_cap'ten: {cap_text}."
    )
    return fig, caption


# --------------------------------------------------------------------------- 1c


def source_coverage(ctx: Context) -> pd.DataFrame:
    frame = ctx.prepared
    rows = {}
    for source, names in source_features(ctx).items():
        if not names:
            rows[source] = pd.Series(np.nan, index=ctx.grid)
            continue
        present = frame[names].notna().any(axis=1)
        rows[source] = present.groupby(frame["grid_date"]).mean().reindex(ctx.grid)
    return pd.DataFrame(rows).T


def coverage_heatmap(ctx: Context):
    table = source_coverage(ctx)
    fig, ax = plt.subplots(figsize=(12, 3.6))
    data = np.ma.masked_invalid(table.to_numpy(dtype="float64"))
    cmap = plt.get_cmap(SEQUENTIAL).with_extremes(bad="#f0f0f0")
    image = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(table.index)), table.index)
    ticks = list(range(0, len(ctx.grid), max(1, len(ctx.grid) // 12)))
    ax.set_xticks(ticks, [str(ctx.grid[i]) for i in ticks], rotation=45, ha="right")
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01)
    bar.set_label("görünür verisi olan hisse oranı")
    news = table.loc[NEWS_SOURCE] if NEWS_SOURCE in table.index else pd.Series(dtype=float)
    started = [i for i, v in enumerate(news.to_numpy()) if v > 0] if len(news) else []
    news_text = "haber verisi hiç görünmüyor"
    if started:
        ax.axvline(started[0] - 0.5, color=INK, linestyle="--", linewidth=1.2)
        ax.text(started[0], -0.7, f"haber geçmişi başlangıcı {ctx.grid[started[0]]}",
                fontsize=7.5, color=INK)
        news_text = f"haber geçmişi {ctx.grid[started[0]]} haftasında başlıyor"
    empty = [s for s in table.index if table.loc[s].isna().all()]
    last = table.iloc[:, -1]
    caption = (
        "Her hücre, o haftada ilgili kaynaktan türetilmiş en az bir özelliği dolu olan hisselerin "
        "oranıdır (koyu = tam kapsama, gri = bu kaynaktan özellik yok). "
        f"Son hafta {ctx.grid[-1]}: "
        + ", ".join(f"{s} {pct(float(v))}" for s, v in last.items() if not pd.isna(v))
        + f"; {news_text}."
        + (f" Özelliği olmayan kaynak: {', '.join(empty)}." if empty else "")
    )
    return fig, caption


# --------------------------------------------------------------------------- 1d


def group_missingness(ctx: Context) -> pd.DataFrame:
    frame = ctx.prepared
    result = {}
    for group in dict.fromkeys(ctx.inputs.feature_groups.values()):
        names = [n for n, g in ctx.inputs.feature_groups.items() if g == group and n in frame]
        if names:
            result[group] = frame[names].isna().mean(axis=1).groupby(frame["grid_date"]).mean()
    return pd.DataFrame(result).reindex(ctx.grid)


def missingness_lines(ctx: Context):
    table = group_missingness(ctx)
    if table.empty:
        raise Missing("Veri setinde modül grubu özelliği yok; eksiklik grafiği çizilemedi.")
    tiers = ctx.config.tiers
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = pd.to_datetime(pd.Series(table.index))
    for group in table.columns:
        ax.plot(x, table[group] * 100, color=color_of(group), label=label_of(group),
                linewidth=1.6)
    for value, name in ((tiers.core_max_missing, "core"), (tiers.flagged_max_missing, "flagged")):
        ax.axhline(value * 100, color=INK_2, linestyle="--", linewidth=1.0)
        ax.text(x.iloc[0], value * 100 + 1, f"{name} sınırı %{value * 100:.0f}", fontsize=7.5,
                color=INK_2)
    ax.set_ylabel("eksik özellik değeri (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    last = table.iloc[-1]
    worst = last.idxmax()
    caption = (
        "Her çizgi bir modül grubunun o haftadaki eksik (NULL) özellik değeri payıdır; kesikli "
        f"çizgiler %{tiers.core_max_missing * 100:.0f} (core) ve "
        f"%{tiers.flagged_max_missing * 100:.0f} (flagged) katman sınırlarıdır. Son hafta en "
        f"eksik grup {label_of(worst)} ({pct(float(last[worst]))}); "
        + ", ".join(f"{label_of(g)} {pct(float(v))}" for g, v in last.items() if g != worst)
        + "."
    )
    return fig, caption


FIGURES = [
    ("system_pipeline", "1a", "Sistem şeması", pipeline_diagram),
    ("universe_composition", "1b", "Evren: sektörler ve piyasa değeri", universe),
    ("data_coverage_heatmap", "1c", "Veri kapsaması (kaynak × hafta)", coverage_heatmap),
    ("feature_missingness", "1d", "Modül bazında özellik eksikliği", missingness_lines),
]
