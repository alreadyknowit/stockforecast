"""Section 4: out-of-sample performance in the window phase.

4a, 4b and 4f read the evaluation report CSVs. 4c, 4d and 4e use the same scored
rows as `report eval` (combined predictions on window, label-OK rows); their
placebo band and confidence intervals use the evaluation statistics with the
seeds from configs/model.yaml.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stockforecast.evaluate.stats import BlockBootstrap, percentile_ci, placebo_p_value, spearman
from stockforecast.evaluate.visual.context import Context, Missing, fmt, pct
from stockforecast.evaluate.visual.style import INK, INK_2, NO_CHANGE, SERIES, color_of, label_of

TARGETS = ("y_total", "y_excess", "y_spy")


def _table(ctx: Context, name: str) -> pd.DataFrame:
    table = ctx.inputs.eval_tables.get(name)
    if table is None or table.empty:
        where = ctx.inputs.eval_dir.name if ctx.inputs.eval_dir else "yok"
        raise Missing(
            f"Değerlendirme raporunda {name}.csv yok ya da boş (rapor klasörü: {where}); "
            "önce `report eval --model latest` çalıştırılmalı."
        )
    return table


def _level(ctx: Context) -> float:
    return ctx.config.evaluate.ci_level


def _horizon(ctx: Context) -> int:
    return int(ctx.inputs.manifest.get("horizon_weeks", 12))


# --------------------------------------------------------------------------- 4a


def r2_forest(ctx: Context):
    table = _table(ctx, "accuracy")
    sizes = [max(1, int((table["target"] == t).sum())) for t in TARGETS]
    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(10, 1.0 + 0.42 * sum(sizes)),
                             gridspec_kw={"height_ratios": sizes, "hspace": 0.6})
    texts, skipped = [], []
    for ax, target in zip(axes, TARGETS, strict=True):
        rows = table.loc[table["target"] == target]
        shown = rows.loc[rows["R2_vs_zero"].notna()]
        skipped += [f"{r.model} ({target})" for r in rows.itertuples() if pd.isna(r.R2_vs_zero)]
        shown = shown.iloc[::-1]
        y = np.arange(len(shown))
        ax.axvline(0, color=NO_CHANGE, linewidth=1.6, label="değişim yok (R² = 0)")
        for i, row in enumerate(shown.itertuples()):
            color = color_of(row.model)
            ax.errorbar(row.R2_vs_zero, i,
                        xerr=[[row.R2_vs_zero - row.R2_ci_low], [row.R2_ci_high - row.R2_vs_zero]],
                        fmt="o", color=color, ecolor=color, elinewidth=1.4, capsize=3,
                        markersize=6 if row.model == "combined" else 5)
        ax.set_yticks(y, [label_of(m) for m in shown["model"]], fontsize=7.5)
        ax.set_title(target, loc="left")
        ax.set_ylim(-0.6, len(shown) - 0.4)
        ax.grid(axis="y", visible=False)
        combined = rows.loc[rows["model"] == "combined"]
        if not combined.empty:
            c = combined.iloc[0]
            texts.append(
                f"{target}: birleşik R² {fmt(c.R2_vs_zero, 3, True)} "
                f"[{fmt(c.R2_ci_low, 3, True)}, {fmt(c.R2_ci_high, 3, True)}]"
            )
    axes[-1].set_xlabel("R² sıfır tahmine göre (1 − SSE/Σy²)")
    axes[0].legend(loc="lower left", fontsize=7)
    caption = (
        f"Her nokta bir modelin R²'sidir (1 − SSE/Σy², yani sıfır tahmine göre); çizgiler "
        f"%{_level(ctx) * 100:.0f} blok-bootstrap güven aralığı, gri dikey çizgi değişim yok "
        "tahmini. Aralığı tamamen sağda olan model sıfır tahmini yener. "
        + "; ".join(texts) + "."
        + (f" Puanlanmış satırı olmayan: {', '.join(skipped)}." if skipped else "")
    )
    return fig, caption


# --------------------------------------------------------------------------- 4b


def _variant(name: str) -> str:
    if name.startswith("without "):
        return "– " + label_of(name.replace("without ", ""))
    if name == "baselines only":
        return "yalnız tabanlar"
    return name


def ablation_forest(ctx: Context):
    table = _table(ctx, "ablation")
    accuracy = ctx.inputs.eval_tables.get("accuracy")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    texts = []
    for ax, target in zip(axes, ("y_total", "y_excess"), strict=True):
        col = f"dRMSE_{target}"
        rows = table.iloc[::-1]
        ax.axvline(0, color=INK_2, linewidth=0.8, linestyle=":")
        if accuracy is not None:
            acc = accuracy.loc[accuracy["target"] == target].set_index("model")
            if {"combined", "baseline_zero"} <= set(acc.index):
                gap = float(acc.loc["baseline_zero", "RMSE"] - acc.loc["combined", "RMSE"])
                ax.axvline(gap, color=NO_CHANGE, linewidth=1.6,
                           label="değişim yok tahmininin RMSE'si")
        for i, row in enumerate(rows.itertuples()):
            value, low, high = (getattr(row, col), getattr(row, f"{col}_ci_low"),
                                getattr(row, f"{col}_ci_high"))
            if pd.isna(value):
                continue
            module = row.variant.replace("without ", "")
            color = color_of(module) if module in ctx.config.module_groups else INK
            ax.errorbar(value, i, xerr=[[value - low], [high - value]], fmt="o", color=color,
                        ecolor=color, capsize=3, elinewidth=1.4)
        ax.set_yticks(range(len(rows)), [_variant(v) for v in rows["variant"]], fontsize=7.5)
        ax.set_title(target, loc="left")
        ax.set_xlabel("RMSE değişimi (log getiri; + = modül çıkarınca kötüleşir)")
        ax.grid(axis="y", visible=False)
        hurt = [_variant(r.variant) for r in table.itertuples()
                if getattr(r, f"{col}_ci_low") > 0]
        helped = [_variant(r.variant) for r in table.itertuples()
                  if getattr(r, f"{col}_ci_high") < 0]
        texts.append(
            f"{target}: çıkarılınca hatayı anlamlı artıran "
            f"{', '.join(hurt) or 'yok'}, anlamlı azaltan {', '.join(helped) or 'yok'}"
        )
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=7.5)
    caption = (
        "Her satır bir modül çıkarılıp (– işaretli) birleşim yeniden uyumlandığında RMSE'nin "
        "değişimidir "
        f"(%{_level(ctx) * 100:.0f} güven aralığı); sağdaki gri çizgi tam modelin RMSE'sini "
        "değişim yok tahmininin RMSE'sine eşitleyecek değişimdir. " + "; ".join(texts) + "."
    )
    return fig, caption


# --------------------------------------------------------------------------- 4c


def ic_by_date(ctx: Context) -> tuple[pd.Series, list[tuple]]:
    rows = ctx.scored
    if rows.empty:
        return pd.Series(dtype="float64"), []
    values, groups = {}, []
    for day, group in rows.groupby("grid_date", sort=True):
        group = group.loc[group["y_excess_hat"].notna() & group["y_excess"].notna()]
        if len(group) < ctx.inputs.min_universe:
            continue
        pred = group["y_excess_hat"].to_numpy(dtype="float64")
        real = group["y_excess"].to_numpy(dtype="float64")
        value = spearman(pred, real)
        if not math.isnan(value):
            values[day] = value
            groups.append((day, pred, real))
    return pd.Series(values, dtype="float64"), groups


def ic_chart(ctx: Context):
    series, groups = ic_by_date(ctx)
    if series.empty:
        raise Missing(
            "IC hesaplanamadı: puanlanmış birleşik tahmin yok ya da hiçbir tarihte "
            f"en az {ctx.inputs.min_universe} hisse (xs.min_universe) yok."
        )
    window = _horizon(ctx)
    evaluate = ctx.config.evaluate
    permutations = min(evaluate.placebo_permutations, 200)
    rolling = series.rolling(window).mean()
    low, high = [], []
    for end in range(len(groups)):
        if end + 1 < window:
            low.append(np.nan)
            high.append(np.nan)
            continue
        chunk = [(p, r) for _, p, r in groups[end + 1 - window: end + 1]]
        _, _, placebo = placebo_p_value(chunk, permutations, evaluate.placebo_seed)
        low.append(float(np.quantile(placebo, 0.05)))
        high.append(float(np.quantile(placebo, 0.95)))
    x = pd.to_datetime(pd.Series(series.index))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.bar(x, series.to_numpy(), width=5, color=[SERIES[0] if v >= 0 else SERIES[1]
                                                 for v in series.to_numpy()], alpha=0.75,
           label="haftalık IC")
    ax.fill_between(x, low, high, color=NO_CHANGE, alpha=0.3, linewidth=0,
                    label=f"plasebo %5–%95 ({window} haftalık ortalama)")
    ax.plot(x, rolling.to_numpy(), color=INK, linewidth=2, label=f"{window} haftalık ortalama")
    ax.axhline(0, color=NO_CHANGE, linewidth=1.4)
    ax.set_ylabel("Spearman IC (y_excess)")
    ax.set_xlabel("ızgara tarihi")
    ax.legend(loc="upper left", ncol=3)
    above = int(np.sum(np.array(rolling) > np.array(high)))
    valid = int(np.sum(~np.isnan(np.array(high))))
    caption = (
        "Çubuklar her tarihte birleşik y_excess tahmininin hisseler arası sıra korelasyonudur "
        f"(IC); siyah çizgi {window} haftalık hareketli ortalaması, gri bant gerçekleşen "
        "getiriler hisseler arasında karıştırıldığında aynı ortalamanın %5–%95 aralığıdır "
        f"({permutations} permütasyon). {len(series)} tarihte ortalama IC "
        f"{fmt(float(series.mean()), 4, True)}, pozitif IC payı {pct(float((series > 0).mean()))}; "
        f"hareketli ortalama {valid} pencereden {above} tanesinde bandın üstünde."
    )
    return fig, caption


# --------------------------------------------------------------------------- 4d


def quintile_chart(ctx: Context):
    rows = ctx.scored
    needed = max(ctx.inputs.min_universe, 5)
    per_date = []
    for day, group in (rows.groupby("grid_date", sort=True) if not rows.empty else []):
        group = group.loc[group["y_excess_hat"].notna() & group["y_excess"].notna()]
        if len(group) < needed:
            continue
        ranks = group["y_excess_hat"].rank(method="first").to_numpy()
        quintile = np.ceil(ranks / len(group) * 5).astype(int)
        real = group["y_excess"].to_numpy(dtype="float64")
        per_date.append({"grid_date": day, **{q: float(real[quintile == q].mean())
                                              for q in range(1, 6)}})
    if not per_date:
        raise Missing(f"Hiçbir tarihte en az {needed} puanlanmış hisse yok; beşli dilim "
                      "grafiği çizilemedi.")
    table = pd.DataFrame(per_date)
    evaluate = ctx.config.evaluate
    boot = BlockBootstrap(len(table), _horizon(ctx), evaluate.bootstrap_resamples,
                          evaluate.bootstrap_seed)
    means, lows, highs = [], [], []
    for q in range(1, 6):
        values = table[q].to_numpy()
        lo, hi = percentile_ci(boot.mean(values), evaluate.ci_level)
        means.append(float(values.mean()))
        lows.append(lo)
        highs.append(hi)
    overall = float(np.mean([table[q].mean() for q in range(1, 6)]))
    spread = (table[5] - table[1]).to_numpy()
    s_lo, s_hi = percentile_ci(boot.mean(spread), evaluate.ci_level)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = ["Q1\n(en düşük)", "Q2", "Q3", "Q4", "Q5\n(en yüksek)"]
    ax.bar(labels, np.array(means) * 100, color=SERIES[0], width=0.6)
    ax.errorbar(labels, np.array(means) * 100,
                yerr=[(np.array(means) - lows) * 100, (np.array(highs) - means) * 100],
                fmt="none", ecolor=INK, capsize=4, elinewidth=1.2)
    ax.axhline(overall * 100, color=NO_CHANGE, linewidth=1.6, linestyle="--",
               label="değişim yok: sıralama yok (genel ortalama)")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_ylabel("ortalama gerçekleşen y_excess (%, log)")
    ax.set_xlabel("tahmin beşli dilimi (her tarihte)")
    ax.legend(loc="lower right", fontsize=7.5)
    caption = (
        f"{len(table)} tarihte hisseler birleşik y_excess tahminine göre beşe bölündü; çubuk her "
        "dilimin ortalama gerçekleşen fazla getirisi, hata çubukları "
        f"%{evaluate.ci_level * 100:.0f} blok-bootstrap aralığı. Tahminin bir değeri varsa "
        "çubuklar Q1'den Q5'e yükselmeli; gri çizgi sıralamanın hiç işe yaramadığı durum. "
        f"Q5−Q1 farkı {fmt(float(spread.mean()) * 100, 2, True)} puan "
        f"[{fmt(s_lo * 100, 2, True)}, {fmt(s_hi * 100, 2, True)}]."
    )
    return fig, caption


# --------------------------------------------------------------------------- 4e


def predicted_vs_realized(ctx: Context):
    rows = ctx.scored
    if rows.empty:
        raise Missing("Puanlanmış birleşik tahmin yok; tahmin–gerçekleşen grafiği çizilemedi.")
    rows = rows.loc[rows["y_total_hat"].notna() & rows["y_total"].notna()]
    x = rows["y_total_hat"].to_numpy(dtype="float64")
    y = rows["y_total"].to_numpy(dtype="float64")
    y_low, y_high = (float(v) for v in np.quantile(y, [0.005, 0.995]))
    x_low, x_high = (float(v) for v in np.quantile(x, [0.005, 0.995]))
    pad = 0.15 * (x_high - x_low) or 0.01
    x_low, x_high = x_low - pad, x_high + pad
    inside = (x >= x_low) & (x <= x_high) & (y >= y_low) & (y <= y_high)
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.hexbin(x[inside], y[inside], gridsize=(40, 30), cmap="Blues", mincnt=1,
                      bins="log", extent=(x_low, x_high, y_low, y_high))
    fig.colorbar(image, ax=ax, label="satır sayısı (log)")
    low, high = max(x_low, y_low), min(x_high, y_high)
    ax.plot([low, high], [low, high], color=INK, linewidth=1.2, label="45° (mükemmel tahmin)")
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(y_low, y_high)
    ax.axvline(0, color=NO_CHANGE, linewidth=1.6, label="değişim yok tahmini (0)")
    ax.set_xlabel("tahmin y_total (12 haftalık log getiri)")
    ax.set_ylabel("gerçekleşen y_total (log getiri)")
    ax.legend(loc="upper left", fontsize=7.5)
    corr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else math.nan
    outside = int((~inside).sum())
    caption = (
        f"Gösterilen alan iki eksende de %0,5–%99,5 dilimleri ({outside} uç satır dışarıda; "
        "eksen ölçekleri farklı). "
        f"{len(x)} puanlanmış satırda tahmin (x) ve gerçekleşen (y) 12 haftalık log getiri; renk "
        f"yoğunluğu satır sayısı. Tahmin standart sapması {fmt(float(np.std(x)), 3)}, "
        f"gerçekleşen {fmt(float(np.std(y)), 3)}"
        + (" (tahminler gerçekleşenlerin yarısından dar bir aralıkta)"
           if np.std(x) < 0.5 * np.std(y) else "")
        + f", korelasyon {fmt(corr, 3, True)}."
    )
    return fig, caption


# --------------------------------------------------------------------------- 4f


def calibration_chart(ctx: Context):
    coverage = _table(ctx, "calibration_coverage")
    pit = _table(ctx, "calibration_pit")
    k = ctx.interval_k
    if k is None:
        k = float(sorted(set(coverage["k"]))[-1])
    cov = coverage.loc[np.isclose(coverage["k"], k) & coverage["coverage"].notna()]
    hist = pit.loc[np.isclose(pit["k"], k)]
    if cov.empty or hist.empty:
        raise Missing(f"k = {k} için kalibrasyon satırı yok.")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.plot([0.4, 1.0], [0.4, 1.0], color=NO_CHANGE, linewidth=1.6, label="ideal kalibrasyon")
    ax.errorbar(cov["nominal"], cov["coverage"],
                yerr=[cov["coverage"] - cov["ci_low"], cov["ci_high"] - cov["coverage"]],
                fmt="o", color=INK, capsize=4, markersize=6, label="gerçek kapsama")
    for row in cov.itertuples():
        ax.text(row.nominal + 0.01, row.coverage - 0.03, pct(row.coverage), fontsize=7.5)
    ax.set_xlabel("nominal kapsama")
    ax.set_ylabel("gerçek kapsama (aralığa düşen pay)")
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="upper left")
    ax.set_title(f"Aralık kapsaması (k = {k:g})", loc="left")
    ax = axes[1]
    counts = hist["count"].to_numpy(dtype="float64")
    share = counts / counts.sum()
    ax.bar(range(len(share)), share * 100, color=SERIES[0], width=0.85)
    ax.axhline(100 / len(share), color=NO_CHANGE, linewidth=1.6, label="tekdüze (ideal)")
    ax.set_xticks(range(len(share)), hist["bin"], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("satır payı (%)")
    ax.set_xlabel("PIT dilimi")
    ax.legend(loc="upper center")
    ax.set_title("PIT histogramı", loc="left")
    pairs = ", ".join(f"%{r.nominal * 100:.0f}→{pct(r.coverage)}" for r in cov.itertuples())
    caption = (
        "Solda gecikmeli artık aralıklarının nominal ve gerçek kapsaması "
        f"(%{_level(ctx) * 100:.0f} güven aralığıyla): {pairs}. Noktalar gri çizginin altındaysa "
        "aralıklar fazla dar. Sağda PIT histogramı: iyi kalibre bir dağılımda çubuklar gri "
        f"çizgide düz olur; uç dilimler {pct(share[0])} ve {pct(share[-1])} "
        f"(ideal {pct(1 / len(share))}). Değişim yok tahmininin değerlendirme raporunda aralığı "
        "olmadığından buradaki gri referans ideal kalibrasyondur."
    )
    return fig, caption


FIGURES = [
    ("r2_forest", "4a", "R² sıfır tahmine göre (güven aralıklı)", r2_forest),
    ("ablation_forest", "4b", "Ablasyon: modül çıkarınca RMSE değişimi", ablation_forest),
    ("ic_by_date", "4c", "Tarih bazında bilgi katsayısı (IC)", ic_chart),
    ("quintile_returns", "4d", "Tahmin beşli dilimlerine göre gerçekleşen getiri", quintile_chart),
    ("predicted_vs_realized", "4e", "Tahmin ve gerçekleşen y_total", predicted_vs_realized),
    ("calibration", "4f", "Kalibrasyon: kapsama ve PIT", calibration_chart),
]

