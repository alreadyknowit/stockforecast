"""Sections 2 and 3: how the model learns and what it looks at.

The example fold is refit in memory (see context.py); the illustrative tree of
figure 2d is fitted for the figure only and never saved.
"""

from __future__ import annotations

import math
from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from stockforecast.calendar_utils import grid_as_of
from stockforecast.evaluate.visual.context import Context, Missing, as_date, fmt, pct
from stockforecast.evaluate.visual.style import (
    INK,
    INK_2,
    NO_CHANGE,
    SERIES,
    color_of,
    label_of,
)
from stockforecast.train.combine import FIT_PRIOR, MARKET_MODULES, STOCK_MODULES
from stockforecast.train.target import OK
from stockforecast.train.walk_forward import _matrix

TRAIN_COLOR = SERIES[0]
GAP_COLOR = "#d9d9d9"
PREDICT_COLOR = SERIES[1]


def _need_fold(ctx: Context):
    example = ctx.example_fold
    if example is None:
        raise Missing(
            "Etiketi bilinen walk-forward tahmini yok (module_predictions boş ya da hiçbir "
            "tahminin etiketi henüz açıklanmadı); bu şekil çizilemedi."
        )
    return example


# --------------------------------------------------------------------------- 2a


def walk_forward_timeline(ctx: Context):
    example = _need_fold(ctx)
    grid = ctx.grid
    labels = ctx.prepared.groupby("grid_date")["label_available_time"].max()
    later = [d for d in example.schedule if d > example.retrain_date][:2]
    rows = [example.retrain_date, *later]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    counts = {}
    for level, retrain in enumerate(rows):
        cutoff = grid_as_of(retrain)
        following = [d for d in example.schedule if d > retrain]
        next_retrain = following[0] if following else None
        height = 0.6 if level == 0 else 0.25
        y = -level
        n = {"train": 0, "gap": 0, "predict": 0}
        for day in grid:
            if day > retrain and (next_retrain is None or day >= next_retrain):
                continue
            if day >= retrain:
                kind, color = "predict", PREDICT_COLOR
            elif labels.get(day) is not None and labels[day] <= cutoff:
                kind, color = "train", TRAIN_COLOR
            else:
                kind, color = "gap", GAP_COLOR
            n[kind] += 1
            ax.barh(y, 7, left=pd.Timestamp(day) - pd.Timedelta(days=3.5), height=height,
                    color=color, edgecolor="white", linewidth=0.3)
        counts[retrain] = n
        ax.text(pd.Timestamp(grid[0]) - pd.Timedelta(days=10), y, f"yeniden eğitim\n{retrain}",
                ha="right", va="center", fontsize=7.5 if level == 0 else 6.5, color=INK)
    main = counts[example.retrain_date]
    gap_days = [d for d in grid if d < example.retrain_date
                and not labels.get(d, pd.Timestamp.max) <= grid_as_of(example.retrain_date)]
    if gap_days:
        middle = gap_days[len(gap_days) // 2]
        ax.annotate(f"{len(gap_days)} hafta boşluk:\netiket henüz bilinmiyor",
                    xy=(pd.Timestamp(middle), 0.3), xytext=(pd.Timestamp(middle), 1.05),
                    ha="center", fontsize=7.5, arrowprops={"arrowstyle": "-", "color": INK_2})
    ax.annotate(f"eğitim: {main['train']} hafta\n(label_available_time ≤ kesim)",
                xy=(pd.Timestamp(grid[main["train"] // 2]), 0.3),
                xytext=(pd.Timestamp(grid[main["train"] // 2]), 1.05), ha="center", fontsize=7.5,
                arrowprops={"arrowstyle": "-", "color": INK_2})
    ax.annotate(f"tahmin: {main['predict']} hafta\n(bir sonraki eğitime kadar)",
                xy=(pd.Timestamp(example.retrain_date), -0.3),
                xytext=(pd.Timestamp(example.retrain_date), -2.9), ha="center", fontsize=7.5,
                arrowprops={"arrowstyle": "-", "color": INK_2})
    ax.set_ylim(-3.3, 1.6)
    ax.set_yticks([])
    ax.set_xlabel("ızgara haftası (cuma)")
    ax.legend(
        handles=[Patch(color=TRAIN_COLOR, label="eğitim satırları"),
                 Patch(color=GAP_COLOR, label="boşluk (etiket bilinmiyor)"),
                 Patch(color=PREDICT_COLOR, label="tahmin haftaları")],
        loc="lower left", ncol=3,
    )
    horizon = int(ctx.inputs.manifest.get("horizon_weeks", 12))
    caption = (
        f"Kalın şerit, etiketleri artık bilinen son yeniden eğitim tarihi {example.retrain_date} "
        f"içindir: {main['train']} haftalık eğitim, etiketi {horizon} hafta sonra açıklandığı için "
        f"dışarıda kalan {len(gap_days)} haftalık boşluk ve {main['predict']} tahmin haftası. "
        "Alttaki ince şeritler sonraki eğitimlerdir; eğitim penceresi her seferinde büyür "
        "(genişleyen pencere)."
    )
    return fig, caption


# --------------------------------------------------------------------------- 2b


def target_construction(ctx: Context):
    ticker = ctx.inputs.example_ticker
    frame = ctx.eval_frame
    rows = frame.loc[
        (frame["ticker"] == ticker) & (frame["phase"] == "window") & (frame["label_status"] == OK)
        & frame["y_total"].notna()
    ]
    if rows.empty:
        raise Missing(
            f"{ticker} için pencerede etiketi OK olan satır yok; hedef örneği çizilemedi."
        )
    prices = ctx.inputs.prices.get(ticker)
    if prices is None or not prices.tr_index:
        raise Missing(f"{ticker} için saklı toplam getiri endeksi okunamadı (fiyat yok).")
    row = rows.sort_values("grid_date").iloc[-1]
    base_day = as_date(row["base_day"])
    days = [as_date(d) for d in (row["target_days"] if row["target_days"] is not None else [])]
    if not days:
        raise Missing(f"{ticker} {row['grid_date']} satırında hedef günleri yok.")
    start, end = base_day - timedelta(days=28), days[-1] + timedelta(days=10)
    series = pd.Series({d: v for d, v in prices.tr_index.items() if start <= d <= end}).sort_index()
    base_level = prices.tr_index.get(base_day)
    target_levels = [prices.tr_index.get(d) for d in days]
    if base_level is None or any(v is None for v in target_levels):
        raise Missing(f"{ticker}: baz günü ya da hedef haftası endeks değeri saklı değil.")
    average = float(np.mean(target_levels))
    log_return = math.log(average / base_level)
    fig, ax = plt.subplots(figsize=(12, 4.4))
    x = pd.to_datetime(pd.Series(series.index))
    ax.plot(x, series.to_numpy(), color=SERIES[0], linewidth=1.6, label="toplam getiri endeksi")
    ax.axvspan(pd.Timestamp(days[0]) - pd.Timedelta(hours=12),
               pd.Timestamp(days[-1]) + pd.Timedelta(hours=12), color=SERIES[1], alpha=0.15,
               label="hedef hafta")
    ax.plot([pd.Timestamp(days[0]), pd.Timestamp(days[-1])], [average, average], color=SERIES[1],
            linewidth=2.5, label="hedef hafta ortalaması")
    ax.scatter([pd.Timestamp(base_day)], [base_level], color=INK, zorder=5, s=36,
               label="baz günü değeri")
    ax.annotate("", xy=(pd.Timestamp(days[0]), average),
                xytext=(pd.Timestamp(base_day), base_level),
                arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 1.4})
    middle = pd.Timestamp(base_day) + (pd.Timestamp(days[0]) - pd.Timestamp(base_day)) / 2
    ax.text(middle, (average + base_level) / 2,
            f"y_total = ln(ortalama / baz) = {fmt(log_return, 4, signed=True)}",
            ha="center", va="bottom", fontsize=8.5, color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    ax.set_ylabel("toplam getiri endeksi (temettü dahil, birimsiz)")
    ax.set_xlabel("işlem günü")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title(f"{ticker}, ızgara tarihi {row['grid_date']}", loc="left")
    caption = (
        f"{ticker} için etiketi bilinen son pencere satırı ({row['grid_date']}): baz günü "
        f"{base_day} endeks değeri {fmt(base_level, 4)}, hedef hafta {days[0]}–{days[-1]} "
        f"ortalaması {fmt(average, 4)}. Hedef, bu ikisinin log oranıdır: "
        f"{fmt(log_return, 4, signed=True)} (veri setindeki y_total "
        f"{fmt(float(row['y_total']), 4, signed=True)})."
    )
    return fig, caption


# --------------------------------------------------------------------------- 2c


def learning_curves(ctx: Context):
    example = _need_fold(ctx)
    target = ctx.config.walk_forward.stock_target
    oos = ctx.oos_rows()
    modules = [m for m in ctx.stock_modules
               if ctx.fold(m) is not None and ctx.fold(m).model is not None]
    skipped = [m for m in ctx.stock_modules if m not in modules]
    if not modules:
        raise Missing("Bu katmanda eğitilmiş hisse modülü yok; öğrenme eğrisi çizilemedi.")
    fig, axes = plt.subplots(1, len(modules), figsize=(3.0 * len(modules), 3.6), squeeze=False,
                             sharey=True)
    notes = []
    for ax, module in zip(axes[0], modules, strict=True):
        fold = ctx.fold(module)
        ax.set_title(label_of(module), loc="left", color=color_of(module))
        y_train = fold.train.rows[target].to_numpy(dtype="float64")
        train_rmse = [math.sqrt(np.mean((y_train - p) ** 2))
                      for p in fold.model.staged_predict(_matrix(fold.train.rows, fold.used))]
        iterations = np.arange(1, len(train_rmse) + 1)
        ax.plot(iterations, train_rmse, color=color_of(module), linestyle="--", linewidth=1.4,
                label="eğitim hatası")
        if not oos.empty:
            y_oos = oos[target].to_numpy(dtype="float64")
            oos_rmse = [math.sqrt(np.mean((y_oos - p) ** 2))
                        for p in fold.model.staged_predict(_matrix(oos, fold.used))]
            zero = math.sqrt(np.mean(y_oos**2))
            ax.plot(iterations, oos_rmse, color=color_of(module), linewidth=1.8,
                    label="örneklem dışı hata")
            ax.axhline(zero, color=NO_CHANGE, linewidth=1.4, label="değişim yok (sıfır tahmin)")
            best = int(np.argmin(oos_rmse)) + 1
            notes.append(
                f"{label_of(module)}: örneklem dışı RMSE {fmt(oos_rmse[-1], 4)} "
                f"(değişim yok {fmt(zero, 4)}, en iyi iterasyon {best})"
            )
        ax.set_xlabel("boosting iterasyonu")
    axes[0][0].set_ylabel("RMSE (log getiri)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
    caption = (
        f"{example.retrain_date} katmanı: kesikli çizgi eğitim hatası, düz çizgi bu katmanın "
        f"tahmin ettiği ve etiketi bilinen {len(oos)} satırdaki hata, gri çizgi sıfır tahminin "
        "hatası. Düz çizgi grinin altına inmiyorsa ek ağaçlar örneklem dışında yardımcı olmuyor. "
        + "; ".join(notes) + "."
        + (f" Bu katmanda eğitilmeyen modül: {', '.join(label_of(m) for m in skipped)} "
           "(tüm özellikleri deneysel katmanda)." if skipped else "")
    )
    return fig, caption


# --------------------------------------------------------------------------- 2d


def tree_explainer(ctx: Context):
    from sklearn.tree import DecisionTreeRegressor, plot_tree

    example = _need_fold(ctx)
    fold = ctx.fold("price")
    if fold is None or fold.model is None:
        raise Missing("Fiyat modülü bu katmanda eğitilmedi; örnek ağaç çizilemedi.")
    top = [name for name, _, _ in ctx.importances("price")[:2]]
    target = ctx.config.walk_forward.stock_target
    predictor = ctx.config.predictor
    leaf = max(predictor.min_samples_leaf_floor,
               int(math.ceil(predictor.min_samples_leaf_share * fold.train.n_rows)))
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=leaf,
                                 random_state=predictor.random_state)
    tree.fit(_matrix(fold.train.rows, top), fold.train.rows[target].to_numpy(dtype="float64"))
    fig = plt.figure(figsize=(12, 5.2))
    ax = fig.add_axes([0.0, 0.0, 0.7, 1.0])
    plot_tree(tree, feature_names=top, filled=False, rounded=True, impurity=False,
              precision=4, fontsize=8, ax=ax)
    params = (
        "Gerçek tahminci (configs/model.yaml):\n"
        "HistGradientBoostingRegressor\n"
        f"loss: {predictor.loss}\nmax_depth: {predictor.max_depth}\n"
        f"learning_rate: {predictor.learning_rate}\nmax_iter: {predictor.max_iter}\n"
        f"min_samples_leaf: max({predictor.min_samples_leaf_floor}, "
        f"⌈{predictor.min_samples_leaf_share} × satır⌉)\n"
        f"  = {leaf} bu katmanda\n"
        f"l2_regularization: {predictor.l2_regularization}\n"
        f"early_stopping: {predictor.early_stopping}\n"
        f"random_state: {predictor.random_state}"
    )
    fig.text(0.72, 0.5, params, fontsize=8.5, va="center", family="DejaVu Sans Mono",
             bbox={"facecolor": "#f5f5f5", "edgecolor": INK_2, "boxstyle": "round,pad=0.6"})
    caption = (
        "Model bunun gibi birçok ağacın toplamıdır: her ağaç önceki ağaçların hatasını "
        f"küçük bir adımla (learning_rate {predictor.learning_rate}) düzeltir; gerçek modelde "
        f"{predictor.max_iter} ağaç, her biri en fazla {predictor.max_depth} derinlikte. Bu "
        f"gösterim ağacı yalnızca şekil için {example.retrain_date} katmanının "
        f"{fold.train.n_rows} eğitim satırında fiyat modülünün en önemli iki özelliğiyle "
        f"({', '.join(top)}) kuruldu ve kaydedilmedi; yapraklardaki value, o yaprağın ortalama "
        "y_excess tahminidir."
    )
    return fig, caption


# --------------------------------------------------------------------------- 2e


def combination_weights(ctx: Context):
    weights = ctx.inputs.combine_weights
    if weights.empty:
        raise Missing("combine_weights tablosu boş; önce `train combine` çalıştırılmalı.")
    weights = weights.assign(fit_grid_date=weights["fit_grid_date"].map(as_date))
    disabled = list(ctx.config.combine.disabled_modules)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
    texts = []
    for ax, part, modules in ((axes[0], "excess", STOCK_MODULES), (axes[1], "spy", MARKET_MODULES)):
        rows = weights.loc[weights["part"] == part]
        if rows.empty:
            ax.text(0.5, 0.5, "bu parça için ağırlık yok", ha="center", transform=ax.transAxes)
            continue
        table = rows.pivot_table(index="fit_grid_date", columns="module", values="weight",
                                 aggfunc="first")
        w_zero = rows.groupby("fit_grid_date")["w_zero"].first()
        status = rows.groupby("fit_grid_date")["status"].first()
        dates = list(table.index)
        edges = [pd.Timestamp(d) for d in dates]
        step = edges[-1] - edges[-2] if len(edges) > 1 else pd.Timedelta(weeks=4)
        edges.append(edges[-1] + step)
        bottom = np.zeros(len(dates))
        names = [m for m in modules if m in table.columns] + ["w_zero"]
        for name in names:
            values = (w_zero if name == "w_zero" else table[name]).to_numpy(dtype="float64")
            values = np.where(np.isnan(values), 0.0, values)
            ax.stairs(bottom + values, edges, baseline=bottom, fill=True, color=color_of(name),
                      label=label_of(name), edgecolor="white", linewidth=0.4)
            bottom = bottom + values
        for i, d in enumerate(dates):
            if status[d] == FIT_PRIOR:
                ax.fill_between([edges[i], edges[i + 1]], 0, 1, facecolor="none", hatch="///",
                                edgecolor=INK, linewidth=0)
        ax.set_ylim(0, 1)
        ax.set_ylabel("ağırlık (toplam = 1)")
        title = "Fazla getiri parçası (y_excess)" if part == "excess" else "SPY parçası (y_spy)"
        ax.set_title(title, loc="left")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
        last = dates[-1]
        top = max((m for m in names if m != "w_zero"),
                  key=lambda m: float(table.loc[last, m]) if m in table else 0.0)
        prior_share = float((status == FIT_PRIOR).mean())
        texts.append(
            f"{part} parçasında son uyum {last}: en büyük ağırlık {label_of(top)} "
            f"{fmt(float(table.loc[last, top]), 2)}, w_zero {fmt(float(w_zero[last]), 2)}; "
            f"uyumların {pct(prior_share)}'ı PRIOR"
        )
    axes[1].set_xlabel("ağırlık uyum tarihi (bir sonraki uyuma kadar geçerli)")
    caption = (
        "Yığılmış alanlar her yeniden uyumda modüllere verilen ağırlıkları gösterir; gri dilim "
        "w_zero yani sıfır (değişim yok) tahminine kalan ağırlıktır, taralı dönemler veri "
        "yetersizliğinde ön dağılıma (PRIOR) dönülen uyumlardır. "
        + "; ".join(texts) + ". "
        + (f"Devre dışı modüller (ağırlık 0, uyumlanmaz): "
           f"{', '.join(label_of(m) for m in disabled)}."
           if disabled else "Devre dışı modül yok.")
    )
    return fig, caption


# --------------------------------------------------------------------------- 3a


def permutation_importances(ctx: Context):
    example = _need_fold(ctx)
    top_n = 15
    modules = [m for m in ctx.stock_modules if ctx.fold(m) is not None
               and ctx.fold(m).model is not None]
    if not modules:
        raise Missing("Bu katmanda eğitilmiş hisse modülü yok; önem grafiği çizilemedi.")
    ranked = {m: ctx.importances(m)[:top_n] for m in modules}
    largest = max((abs(v) + s for items in ranked.values() for _, v, s in items), default=1e-9)
    from matplotlib.ticker import MaxNLocator

    columns = 2 if len(modules) > 1 else 1
    lines = math.ceil(len(modules) / columns)
    fig, axes = plt.subplots(lines, columns, figsize=(12, 4.6 * lines), squeeze=False)
    fig.subplots_adjust(wspace=0.75, hspace=0.35)
    for ax in axes.flat[len(modules):]:
        ax.axis("off")
    for ax, module in zip(axes.flat, modules):
        items = ranked[module][::-1]
        ax.barh([n for n, _, _ in items], [v for _, v, _ in items],
                xerr=[s for _, _, s in items], color=color_of(module), height=0.6,
                error_kw={"elinewidth": 0.8, "ecolor": INK_2})
        ax.set_xlim(min(0.0, -0.1 * largest), largest * 1.1)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
        ax.axvline(0, color=NO_CHANGE, linewidth=1.0)
        ax.set_title(label_of(module), loc="left", color=color_of(module))
        ax.set_xlabel("MSE artışı (log getiri²)")
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", visible=False)
    leaders = ", ".join(f"{label_of(m)}: {ranked[m][0][0]}" for m in modules if ranked[m])
    excluded = [m for m in ctx.stock_modules if m not in modules]
    caption = (
        f"Her çubuk, {example.retrain_date} katmanının eğitim satırlarında o özelliğin "
        f"değerleri karıştırıldığında hatanın (MSE) ne kadar arttığıdır ("
        f"{ctx.config.explain.permutation_repeats} tekrar, hata çubuğu standart sapma); x ekseni "
        f"tüm modüllerde aynıdır. En önemli özellik: {leaders}."
        + (f" Bu katmanda eğitilmeyen modül: {', '.join(label_of(m) for m in excluded)}."
           if excluded else "")
    )
    return fig, caption


# --------------------------------------------------------------------------- 3b


def partial_dependence_plots(ctx: Context):
    from sklearn.inspection import partial_dependence

    example = _need_fold(ctx)
    modules = [m for m in ("price", "fundamental", "valuation")
               if ctx.fold(m) is not None and ctx.fold(m).model is not None]
    if not modules:
        raise Missing("Fiyat, temel ve değerleme modülleri bu katmanda eğitilmedi.")
    fig = plt.figure(figsize=(12, 3.3 * len(modules)))
    outer = fig.add_gridspec(len(modules), 3, hspace=0.75, wspace=0.3)
    texts = []
    for r, module in enumerate(modules):
        fold = ctx.fold(module)
        X = _matrix(fold.train.rows, fold.used)
        top = [name for name, _, _ in ctx.importances(module)[:3]]
        for c, name in enumerate(top):
            j = fold.used.index(name)
            cell = outer[r, c].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
            ax = fig.add_subplot(cell[0])
            strip = fig.add_subplot(cell[1], sharex=ax)
            result = partial_dependence(fold.model, X, [j], grid_resolution=40, kind="average")
            grid = result["grid_values"][0]
            curve = result["average"][0]
            ax.plot(grid, curve, color=color_of(module), linewidth=1.8)
            ax.axhline(0, color=NO_CHANGE, linewidth=1.0)
            ax.set_title(f"{label_of(module)}: {name}", loc="left", fontsize=8.5)
            ax.set_ylabel("tahmin y_excess (log)", fontsize=7)
            ax.tick_params(labelbottom=False, labelsize=7)
            values = X[:, j]
            values = values[~np.isnan(values)]
            low, high = float(grid[0]), float(grid[-1])
            inside = values[(values >= low) & (values <= high)]
            strip.hist(inside, bins=40, color=color_of(module), alpha=0.6)
            strip.set_yticks([])
            strip.tick_params(labelsize=7)
            strip.set_xlabel(f"{name} (özellik değeri)", fontsize=7)
            strip.grid(False)
            texts.append(
                f"{name}: {fmt(float(curve.min()), 3, True)}…{fmt(float(curve.max()), 3, True)}"
            )
    caption = (
        f"Her eğri, {example.retrain_date} katmanında diğer özellikler sabitken bir özelliğin "
        "değiştirilmesinin modelin y_excess tahminini ortalamada nasıl değiştirdiğini gösterir "
        "(gri çizgi = sıfır tahmin); alttaki şerit özelliğin eğitim verisindeki dağılımıdır "
        "(%5–%95 aralığı). Tahmin aralıkları: " + "; ".join(texts) + "."
    )
    return fig, caption


FIGURES_LEARNING = [
    ("walk_forward_timeline", "2a", "Walk-forward zaman çizelgesi", walk_forward_timeline),
    ("target_construction", "2b", "Hedef nasıl kuruluyor (örnek satır)", target_construction),
    ("learning_curves", "2c", "Öğrenme eğrileri (son puanlanabilir katman)", learning_curves),
    ("tree_explainer", "2d", "Algoritma: gradyan artırmalı ağaçlar", tree_explainer),
    ("combination_weights", "2e", "Birleştirme ağırlıkları zaman içinde", combination_weights),
]
FIGURES_FEATURES = [
    ("permutation_importance", "3a", "Permütasyon önemleri (ilk 15)", permutation_importances),
    ("partial_dependence", "3b", "Kısmi bağımlılık (ilk 3 özellik)", partial_dependence_plots),
]

