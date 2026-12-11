"""Section 5 (ticker views) and section 6 (live track record of the prediction log)."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stockforecast.evaluate.visual.context import Context, Missing, as_date, fmt, pct
from stockforecast.evaluate.visual.style import (
    INK,
    INK_2,
    NO_CHANGE,
    SEQUENTIAL,
    SERIES,
    color_of,
    label_of,
)
from stockforecast.train.combine import MARKET_MODULES, STOCK_MODULES

SCORED = ("OK", "PRIOR")
LEVELS = (("50", 6.0), ("80", 3.5), ("90", 1.5))


def _mid(week_start) -> pd.Timestamp:
    return pd.Timestamp(as_date(week_start)) + pd.Timedelta(days=2)


def latest_log_row(ctx: Context, ticker: str) -> pd.Series | None:
    from stockforecast.evaluate.visual.inputs import latest_log_rows

    model_id = ctx.inputs.model_path.name if ctx.inputs.model_path else None
    return latest_log_rows(ctx.inputs.prediction_log, model_id).get(ticker)


# --------------------------------------------------------------------------- 5a


def fan_chart(ctx: Context, ticker: str):
    data = ctx.prepared.loc[ctx.prepared["ticker"] == ticker].sort_values("grid_date")
    if data.empty:
        raise Missing(f"{ticker} veri setinde yok; yelpaze grafiği çizilemedi.")
    history = data.loc[data["base_close"].notna()]
    combined = ctx.combined
    window = set(ctx.window_dates)
    forecasts = pd.DataFrame()
    if not combined.empty:
        forecasts = combined.loc[
            (combined["ticker"] == ticker) & combined["grid_date"].isin(window)
            & combined["status"].isin(SCORED) & combined["price_hat"].notna()
        ].merge(data[["grid_date", "target_week_start", "target_days"]], on="grid_date")
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(pd.to_datetime(history["base_day"]), history["base_close"], color=INK,
            linewidth=1.4, label="haftalık kapanış (ham, baz günü)")
    texts = []
    if not forecasts.empty:
        forecasts = forecasts.sort_values("grid_date")
        x = forecasts["target_week_start"].map(_mid)
        intervals = ctx.interval_rows
        if not intervals.empty:
            band = forecasts.merge(intervals.loc[intervals["ticker"] == ticker,
                                                 ["grid_date", "lower_80", "upper_80"]],
                                   on="grid_date", how="inner")
            band = band.loc[band["lower_80"].notna()]
            if not band.empty:
                ax.fill_between(band["target_week_start"].map(_mid),
                                band["base_close"] * np.exp(band["lower_80"]),
                                band["base_close"] * np.exp(band["upper_80"]),
                                color=SERIES[0], alpha=0.2, linewidth=0,
                                label="%80 aralık (gecikmeli artıklar)")
        ax.plot(x, forecasts["price_hat"], "o", color=SERIES[0], markersize=3,
                label="walk-forward tahmin (hedef hafta ort.)")
        ax.plot(x, forecasts["base_close"], "_", color=NO_CHANGE, markersize=6,
                label="değişim yok tahmini (baz kapanış)")
        prices = ctx.inputs.prices.get(ticker)
        realized = []
        for row in forecasts.itertuples():
            days = [as_date(d) for d in (row.target_days if row.target_days is not None else [])]
            if prices is None or not days or any(d not in prices.close for d in days):
                continue
            realized.append((_mid(row.target_week_start),
                             sum(prices.close[d] for d in days) / len(days), row.price_hat,
                             row.base_close))
        if realized:
            frame = pd.DataFrame(realized, columns=["x", "real", "hat", "base"])
            ax.plot(frame["x"], frame["real"], "s", color=SERIES[1], markersize=3.5,
                    label="gerçekleşen hedef hafta ortalaması")
            mae = float(np.mean(np.abs(frame["hat"] / frame["real"] - 1)))
            mae0 = float(np.mean(np.abs(frame["base"] / frame["real"] - 1)))
            texts.append(
                f"gerçekleşeni bilinen {len(frame)} haftada ortalama mutlak hata "
                f"{pct(mae, 1)} (değişim yok {pct(mae0, 1)})"
            )
    latest = latest_log_row(ctx, ticker)
    if latest is not None and not pd.isna(latest["price_hat"]):
        x0 = _mid(latest["target_week_start"])
        for tag, width in LEVELS:
            low, high = latest[f"price_lower_{tag}"], latest[f"price_upper_{tag}"]
            if not (pd.isna(low) or pd.isna(high)):
                ax.plot([x0, x0], [low, high], color=SERIES[6], linewidth=width,
                        alpha=0.5, solid_capstyle="butt")
        ax.plot([x0], [latest["price_hat"]], "D", color=SERIES[6], markersize=6,
                label="son tahmin (%50/%80/%90)")
        texts.append(
            f"son tahmin ({latest['model_id']}, as_of {as_date(latest['as_of'])}): hedef hafta "
            f"{as_date(latest['target_week_start'])} için {fmt(float(latest['price_hat']), 2)} $, "
            f"%80 aralık {fmt(float(latest['price_lower_80']), 2)}–"
            f"{fmt(float(latest['price_upper_80']), 2)} $"
        )
    else:
        texts.append("prediction_log'da bu hisse için tahmin yok")
    ax.set_ylabel("fiyat ($)")
    ax.set_xlabel("tarih (tahminler hedef haftaya çizildi)")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.set_title(ticker, loc="left")
    caption = (
        f"Siyah çizgi {ticker} haftalık ham kapanışı; mavi noktalar pencere haftalarında örneklem "
        "dışı yapılan hedef hafta ortalama fiyat tahminleri (hedef haftaya kaydırıldı), mavi bant "
        "%80 aralık, turuncu kareler gerçekleşen ortalama, gri çizgiler değişim yok tahmini. "
        + "; ".join(texts) + "."
    )
    return fig, caption


# --------------------------------------------------------------------------- 5b


def waterfall(ctx: Context, ticker: str):
    from stockforecast.models.registry import load_model

    if ctx.inputs.model_path is None:
        raise Missing("Model klasörü verilmedi; son tahminin ayrıştırması çizilemedi.")
    latest = latest_log_row(ctx, ticker)
    frame = ctx.inputs.latest_frames.get(ticker)
    if latest is None or frame is None or frame.empty:
        raise Missing(
            f"prediction_log'da {ticker} için tahmin yok; önce `predict {ticker}` çalıştırılmalı."
        )
    day = as_date(latest["as_of"])
    model = load_model(ctx.inputs.model_path)
    result = model.predict(frame, ctx.inputs.build_id)
    row = result.loc[result["ticker"] == ticker].iloc[0]
    if pd.isna(row["price_hat"]) or pd.isna(row["base_close"]):
        raise Missing(f"{ticker} {day}: baz kapanış ya da price_hat yok (durum {row['status']}).")
    base = float(row["base_close"])
    spy = float(np.nansum([row[f"contrib_{m}"] for m in MARKET_MODULES
                           if not pd.isna(row[f"contrib_{m}"])]))
    steps = [("SPY parçası", spy, SERIES[7])]
    for module in STOCK_MODULES:
        value = row.get(f"contrib_{module}")
        if value is not None and not pd.isna(value):
            steps.append((label_of(module), float(value), color_of(module)))
    level = base
    bars = [("baz kapanış", 0.0, base, INK_2)]
    for name, contrib, color in steps:
        new = level * math.exp(contrib)
        bars.append((name, level, new, color))
        level = new
    weights = ctx.inputs.model_weights
    w_zero = [weights.get(p, {}).get("w_zero") for p in ("excess", "spy")]
    bars.append(("w_zero etkisi", level, level, NO_CHANGE))
    bars.append(("price_hat", 0.0, float(row["price_hat"]), INK))
    fig, ax = plt.subplots(figsize=(12, 4.4))
    for i, (name, start, end, color) in enumerate(bars):
        bottom, height = min(start, end), abs(end - start)
        if name in ("baz kapanış", "price_hat"):
            ax.bar(i, end, color=color, width=0.6)
            ax.text(i, end, f"{fmt(end, 2)} $", ha="center", va="bottom", fontsize=7.5)
        else:
            ax.bar(i, max(height, 1e-9), bottom=bottom, color=color, width=0.6)
            ax.text(i, max(start, end), f"{fmt(end - start, 2, True)} $", ha="center",
                    va="bottom", fontsize=7.5)
    span = [b[2] for b in bars]
    low, high = min(span), max(span)
    pad = max((high - low) * 0.6, base * 0.02)
    ax.set_ylim(low - pad, high + pad)
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("fiyat ($)")
    ax.set_title(f"{ticker}, as_of {day}", loc="left")
    ax.grid(axis="x", visible=False)
    logged = ""
    if not pd.isna(latest["price_hat"]):
        logged = (
            f" prediction_log'daki değer ({latest['model_id']}) "
            f"{fmt(float(latest['price_hat']), 2)} $."
        )
    zero_text = ", ".join(fmt(float(w), 2) for w in w_zero if w is not None) or "NA"
    caption = (
        f"Son tahmin (as_of {day}) saklı özelliklerden predict yoluyla yeniden kuruldu. "
        f"Baz kapanış {fmt(base, 2)} $'dan başlayarak final modelin her parçasının dolar katkısı "
        "sırayla eklenir (log katkılar üstel olarak çarpılır). w_zero, sıfır tahmine verilen "
        f"ağırlıktır (fazla getiri / SPY: {zero_text}); katkısı tanım gereği 0 $'dır ama diğer "
        f"modüllerin katkısını küçültür. Sonuç price_hat {fmt(float(row['price_hat']), 2)} $ "
        f"(y_total_hat {fmt(float(row['y_total_hat']), 4, True)}).{logged}"
    )
    return fig, caption


# --------------------------------------------------------------------------- 5c


def integrity_strip(ctx: Context, ticker: str):
    data = ctx.prepared.loc[ctx.prepared["ticker"] == ticker].sort_values("grid_date")
    if data.empty:
        raise Missing(f"{ticker} veri setinde yok.")
    groups = list(dict.fromkeys(ctx.inputs.feature_groups.values()))
    table = {}
    for group in groups:
        names = [n for n, g in ctx.inputs.feature_groups.items() if g == group and n in data]
        if names:
            table[group] = data[names].notna().mean(axis=1).to_numpy()
    matrix = np.array([table[g] for g in table])
    dates = list(data["grid_date"])
    fig, ax = plt.subplots(figsize=(12, 2.6))
    image = ax.imshow(matrix, aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=1,
                      interpolation="nearest")
    ax.set_yticks(range(len(table)), [label_of(g) for g in table])
    ticks = list(range(0, len(dates), max(1, len(dates) // 12)))
    ax.set_xticks(ticks, [str(dates[i]) for i in ticks], rotation=45, ha="right", fontsize=7)
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01).set_label("dolu özellik payı")
    last = {g: float(v[-1]) for g, v in table.items()}
    caption = (
        f"{ticker} için her modül grubunun o haftada dolu (NULL olmayan) özellik payı; koyu = "
        f"tamamı dolu. Son hafta {dates[-1]}: "
        + ", ".join(f"{label_of(g)} {pct(v)}" for g, v in last.items()) + "."
    )
    return fig, caption


# --------------------------------------------------------------------------- 6


def live_track_record(ctx: Context):
    live = ctx.inputs.live
    log = ctx.inputs.prediction_log
    if live is None:
        raise Missing(f"Canlı kayıt puanlanamadı: {ctx.inputs.live_note or 'prediction_log yok'}.")
    if live.scored.empty:
        pending = live.pending
        first = "yok"
        if not pending.empty:
            first = sorted(pending["scorable_from"])[0]
        raise Missing(
            f"prediction_log'da {len(log)} tahmin var, henüz hiçbiri puanlanamadı: "
            f"{len(pending)} tahmin bekliyor (hedef haftası bitmedi), "
            f"{len(live.unscorable)} tahmin puanlanamaz. İlk puanlanabilir zaman: {first}."
        )
    scored = live.scored.sort_values(["as_of", "ticker"]).reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    ax = axes[0]
    ax.scatter(scored["price_hat"], scored["realized_avg_close"], color=SERIES[0], s=18,
               label="tahmin")
    ax.scatter(scored["base_close"], scored["realized_avg_close"], color=NO_CHANGE, s=14,
               marker="x", label="değişim yok")
    low = float(min(scored[["price_hat", "realized_avg_close", "base_close"]].min()))
    high = float(max(scored[["price_hat", "realized_avg_close", "base_close"]].max()))
    ax.plot([low, high], [low, high], color=INK, linewidth=1)
    ax.set_xlabel("tahmin ($)")
    ax.set_ylabel("gerçekleşen hedef hafta ort. ($)")
    ax.legend(fontsize=7)
    ax = axes[1]
    n = np.arange(1, len(scored) + 1)
    ax.plot(n, np.cumsum(np.abs(scored["error_pct"])) / n, "-o", color=SERIES[0],
            markersize=5, label="model")
    ax.plot(n, np.cumsum(np.abs(scored["no_change_error_pct"])) / n, "-s", color=NO_CHANGE,
            markersize=5, label="değişim yok")
    ax.set_xticks(n if len(n) <= 10 else ax.get_xticks())
    ax.set_xlabel("puanlanan tahmin sayısı")
    ax.set_ylabel("kümülatif ortalama mutlak hata (%)")
    ax.legend(fontsize=7)
    ax = axes[2]
    tags = [t for t in ("50", "80", "90") if f"covered_{t}" in scored]
    rates = [float(scored[f"covered_{t}"].dropna().astype(bool).mean()) for t in tags]
    positions = np.arange(len(tags))
    ax.bar(positions, [r * 100 for r in rates], color=SERIES[0], width=0.5)
    ax.hlines([float(t) for t in tags], positions - 0.35, positions + 0.35, color=NO_CHANGE,
              linewidth=2, label="nominal")
    ax.set_xticks(positions, [f"%{t}" for t in tags])
    ax.set_ylabel("aralığa düşme oranı (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7)
    totals = live.totals
    caption = (
        f"prediction_log'dan puanlanan {len(scored)} tahmin ({totals.get('in_sample', 0)} tanesi "
        "modelin eğitim döneminde, yani örneklem içi). Ortalama mutlak hata "
        f"%{fmt(totals.get('mae_pct', math.nan), 2)}, değişim yok %"
        f"{fmt(totals.get('no_change_mae_pct', math.nan), 2)}; aralık isabet oranları "
        + ", ".join(f"%{t}: {pct(r)}" for t, r in zip(tags, rates, strict=True))
        + f". {len(live.pending)} tahmin bekliyor."
    )
    return fig, caption


__all__ = ["fan_chart", "integrity_strip", "live_track_record", "waterfall"]

