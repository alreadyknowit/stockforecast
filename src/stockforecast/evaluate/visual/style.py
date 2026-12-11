"""One palette and one set of drawing defaults for every figure of the visual report."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

DPI = 150

# Categorical palette (colorblind-validated reference order; never cycled).
# Each module keeps its color in every figure.
SERIES = (
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
)
MODULE_COLORS = {
    "price": SERIES[0],
    "fundamental": SERIES[1],
    "valuation": SERIES[2],
    "events": SERIES[3],
    "news": SERIES[4],
    "baseline_ticker_mean": SERIES[5],
    "regime": SERIES[6],
    "baseline_market_mean": SERIES[7],
}
INK = "#191919"  # the combined model and all text
INK_2 = "#666666"  # secondary text, axes
GRID = "#e6e6e6"
NO_CHANGE = "#9a9a9a"  # the no-change (zero forecast) baseline, always neutral grey
SURFACE = "#ffffff"
SEQUENTIAL = "Blues"  # magnitude (heatmaps): one hue, light -> dark
COMBINED = INK

MODULE_LABELS_TR = {
    "price": "fiyat",
    "fundamental": "temel",
    "valuation": "değerleme",
    "events": "olaylar",
    "news": "haberler",
    "regime": "rejim",
    "baseline_ticker_mean": "hisse ortalaması (taban)",
    "baseline_market_mean": "piyasa ortalaması (taban)",
    "baseline_zero": "değişim yok (sıfır tahmin)",
    "combined": "birleşik model",
    "w_zero": "w_zero (sıfır tahmin ağırlığı)",
}


def color_of(module: str) -> str:
    if module in ("baseline_zero", "w_zero"):
        return NO_CHANGE
    if module == "combined":
        return COMBINED
    return MODULE_COLORS.get(module, INK_2)


def label_of(module: str) -> str:
    return MODULE_LABELS_TR.get(module, module)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2.0,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "svg.hashsalt": "stockforecast",
        }
    )


def png_bytes(fig: plt.Figure) -> bytes:
    """Render a figure to PNG bytes (no software/date metadata, so output is deterministic)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return buffer.getvalue()


def write_png(data: bytes, path: Path) -> None:
    path.write_bytes(data)


__all__ = [
    "COMBINED",
    "DPI",
    "GRID",
    "INK",
    "INK_2",
    "MODULE_COLORS",
    "NO_CHANGE",
    "SEQUENTIAL",
    "SERIES",
    "apply_style",
    "color_of",
    "label_of",
    "png_bytes",
]
