"""Build the visual report: one PNG per figure and a self-contained index.html.

index.html embeds every PNG as base64, uses inline CSS, has no JavaScript and no
external URL, so it opens offline. A figure whose input is missing is not drawn;
a Turkish note takes its place in the page.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from stockforecast.evaluate.visual import learning, performance, system, tickers
from stockforecast.evaluate.visual.context import Context, FigureResult, Missing
from stockforecast.evaluate.visual.inputs import VisualInputs
from stockforecast.evaluate.visual.style import apply_style, png_bytes

SECTIONS = (
    ("1", "Sistem genel bakışı"),
    ("2", "Model nasıl öğreniyor"),
    ("3", "Model neye bakıyor"),
    ("4", "Ne kadar iyi çalışıyor (pencere dönemi, örneklem dışı)"),
    ("5", "Hisse görünümleri"),
    ("6", "Canlı performans kaydı"),
)


@dataclass
class Spec:
    key: str
    section: str
    title: str
    draw: Callable[[Context], tuple]


def figure_specs(ticker_list: list[str]) -> list[Spec]:
    specs: list[Spec] = []
    for group in (system.FIGURES, learning.FIGURES_LEARNING, learning.FIGURES_FEATURES,
                  performance.FIGURES):
        specs += [Spec(key, code, title, draw) for key, code, title, draw in group]
    for ticker in ticker_list:
        for key, code, title, draw in (
            ("fan_chart", "5a", "Yelpaze grafiği", tickers.fan_chart),
            ("waterfall", "5b", "Son tahminin ayrıştırması", tickers.waterfall),
            ("integrity_strip", "5c", "Veri bütünlüğü şeridi", tickers.integrity_strip),
        ):
            specs.append(Spec(f"{key}_{ticker}", code, f"{ticker}: {title}",
                              lambda ctx, d=draw, t=ticker: d(ctx, t)))
    specs.append(Spec("live_track_record", "6", "Canlı tahmin kaydı",
                      tickers.live_track_record))
    return specs


def render_figures(inputs: VisualInputs, ticker_list: list[str],
                   progress: Callable[[str], None] | None = None) -> list[FigureResult]:
    apply_style()
    ctx = Context(inputs)
    results: list[FigureResult] = []
    for spec in figure_specs(ticker_list):
        if progress:
            progress(f"  {spec.section} {spec.key}")
        result = FigureResult(spec.key, spec.section, spec.title)
        try:
            fig, caption = spec.draw(ctx)
        except Missing as missing:
            result.note = str(missing)
        else:
            fig.suptitle("")
            result.caption = caption
            result.png = png_bytes(fig)
        results.append(result)
    return results


def _b64(data: bytes) -> str:
    """Base64 text broken where it would spell 'http' (data URLs ignore whitespace)."""
    text = base64.b64encode(data).decode("ascii")
    return text.replace("http", "ht\ntp")


CSS = """
body{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;color:#191919;
background:#f9f9f9;margin:0;line-height:1.5}
main{max-width:1180px;margin:0 auto;padding:24px 32px 64px;background:#ffffff}
h1{font-size:26px;margin:8px 0 4px}h2{font-size:20px;margin:40px 0 8px;border-bottom:1px solid
#e6e6e6;padding-bottom:4px}h3{font-size:15px;margin:28px 0 6px}
.meta{color:#666666;font-size:13px}nav{background:#f5f5f5;padding:12px 20px;margin:16px 0}
nav ol{margin:0;padding-left:20px}nav li{margin:2px 0}a{color:#1b64be;text-decoration:none}
figure{margin:8px 0 20px}figure img{max-width:100%;height:auto;border:1px solid #eeeeee}
figcaption{font-size:14px;color:#333333;margin-top:6px}
.note{background:#fff7e6;border-left:4px solid #f2a600;padding:10px 14px;font-size:14px}
.file{color:#666666;font-size:12px}
"""


def render_html(results: list[FigureResult], header: list[str], created_at: datetime) -> str:
    by_section: dict[str, list[FigureResult]] = {code: [] for code, _ in SECTIONS}
    for result in results:
        by_section[result.section[0]].append(result)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="tr"><head><meta charset="utf-8">',
        "<title>Hisse tahmin sistemi: görsel rapor</title>",
        f"<style>{CSS}</style></head><body><main>",
        "<h1>Hisse tahmin sistemi: görsel rapor</h1>",
        f'<p class="meta">Oluşturulma: {created_at:%Y-%m-%d %H:%M} UTC<br>'
        + "<br>".join(html.escape(line) for line in header) + "</p>",
        "<nav><strong>İçindekiler</strong><ol>",
    ]
    for code, name in SECTIONS:
        parts.append(f'<li><a href="#bolum-{code}">{code}. {html.escape(name)}</a><ol>')
        for result in by_section[code]:
            parts.append(
                f'<li><a href="#{result.key}">{result.section} {html.escape(result.title)}</a>'
                + (" (çizilmedi)" if result.png is None else "") + "</li>"
            )
        parts.append("</ol></li>")
    parts.append("</ol></nav>")
    for code, name in SECTIONS:
        parts.append(f'<h2 id="bolum-{code}">{code}. {html.escape(name)}</h2>')
        for result in by_section[code]:
            parts.append(
                f'<h3 id="{result.key}">{result.section} {html.escape(result.title)}</h3>'
            )
            if result.png is None:
                parts.append(f'<p class="note">{html.escape(result.note or "")}</p>')
                continue
            parts.append(
                "<figure>"
                f'<img alt="{html.escape(result.title)}" src="data:image/png;base64,'
                f'{_b64(result.png)}">'
                f"<figcaption>{html.escape(result.caption)}</figcaption>"
                f'<div class="file">{result.key}.png</div></figure>'
            )
    parts.append("</main></body></html>")
    return "\n".join(parts) + "\n"


def write_report(results: list[FigureResult], folder: Path, header: list[str],
                 created_at: datetime) -> list[str]:
    """Write the PNGs and index.html into a new folder; return the PNG file names."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    written = []
    for result in results:
        if result.png is not None:
            name = f"{result.key}.png"
            (folder / name).write_bytes(result.png)
            written.append(name)
    (folder / "index.html").write_text(render_html(results, header, created_at),
                                       encoding="utf-8")
    return written


__all__ = ["figure_specs", "render_figures", "render_html", "write_report"]
