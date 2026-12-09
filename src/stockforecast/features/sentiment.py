"""FinBERT headline scoring into the rebuildable news_sentiment derived table.

Model loading and inference live behind ``FinbertScorer`` so default tests use a
fake scorer (no network, no torch). The only network access is the one-time
download of the pinned model revision from Hugging Face.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

import pandas as pd

from stockforecast.asof import news_items, news_items_to_score, visible_observations
from stockforecast.store import Store

LABELS = ("positive", "negative", "neutral")


class HeadlineScorer(Protocol):
    model_id: str
    model_revision: str

    def score(self, texts: list[str]) -> list[tuple[float, float, float]]:
        """Return (p_positive, p_negative, p_neutral) for every text, in order."""


class FinbertScorer:
    """ProsusAI/finbert on CPU, pinned to an exact Hugging Face commit."""

    def __init__(
        self, model_id: str, model_revision: str, batch_size: int = 64, max_length: int = 64
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:  # pragma: no cover - depends on the optional extra
            raise RuntimeError(
                "FinBERT scoring needs the optional extra: pip install -e '.[news]'"
            ) from error
        self.model_id = model_id
        self.model_revision = model_revision
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, revision=model_revision
        )
        self.model.to("cpu")
        self.model.eval()
        id2label = {
            int(key): str(value).lower() for key, value in self.model.config.id2label.items()
        }
        if set(id2label.values()) != set(LABELS):
            raise RuntimeError(f"unexpected FinBERT labels: {id2label}")
        self.index = {label: index for index, label in id2label.items()}

    def score(self, texts: list[str]) -> list[tuple[float, float, float]]:
        torch = self._torch
        results: list[tuple[float, float, float]] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                probabilities = torch.softmax(self.model(**encoded).logits, dim=-1).tolist()
                for row in probabilities:
                    results.append(tuple(float(row[self.index[label]]) for label in LABELS))
        return results


def label_for(probabilities: tuple[float, float, float]) -> str:
    return LABELS[max(range(3), key=lambda index: probabilities[index])]


@dataclass
class ScoreSummary:
    ticker: str
    model_id: str
    model_revision: str
    items_scored: int = 0
    seconds: float = 0.0
    labels: Counter = field(default_factory=Counter)
    stored_labels: Counter = field(default_factory=Counter)
    samples: list[dict[str, Any]] = field(default_factory=list)
    samples_from_this_run: bool = True


def score_news(
    store: Store,
    ticker: str,
    scorer: HeadlineScorer,
    settings: dict[str, Any],
    *,
    limit: int | None = None,
    now: datetime | None = None,
) -> ScoreSummary:
    """Score visible headlines that have no score for the configured revision yet."""
    config = settings["news"]
    model_id, revision = str(config["model_id"]), str(config["model_revision"])
    if (scorer.model_id, scorer.model_revision) != (model_id, revision):
        raise ValueError(
            f"scorer is {scorer.model_id}@{scorer.model_revision}, "
            f"config wants {model_id}@{revision}"
        )
    scored_at = now or datetime.now(timezone.utc)
    summary = ScoreSummary(ticker.upper(), model_id, revision)
    pending = news_items_to_score(store, ticker, revision, scored_at)
    if limit is not None:
        pending = pending.head(limit)
    seed = str(config["sample_seed"])
    sample_size = int(config["sample_headlines"])
    if not pending.empty:
        started = time.perf_counter()
        headlines = [str(text) for text in pending["headline"]]
        probabilities = scorer.score(headlines)
        summary.seconds = time.perf_counter() - started
        if len(probabilities) != len(headlines):
            raise RuntimeError("scorer returned a different number of results")
        rows = []
        for news_id, headline, probs in zip(pending["news_id"], headlines, probabilities):
            label = label_for(probs)
            summary.labels[label] += 1
            rows.append(
                {
                    "ticker": ticker.upper(),
                    "news_id": str(news_id),
                    "model_id": model_id,
                    "model_revision": revision,
                    "p_positive": probs[0],
                    "p_negative": probs[1],
                    "p_neutral": probs[2],
                    "label": label,
                    "scored_at": scored_at,
                    "headline": headline,
                }
            )
        summary.items_scored = store.insert_news_sentiment(rows)
        summary.samples = _sample(rows, sample_size, seed)
    stored = store.read_news_sentiment(ticker=ticker, model_revision=revision)
    summary.stored_labels = Counter(str(label) for label in stored["label"])
    if not summary.samples and not stored.empty:
        summary.samples_from_this_run = False
        picks = pd.DataFrame(_sample(stored.to_dict("records"), sample_size, seed))
        headlines = _headlines(store, ticker, set(picks["news_id"].astype(str)), scored_at)
        summary.samples = [
            {
                "news_id": str(row.news_id),
                "headline": headlines.get(str(row.news_id), "(headline not visible)"),
                "p_positive": float(row.p_positive),
                "p_negative": float(row.p_negative),
                "p_neutral": float(row.p_neutral),
                "label": str(row.label),
            }
            for row in picks.itertuples(index=False)
        ]
    return summary


def _sample(rows: list[dict[str, Any]], size: int, seed: str) -> list[dict[str, Any]]:
    """Pick a reproducible, arbitrary-looking subset for display (hash order of news_id)."""
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(f"{seed}:{row['news_id']}".encode()).hexdigest(),
    )[:size]


def _headlines(store: Store, ticker: str, ids: set[str], as_of: datetime) -> dict[str, str]:
    rows = visible_observations(
        store, as_of, scope="ticker", dataset="news_company", key=ticker.upper(),
        field_prefix="headline:",
    )
    items = news_items(rows)
    return {
        str(news_id): str(headline)
        for news_id, headline in zip(items["news_id"], items["headline"])
        if str(news_id) in ids
    }


__all__ = ["LABELS", "FinbertScorer", "HeadlineScorer", "ScoreSummary", "label_for", "score_news"]
