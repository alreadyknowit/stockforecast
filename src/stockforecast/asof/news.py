"""Point-in-time access to news observations and their derived FinBERT scores.

news_sentiment holds no visibility time. A score is only ever attached to a
news_company observation that the caller already selected by available_time,
so joining scores can never make a future item visible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from stockforecast.asof.visible import visible_observations
from stockforecast.store import Store

NEWS_DATASET = "news_company"
NEWS_FIELD_PREFIX = "headline:"


@dataclass(frozen=True)
class SentimentScore:
    p_positive: float
    p_negative: float
    p_neutral: float
    label: str

    @property
    def tone(self) -> float:
        return self.p_positive - self.p_negative


def news_items(rows: pd.DataFrame) -> pd.DataFrame:
    """Turn visible news_company rows into one row per news id (earliest availability).

    Columns: news_id, available_time (naive UTC), headline. Rows whose stored
    text is not a JSON object with a headline are dropped (never invented).
    """
    columns = ["news_id", "available_time", "headline"]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    records = []
    for field, available, text in zip(rows["field"], rows["available_time"], rows["value_text"]):
        field = str(field)
        if not field.startswith(NEWS_FIELD_PREFIX):
            continue
        try:
            payload = json.loads(text) if isinstance(text, str) else None
        except ValueError:
            payload = None
        if not isinstance(payload, dict) or not isinstance(payload.get("headline"), str):
            continue
        records.append(
            (field[len(NEWS_FIELD_PREFIX):], pd.Timestamp(available), payload["headline"])
        )
    frame = pd.DataFrame.from_records(records, columns=columns)
    if frame.empty:
        return frame
    return (
        frame.sort_values(["available_time", "news_id"], kind="mergesort")
        .drop_duplicates("news_id", keep="first")
        .reset_index(drop=True)
    )


class NewsSentimentLookup:
    """Scores for one ticker and model revision, loaded once."""

    def __init__(self, store: Store, ticker: str, model_revision: str) -> None:
        self.ticker = ticker.upper()
        self.model_revision = model_revision
        frame = store.read_news_sentiment(ticker=self.ticker, model_revision=model_revision)
        self._scores = {
            str(row.news_id): SentimentScore(
                float(row.p_positive), float(row.p_negative), float(row.p_neutral), str(row.label)
            )
            for row in frame.itertuples(index=False)
        }

    def get(self, news_id: str) -> SentimentScore | None:
        return self._scores.get(str(news_id))

    def __len__(self) -> int:
        return len(self._scores)


def news_items_to_score(
    store: Store, ticker: str, model_revision: str, as_of: datetime
) -> pd.DataFrame:
    """Visible news items for a ticker that have no score for this model revision yet."""
    rows = visible_observations(
        store, as_of, scope="ticker", dataset=NEWS_DATASET, key=ticker.upper(),
        field_prefix=NEWS_FIELD_PREFIX,
    )
    items = news_items(rows)
    if items.empty:
        return items
    scored = set(
        store.read_news_sentiment(ticker=ticker, model_revision=model_revision)["news_id"]
        .astype(str)
    )
    return items.loc[~items["news_id"].isin(scored)].reset_index(drop=True)


__all__ = [
    "NEWS_DATASET",
    "NEWS_FIELD_PREFIX",
    "NewsSentimentLookup",
    "SentimentScore",
    "news_items",
    "news_items_to_score",
]
