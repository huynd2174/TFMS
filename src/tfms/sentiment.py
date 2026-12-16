"""Headline sentiment from NewsAPI, scored with TextBlob.

The API key is read from the NEWSAPI_KEY environment variable and is never stored in the repo.
"""

from __future__ import annotations

import os
from typing import Callable, Iterable

import pandas as pd


def label(score: float, threshold: float = 0.05) -> str:
    if score > threshold:
        return "positive"
    if score < -threshold:
        return "negative"
    return "neutral"


def textblob_score(text: str) -> float:
    from textblob import TextBlob  # optional dependency

    return float(TextBlob(text).sentiment.polarity)


def score_headlines(headlines: Iterable[str], scorer: Callable[[str], float] = textblob_score) -> pd.DataFrame:
    rows = [{"title": h, "score": scorer(h)} for h in headlines if h]
    df = pd.DataFrame(rows, columns=["title", "score"])
    df["sentiment"] = df["score"].map(label)
    return df


def fetch_headlines(query: str, api_key: str | None = None, page_size: int = 100) -> list[str]:
    from newsapi import NewsApiClient  # optional dependency

    key = api_key or os.environ.get("NEWSAPI_KEY")
    if not key:
        raise RuntimeError("Set the NEWSAPI_KEY environment variable (see .env.example)")
    resp = NewsApiClient(api_key=key).get_everything(
        q=query, language="en", sort_by="relevancy", page_size=page_size
    )
    return [a["title"] for a in resp.get("articles", []) if a.get("title")]
