"""Headline sentiment from NewsAPI, scored with TextBlob.

The API key is read from the NEWSAPI_KEY environment variable and is never stored in the repo.
"""

from __future__ import annotations

import os
from typing import Callable, Iterable

import pandas as pd


def original_label(score: float) -> str:
    """Labelling rule of the original SA_.ipynb: > 0 positive, == 0 neutral, < 0 negative."""
    if score > 0:
        return "positive"
    if score == 0:
        return "neutral"
    return "negative"


def label(score: float, threshold: float = 0.05) -> str:
    if score > threshold:
        return "positive"
    if score < -threshold:
        return "negative"
    return "neutral"


def textblob_score(text: str) -> float:
    from textblob import TextBlob  # optional dependency

    return float(TextBlob(text).sentiment.polarity)


def score_headlines(headlines: Iterable[str], scorer: Callable[[str], float] = textblob_score,
                    labeller: Callable[[float], str] = label) -> pd.DataFrame:
    """Score and label headlines. Pass ``labeller=original_label`` for the original notebook's rule."""
    rows = [{"title": h, "score": scorer(h)} for h in headlines if h]
    df = pd.DataFrame(rows, columns=["title", "score"])
    df["sentiment"] = df["score"].map(labeller)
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


def vader_score(text: str) -> float:
    """VADER compound score in [-1, 1]. Needs the optional ``vaderSentiment`` package."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    global _VADER
    try:
        analyzer = _VADER
    except NameError:
        analyzer = _VADER = SentimentIntensityAnalyzer()
    return float(analyzer.polarity_scores(text)["compound"])


def align_news_to_trading_days(news: pd.DataFrame, trading_days, market_close_hour: int = 16,
                               tz: str = "America/New_York") -> pd.DataFrame:
    """Assign each headline to the first trading day whose *forecast* may use it.

    ``news`` needs ``published_at`` (timezone-aware or UTC strings), ``ticker`` and ``score``.
    A headline published before the close of day d is known at the close of d, so it can be used
    to forecast day d+1 (the next trading day after d). A headline published after the close of d,
    or on a weekend/holiday, is only usable from the trading day after the next close.

    The returned frame has ``usable_for`` = the date of the return the headline may help predict,
    which keeps sentiment features on the same t-1 rule as the price features.
    """
    days = pd.DatetimeIndex(pd.to_datetime(trading_days)).normalize().sort_values().unique()
    ts = pd.to_datetime(news["published_at"], utc=True).dt.tz_convert(tz)
    local_day = ts.dt.tz_localize(None).dt.normalize()
    after_close = ts.dt.hour >= market_close_hour
    # the trading day whose close first "contains" the headline
    known_at = local_day + pd.to_timedelta(after_close.astype(int), unit="D")
    pos_known = days.searchsorted(known_at, side="left")
    pos_usable = pos_known + 1
    out = news.copy()
    valid = pos_usable < len(days)
    out["usable_for"] = pd.NaT
    out.loc[valid, "usable_for"] = days[pos_usable[valid]]
    return out


def daily_sentiment_features(aligned: pd.DataFrame) -> pd.DataFrame:
    """Aggregate aligned headlines to one row per (usable_for, ticker)."""
    g = aligned.dropna(subset=["usable_for"]).groupby(["usable_for", "ticker"])["score"]
    return g.agg(sent_mean="mean", sent_count="count", sent_min="min", sent_max="max").reset_index().rename(
        columns={"usable_for": "Date", "ticker": "Ticker"}
    )
