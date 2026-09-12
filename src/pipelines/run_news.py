from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ai.sentiment.sentiment_pipeline import score_headlines
from src.data.news_scraper import NewsScraper
from src.utils.config import load_config


def main():
    cfg = load_config()
    news = cfg["news"]
    rows = []

    with NewsScraper(headless=news["headless"], timeout=news["timeout_seconds"]) as scraper:
        for ticker in cfg["data"]["tickers"]:
            headlines = scraper.fetch_headlines(
                f"{ticker} stock company",
                limit=news["headlines_per_ticker"],
            )
            scored = score_headlines(headlines, model_name=news["model_name"])
            scored.insert(0, "ticker", ticker)
            rows.append(scored)

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    Path("data/interim").mkdir(parents=True, exist_ok=True)
    out.to_csv("data/interim/news_sentiment.csv", index=False)

    if not out.empty:
        print(out.groupby("ticker")["sentiment_score"].agg(["mean", "count"]))


if __name__ == "__main__":
    main()
