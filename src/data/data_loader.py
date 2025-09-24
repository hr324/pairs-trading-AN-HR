from __future__ import annotations
import pandas as pd
import yfinance as yf
from pathlib import Path

def load_prices(tickers: list[str], start: str, end: str, cache_path: str | None = None) -> pd.DataFrame:
    """Download Adj Close and (optionally) cache to data/raw/."""
    if cache_path and Path(cache_path).exists():
        return pd.read_parquet(cache_path)
    df = yf.download(tickers, start=start, end=end, auto_adjust=False)["Adj Close"]
    df = df.dropna(how="all").sort_index()
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path)
    return df

def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")
