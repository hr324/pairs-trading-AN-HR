"""
Placeholder: plug in transformers or a vendor API to score news sentiment by ticker.
Join with dates and feed into signal or position sizing (e.g., skip shorts on very positive news).
"""
from __future__ import annotations
import pandas as pd

def score_headlines(headlines: list[str]) -> pd.DataFrame:
    # TODO: real model; return df with ['headline','sentiment_score']
    return pd.DataFrame({"headline": headlines, "sentiment_score": [0.0]*len(headlines)})
