from __future__ import annotations

import pandas as pd


def score_headlines(
    headlines: list[str],
    model_name: str = "ProsusAI/finbert",
) -> pd.DataFrame:
    """Score finance headlines with FinBERT on [-1, 1]."""
    if not headlines:
        return pd.DataFrame(columns=["headline", "sentiment_score"])

    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Install sentiment extras with `pip install transformers torch`."
        ) from exc

    classifier = pipeline(
        "text-classification",
        model=model_name,
        tokenizer=model_name,
        top_k=None,
    )
    raw = classifier(headlines, truncation=True)

    scores = []
    for predictions in raw:
        by_label = {p["label"].lower(): float(p["score"]) for p in predictions}
        scores.append(by_label.get("positive", 0.0) - by_label.get("negative", 0.0))

    return pd.DataFrame({"headline": headlines, "sentiment_score": scores})
