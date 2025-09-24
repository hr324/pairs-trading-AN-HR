# Pairs Trading (Correlation → Cointegration → Z-Score → Signals → Backtest)

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Screen pairs
python -m src.pipelines.run_screen

# 2) Backtest selected pairs with fixed thresholds
python -m src.pipelines.run_backtest

# 3) Optimize thresholds (grid) and evaluate OOS
python -m src.pipelines.run_optimize
```

## Configuration
Edit `configs/params.yaml` (tickers, dates, thresholds, costs, windows).

## Extend
- `src/ai/nets/pairnet.py`: plug a neural net to predict mean-reversion probability.
- `src/ai/sentiment/sentiment_pipeline.py`: add NLP for headline sentiment and gate trades.
- `src/data/news_scraper.py`: enable Selenium to pull headlines for tickers.

## Notes
- PIT respected: optimization trains on past, tests on future windows.
- Costs included: slippage (bps) per trade, optional borrow cost.
- Hedge ratio: OLS; switch to rolling β if regimes change.
