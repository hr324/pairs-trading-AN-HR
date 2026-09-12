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

## Extensions
- `PairNet`: MLP predicting whether a dislocated spread mean-reverts within a fixed horizon; its probability gates new z-score entries.
- `FinBERT`: financial headline sentiment scoring.
- `Selenium`: current Google News headline collection per ticker.

## Notes
- PIT respected: optimization trains on past, tests on future windows.
- Costs included: slippage (bps) per trade, optional borrow cost.
- Hedge ratio: OLS; switch to rolling β if regimes change.

## ML + news extensions
```bash
# Evaluate PairNet on chronological out-of-sample mean-reversion events
python -m src.pipelines.run_ml

# Current-news snapshot: Selenium -> Google News -> FinBERT sentiment
python -m src.pipelines.run_news
```

`PairNet` is trained only on observations before the chronological split, then compared with the ungated z-score strategy on the out-of-sample period. The hedge ratio is fitted on the training period, and the final `horizon_days` before the split are embargoed so training labels cannot peek into the test period.

Current Selenium headlines are deliberately **not** injected into the 2015-2023 historical backtest. A historical sentiment backtest needs timestamped point-in-time news data; using current scraped news there would be look-ahead leakage.
