from __future__ import annotations
import itertools as it
import pandas as pd
from tqdm import tqdm
from src.utils.config import load_config
from src.utils.logging_conf import setup_logging
from src.data.data_loader import load_prices, to_returns
from src.models.cointegration import engle_granger

def main():
    setup_logging()
    cfg = load_config()

    tickers = cfg["data"]["tickers"]
    prices = load_prices(tickers, cfg["data"]["start"], cfg["data"]["end"], cache_path="data/raw/prices.parquet")
    rets = to_returns(prices)

    corr_th = cfg["screen"]["corr_threshold"]
    coint_th = cfg["screen"]["coint_pvalue_threshold"]

    pairs = []
    for a, b in tqdm(list(it.combinations(tickers, 2))):
        r = rets[[a, b]].dropna()
        if r.empty: 
            continue
        corr = r[a].corr(r[b])
        if corr < corr_th: 
            continue
        sub = prices[[a, b]].dropna()
        res = engle_granger(sub[a], sub[b])
        if res["coint_pvalue"] < coint_th:
            pairs.append({"x": a, "y": b, "corr": corr, "beta": res["beta"], "coint_p": res["coint_pvalue"]})

    out = pd.DataFrame(pairs).sort_values("coint_p")
    out.to_csv("data/interim/selected_pairs.csv", index=False)
    print(out.head(20))

if __name__ == "__main__":
    main()
