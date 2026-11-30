"""Market data: a snapshot is committed in data/, so every result can be reproduced offline.

    python -m quant.data        # refresh the snapshot from public APIs (no key needed)
"""
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
BINANCE = "https://data-api.binance.vision/api/v3/klines?symbol={s}&interval=1d&limit=1000&startTime={t}"
DERIBIT = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"


def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=30) as r:
        return json.load(r)


def fetch_prices(symbol, start="2019-01-01"):
    t = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    now, rows = int(datetime.now(timezone.utc).timestamp() * 1000), []
    while True:
        batch = _get(BINANCE.format(s=symbol, t=t))
        rows += [k for k in batch if k[6] < now]  # completed candles only
        if len(batch) < 1000:
            break
        t = batch[-1][0] + 1
    df = pd.DataFrame([k[:6] for k in rows], columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], unit="ms").dt.date
    return df


def fetch_options():
    """Deribit BTC options. Premiums are quoted in BTC; mark_iv is the exchange's own implied volatility (%)."""
    keep = ["instrument_name", "bid_price", "ask_price", "mark_price", "mark_iv", "underlying_price", "open_interest",
            "creation_timestamp"]
    return pd.DataFrame(_get(DERIBIT)["result"])[keep]


def prices(symbol="BTCUSDT"):
    return pd.read_csv(DATA / f"{symbol}.csv", parse_dates=["date"], index_col="date")


def options():
    return pd.read_csv(DATA / "deribit_btc_options.csv")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for s in ("BTCUSDT", "ETHUSDT"):
        df = fetch_prices(s)
        df.to_csv(DATA / f"{s}.csv", index=False)
        print(s, len(df), df.date.iloc[0], "->", df.date.iloc[-1])
    o = fetch_options()
    o.to_csv(DATA / "deribit_btc_options.csv", index=False)
    print("options", len(o), datetime.fromtimestamp(o.creation_timestamp.max() / 1000, timezone.utc))
