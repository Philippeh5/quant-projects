"""Event-driven backtester, long or flat.

A strategy only ever receives one finished bar at a time and answers with a target exposure between 0 and 1.
The order is filled at the NEXT bar's open, with slippage and fees: it cannot trade on a price it has already seen.

    python -m quant.engine
"""
from collections import deque, namedtuple

import numpy as np
import pandas as pd

from quant import data, report

Bar = namedtuple("Bar", "date open high low close volume")
Result = namedtuple("Result", "equity trades fees")


def run(prices, strategy, cash=10_000.0, fee=0.001, slippage=0.0005):
    units, target, pending, trades, paid = 0.0, 0.0, None, 0, 0.0
    equity = []
    for row in prices.itertuples():
        bar = Bar(*row)
        if pending is not None:  # 1. fill yesterday's decision at today's open
            total = cash + units * bar.open
            delta = pending * total / bar.open - units
            price = bar.open * (1 + slippage if delta > 0 else 1 - slippage)
            if delta > 0:  # never spend more cash than we have, fee included
                delta = min(delta, cash / (price * (1 + fee)))
            cost = abs(delta) * price * fee
            cash -= delta * price + cost
            units += delta
            paid += cost
            trades += 1
            pending = None
        equity.append(cash + units * bar.close)  # 2. mark to market
        wanted = float(np.clip(strategy.on_bar(bar), 0, 1))  # 3. decide, for tomorrow
        if wanted != target:
            target = pending = wanted
    return Result(pd.Series(equity, index=prices.index), trades, paid)


class BuyAndHold:
    def on_bar(self, bar):
        return 1.0


class SmaCross:
    """Long while the fast moving average of closes is above the slow one."""

    def __init__(self, fast=20, slow=100):
        assert 0 < fast < slow
        self.fast, self.closes = fast, deque(maxlen=slow)

    def on_bar(self, bar):
        self.closes.append(bar.close)
        if len(self.closes) < self.closes.maxlen:
            return 0.0
        window = list(self.closes)
        return float(np.mean(window[-self.fast:]) > np.mean(window))


class Momentum:
    """Long while the close is above the close `lookback` bars ago."""

    def __init__(self, lookback=60):
        self.closes = deque(maxlen=lookback + 1)

    def on_bar(self, bar):
        self.closes.append(bar.close)
        return float(len(self.closes) == self.closes.maxlen and self.closes[-1] > self.closes[0])


def max_drawdown(equity):
    """Largest fall from a previous peak, as a negative fraction."""
    values = np.asarray(equity, dtype=float)
    return float((values / np.maximum.accumulate(values) - 1).min())


def metrics(equity, periods=365):
    rets = equity.pct_change().dropna()
    years = len(rets) / periods
    return {
        "return": equity.iloc[-1] / equity.iloc[0] - 1,
        "cagr": (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1,
        "vol": rets.std() * np.sqrt(periods),
        "sharpe": rets.mean() / rets.std() * np.sqrt(periods) if rets.std() > 0 else 0.0,
        "drawdown": max_drawdown(equity),
    }


def row(name, result):
    m = metrics(result.equity)
    return (name, f"{m['return']:+.0%}", f"{m['cagr']:+.1%}", f"{m['sharpe']:.2f}", f"{m['drawdown']:.0%}", result.trades)


HEADERS = ["Strategy", "Total return", "Per year", "Sharpe", "Max drawdown", "Trades"]


def main():
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    parts = []
    for ax, symbol in zip(axes, ("BTCUSDT", "ETHUSDT")):
        p = data.prices(symbol)
        rows = []
        for name, strategy in (("Buy and hold", BuyAndHold()), ("SMA 20/100", SmaCross()), ("Momentum 60 days", Momentum())):
            res = run(p, strategy)
            rows.append(row(name, res))
            ax.plot(res.equity.index, res.equity, label=name)
        ax.set(title=symbol, yscale="log", ylabel="equity (USD, log scale)")
        ax.legend()
        parts.append(f"**{symbol}**, daily bars {p.index[0]:%Y-%m-%d} to {p.index[-1]:%Y-%m-%d}, fee 0.1% and slippage 0.05% per trade\n\n"
                     + report.table(HEADERS, rows))
    fig.autofmt_xdate()
    fig.tight_layout()
    report.RESULTS.mkdir(exist_ok=True)
    fig.savefig(report.RESULTS / "backtest_equity.png", dpi=130)
    report.write("backtest", "\n\n".join(parts) + "\n\n![Equity curves](backtest_equity.png)\n\n"
                 "These rules were not optimised here, and the sample is one long bull and bear cycle: not evidence of an edge.")


if __name__ == "__main__":
    main()
