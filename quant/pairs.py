"""Pairs trading between two assets: trade the gap when it is unusually wide, bet on it closing.

The hedge ratio and the gap's usual size come from past days only; a position decided at a day's close earns from the
next day on.

    python -m quant.pairs
"""
import numpy as np
import pandas as pd

from quant import data, engine, report

SPLIT = "2024-01-01"


def zscores(a, b, window):
    """Hedge ratio (least squares on log prices) and z-score of today's gap, both estimated on the previous `window` days."""
    x, y = np.log(b), np.log(a)
    beta, z = np.full(len(a), np.nan), np.full(len(a), np.nan)
    for t in range(window, len(a)):
        past_x, past_y = x[t - window:t], y[t - window:t]
        slope, level = np.polyfit(past_x, past_y, 1)
        gap = past_y - slope * past_x - level
        beta[t] = slope
        z[t] = (y[t] - slope * x[t] - level) / gap.std(ddof=2)
    return beta, z


def positions(z, entry=2.0, exit=0.5, stop=4.0):
    """+1 long the gap, -1 short, 0 out. A trade is cut if the gap keeps widening, and waits to re-enter."""
    state, blocked, out = 0, False, []
    for value in z:
        if np.isnan(value):
            state = 0
        else:
            if blocked and abs(value) < exit:
                blocked = False
            if state == 0 and not blocked and entry < abs(value) < stop:
                state = -1 if value > 0 else 1
            elif state and abs(value) >= stop:
                state, blocked = 0, True
            elif state and (abs(value) < exit or np.sign(value) == state):
                state = 0
        out.append(state)
    return np.array(out)


def backtest(prices_a, prices_b, window=90, fee=0.001, **rules):
    """Daily returns of the strategy, half of the capital on each side at most."""
    a, b = prices_a.to_numpy(), prices_b.to_numpy()
    beta, z = zscores(a, b, window)
    state = positions(z, **rules)
    scale = 1 / (1 + np.abs(np.nan_to_num(beta)))  # gross exposure stays at 1
    weight_a, weight_b = state * scale, -state * scale * np.nan_to_num(beta)
    ret_a, ret_b = np.diff(a) / a[:-1], np.diff(b) / b[:-1]
    held_a, held_b = weight_a[:-1], weight_b[:-1]  # decided yesterday
    traded = np.abs(np.diff(weight_a, prepend=0))[:-1] + np.abs(np.diff(weight_b, prepend=0))[:-1]
    returns = held_a * ret_a + held_b * ret_b - fee * traded
    entries = int(((state[1:] != 0) & (state[1:] != state[:-1])).sum())
    return pd.Series(returns, index=prices_a.index[1:]), entries, z


def main():
    import matplotlib.pyplot as plt

    a, b = data.prices("ETHUSDT").close, data.prices("BTCUSDT").close
    rows, curves = [], {}
    for window in (60, 90, 180):
        for entry in (1.5, 2.0, 2.5):
            returns, _, _ = backtest(a, b, window=window, entry=entry)
            cells = [window, entry]
            for part in (returns.loc[:SPLIT].iloc[:-1], returns.loc[SPLIT:]):
                equity = (1 + part).cumprod()
                m = engine.metrics(equity)
                cells += [f"{m['cagr']:+.1%}", f"{m['sharpe']:.2f}", f"{m['drawdown']:.0%}"]
            rows.append(cells)
            if entry == 2.0:
                curves[window] = (1 + returns).cumprod()
    z = backtest(a, b)[2]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(a.index, z)
    for level in (2, -2):
        axes[0].axhline(level, color="grey", linestyle=":")
    axes[0].set(title="ETH against BTC: z-score of the gap (90 days)")
    for window, curve in curves.items():
        axes[1].plot(curve.index, curve, label=f"{window} days")
    axes[1].axvline(pd.Timestamp(SPLIT), color="black", linestyle="--")
    axes[1].set(title="Equity, entry at 2 standard deviations, costs included")
    axes[1].legend()
    fig.tight_layout()
    report.RESULTS.mkdir(exist_ok=True)
    fig.savefig(report.RESULTS / "pairs.png", dpi=130)
    headers = ["Window (days)", "Entry (z)", "Before 2024: per year", "Sharpe", "Max drawdown", "Since 2024: per year", "Sharpe ", "Max drawdown "]
    report.write("pairs", f"""
ETH against BTC, daily closes, exit below 0.5 standard deviation, stop at 4, cost 0.1% per side. All {len(rows)} settings are shown, none picked.

{report.table(headers, rows)}

![Pairs](pairs.png)

Funding and borrowing costs of the short side are not counted, so real results would be lower. No cointegration test is run:
two crypto assets moving together is an assumption here, not a finding.
""")


if __name__ == "__main__":
    main()
