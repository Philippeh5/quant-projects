import numpy as np
import pandas as pd

from quant import data, pairs


def series(values):
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values)))


def synthetic(mean_reverting, seed):
    rng = np.random.default_rng(seed)
    b = np.cumsum(rng.normal(0, 0.02, 3000)) + 5
    gap = np.zeros(3000)
    for t in range(1, 3000):
        gap[t] = (0.9 if mean_reverting else 1.0) * gap[t - 1] + rng.normal(0, 0.01)
    return series(np.exp(b + gap)), series(np.exp(b))


def test_profits_on_a_gap_that_really_closes_and_not_otherwise():
    good = pairs.backtest(*synthetic(True, 1), fee=0)[0]
    assert good.mean() / good.std() * np.sqrt(365) > 1
    drifting = [pairs.backtest(*synthetic(False, s), fee=0)[0] for s in range(2, 8)]
    assert abs(np.mean([r.mean() / r.std() * np.sqrt(365) for r in drifting])) < 0.7


def test_future_prices_cannot_change_past_returns():
    a, b = data.prices("ETHUSDT").close.iloc[:700], data.prices("BTCUSDT").close.iloc[:700]
    changed = a.copy()
    changed.iloc[500:] *= 2
    pd.testing.assert_series_equal(pairs.backtest(a, b)[0].iloc[:499], pairs.backtest(changed, b)[0].iloc[:499])


def test_position_rules():
    z = np.array([np.nan, 0, 2.5, 1.0, 0.2, -2.2, -4.5, -3.0, -0.1, -2.1])
    assert pairs.positions(z).tolist() == [0, 0, -1, -1, 0, 1, 0, 0, 0, 1]


def test_costs_only_reduce_returns():
    a, b = data.prices("ETHUSDT").close, data.prices("BTCUSDT").close
    assert pairs.backtest(a, b, fee=0.002)[0].sum() < pairs.backtest(a, b, fee=0)[0].sum()
