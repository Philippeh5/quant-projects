import numpy as np
import pandas as pd
import pytest

from quant import data, engine, robustness


def bars(opens, closes):
    idx = pd.date_range("2020-01-01", periods=len(opens))
    return pd.DataFrame({"open": opens, "high": np.maximum(opens, closes), "low": np.minimum(opens, closes),
                         "close": closes, "volume": 1.0}, index=idx)


def test_buy_and_hold_matches_hand_calculation():
    p = bars([100.0, 110.0, 120.0], [105.0, 115.0, 130.0])
    res = engine.run(p, engine.BuyAndHold(), cash=1000, fee=0.001, slippage=0.002)
    fill = 110 * 1.002  # decided on day 1, filled at the open of day 2
    units = 1000 / (fill * 1.001)
    assert res.equity.tolist() == pytest.approx([1000, units * 115, units * 130])
    assert res.trades == 1 and res.fees == pytest.approx(units * fill * 0.001)


def test_peeking_at_the_current_bar_does_not_pay():
    """On a random walk, a rule reacting to the bar that just closed must earn nothing. Filling it at that same
    bar's open (the look-ahead bug) would print money."""
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 5000)))
    opens = np.concatenate([[100], closes[:-1]])
    p = bars(opens, closes)

    class Cheater:
        def on_bar(self, bar):
            return float(bar.close > bar.open)

    honest = engine.metrics(engine.run(p, Cheater(), fee=0, slippage=0).equity)["sharpe"]
    with_bug = np.where(closes > opens, closes / opens - 1, 0)
    assert abs(honest) < 0.8
    assert with_bug.mean() / with_bug.std() * np.sqrt(365) > 5


def test_future_prices_cannot_change_past_equity():
    p = data.prices("BTCUSDT").iloc[:600]
    changed = p.copy()
    changed.iloc[400:, :4] *= 3
    a, b = (engine.run(x, engine.SmaCross()).equity for x in (p, changed))
    pd.testing.assert_series_equal(a.iloc[:400], b.iloc[:400])


def test_fees_only_reduce_returns():
    p = data.prices("BTCUSDT")
    free = engine.run(p, engine.Momentum(), fee=0, slippage=0).equity.iloc[-1]
    paid = engine.run(p, engine.Momentum()).equity.iloc[-1]
    assert paid < free


def test_max_drawdown_by_hand():
    assert engine.max_drawdown([100, 120, 90, 130, 65, 80]) == pytest.approx(-0.5)


def test_perturbed_bars_stay_valid_and_zero_noise_changes_nothing():
    p = data.prices("ETHUSDT")
    shaken = robustness.perturb(p, 0.25, np.random.default_rng(0))
    assert (shaken.high >= shaken[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (shaken.low <= shaken[["open", "close"]].min(axis=1) + 1e-9).all()
    pd.testing.assert_frame_equal(robustness.perturb(p, 0.0, np.random.default_rng(0)), p, check_dtype=False)


def test_in_sample_pick_never_sees_later_data():
    p = data.prices("BTCUSDT")
    changed = p.copy()
    changed.loc[robustness.SPLIT:, ["open", "high", "low", "close"]] *= np.linspace(1, 0.2, len(p.loc[robustness.SPLIT:]))[:, None]
    a, b = robustness.study(p, n=2), robustness.study(changed, n=2)
    assert a["best"] == b["best"] and a["in_sample"] == b["in_sample"]


def test_expected_max_sharpe_matches_simulation():
    draws = np.random.default_rng(5).normal(0, 0.1, (20000, 40)).max(axis=1)
    assert robustness.expected_max_sharpe(40, 0.01) == pytest.approx(draws.mean(), rel=0.04)


def test_deflated_sharpe_separates_luck_from_skill():
    rng = np.random.default_rng(6)
    noise = rng.normal(0, 0.01, (40, 1500))
    sharpes = noise.mean(axis=1) / noise.std(axis=1, ddof=1)
    lucky, _ = robustness.deflated_sharpe(noise[np.argmax(sharpes)], sharpes)
    skilled, _ = robustness.deflated_sharpe(noise[0] + 0.002, sharpes)
    assert lucky < 0.9 and skilled > 0.99
