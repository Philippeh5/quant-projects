import numpy as np
import pytest

from quant import data, options


def test_textbook_value():  # Hull's classic example
    assert options.bs_price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.76, abs=0.005)
    assert options.bs_price(42, 40, 0.5, 0.10, 0.20, "put") == pytest.approx(0.81, abs=0.005)


def test_put_call_parity():
    c, p = (options.bs_price(100, 90, 0.7, 0.03, 0.4, k) for k in ("call", "put"))
    assert c - p == pytest.approx(100 - 90 * np.exp(-0.03 * 0.7), abs=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_monte_carlo_within_its_error(seed):
    price, se = options.mc_price(100, 110, 1, 0.05, 0.3, "call", seed=seed)
    assert abs(price - options.bs_price(100, 110, 1, 0.05, 0.3, "call")) < 4 * se


@pytest.mark.parametrize("vol", [0.15, 0.6, 1.8])
def test_implied_vol_round_trip(vol):
    price = options.bs_price(60000, 70000, 0.25, 0.0, vol, "call")
    assert options.implied_vol(price, 60000, 70000, 0.25, 0.0, "call") == pytest.approx(vol, abs=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_control_variate_is_unbiased_and_sharper(seed):
    exact = options.bs_price(100, 100, 1, 0.05, 0.2, "call")
    price, se = options.mc_price_control(100, 100, 1, 0.05, 0.2, "call", seed=seed)
    plain_se = options.mc_price(100, 100, 1, 0.05, 0.2, "call", seed=seed)[1]
    assert abs(price - exact) < 4 * se
    assert se < 0.8 * plain_se


def test_impossible_price_has_no_implied_vol():
    assert options.implied_vol(120, 100, 100, 1, 0.0, "call") is None


def test_surface_agrees_with_exchange_marks():
    """Independent check of the BTC -> USD conversion: a unit mistake would put us far from Deribit's own figure."""
    pts = options.smile_points(data.options())
    assert len(pts) > 100
    assert np.median(np.abs(pts[:, 2] - pts[:, 3])) < 1.0


def test_points_are_ordered_by_strike_within_each_expiry():
    """Interpolation and the smile plot both need this."""
    pts = options.smile_points(data.options())
    expiries = np.unique(pts[:, 0])
    assert len(expiries) < 15
    for e in expiries:
        assert (np.diff(pts[pts[:, 0] == e, 1]) > 0).all()
