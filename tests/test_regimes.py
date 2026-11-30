import numpy as np
import pandas as pd
import pytest

from quant import regimes


def simulate(trans, std, n, seed):
    rng = np.random.default_rng(seed)
    state, states = 0, np.empty(n, dtype=int)
    for t in range(n):
        states[t] = state
        state = int(rng.random() > trans[state, 0])
    return states, rng.normal(0, std[states])


def test_mean_stay_matches_simulation():
    trans = np.array([[0.9, 0.1], [0.2, 0.8]])
    states, _ = simulate(trans, np.array([1.0, 1.0]), 200_000, 0)
    runs = np.diff(np.concatenate([[0], np.flatnonzero(np.diff(states)) + 1]))
    first = states[0]
    assert runs[first::2].mean() == pytest.approx(10, rel=0.05)
    assert regimes.mean_stay(trans).tolist() == pytest.approx([10, 5])


def test_hmm_recovers_known_parameters():
    trans, std = np.array([[0.97, 0.03], [0.06, 0.94]]), np.array([0.01, 0.04])
    _, x = simulate(trans, std, 6000, 2)
    _, found_trans, _, found_std = regimes.fit_hmm(x)
    assert found_std == pytest.approx(std, rel=0.1)
    assert np.diag(found_trans) == pytest.approx(np.diag(trans), abs=0.025)


def test_filtered_probabilities_ignore_the_future():
    _, x = simulate(np.array([[0.95, 0.05], [0.05, 0.95]]), np.array([0.01, 0.03]), 500, 3)
    args = (np.array([0.5, 0.5]), np.array([[0.95, 0.05], [0.05, 0.95]]), np.zeros(2), np.array([0.01, 0.03]))
    changed = x.copy()
    changed[300:] *= 10
    np.testing.assert_allclose(regimes.forward(x, *args)[0][:300], regimes.forward(changed, *args)[0][:300])


def test_var_uses_only_earlier_days():
    r = pd.Series(np.random.default_rng(4).normal(0, 0.02, 800))
    changed = r.copy()
    changed.iloc[600] = -0.9
    for name, a in regimes.var_forecasts(r, 0.95).items():
        b = regimes.var_forecasts(changed, 0.95)[name]
        np.testing.assert_allclose(a.iloc[:601], b.iloc[:601], err_msg=name)


def test_kupiec_accepts_the_promised_rate_and_rejects_far_from_it():
    assert regimes.kupiec(50, 1000, 0.95) > 0.99
    assert regimes.kupiec(100, 1000, 0.95) < 0.001
