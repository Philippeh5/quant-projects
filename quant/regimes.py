"""Market regimes with a two-state hidden Markov model written by hand, and an honest test of Value at Risk.

    python -m quant.regimes
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from quant import data, engine, report

SPLIT = "2024-01-01"


def _density(x, mean, std):
    return np.maximum(norm.pdf(x[:, None], mean, std), 1e-300)


def forward(x, start, trans, mean, std):
    """Filtered probabilities P(state at t | returns up to t): uses no future information."""
    dens = _density(x, mean, std)
    alpha, scale = np.empty_like(dens), np.empty(len(x))
    state = start * dens[0]
    for t in range(len(x)):
        if t:
            state = (alpha[t - 1] @ trans) * dens[t]
        scale[t] = state.sum()
        alpha[t] = state / scale[t]
    return alpha, scale, dens


def fit_hmm(x, iterations=200, tol=1e-8):
    """Baum-Welch (EM). State 0 is the calm one (lowest volatility)."""
    start, trans = np.array([0.5, 0.5]), np.array([[0.95, 0.05], [0.05, 0.95]])
    mean, std = np.array([x.mean(), x.mean()]), np.array([0.5, 1.5]) * x.std()
    previous = -np.inf
    for _ in range(iterations):
        alpha, scale, dens = forward(x, start, trans, mean, std)
        beta = np.ones_like(alpha)
        for t in range(len(x) - 2, -1, -1):
            beta[t] = trans @ (dens[t + 1] * beta[t + 1]) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = trans * (alpha[:-1].T @ (dens[1:] * beta[1:] / scale[1:, None]))
        start, trans = gamma[0], xi / xi.sum(axis=1, keepdims=True)
        weight = gamma.sum(axis=0)
        mean = gamma.T @ x / weight
        std = np.sqrt((gamma * (x[:, None] - mean) ** 2).sum(axis=0) / weight)
        loglik = np.log(scale).sum()
        if loglik - previous < tol:
            break
        previous = loglik
    order = np.argsort(std)
    return start[order], trans[np.ix_(order, order)], mean[order], std[order]


def mean_stay(trans):
    """Expected number of consecutive days in each state: 1 / (1 - probability of staying)."""
    return 1 / (1 - np.diag(trans))


class CalmOnly:
    """Long when today's filtered probability of the calm regime is above one half."""

    def __init__(self, calm):
        self.calm = calm

    def on_bar(self, bar):
        return float(self.calm.get(bar.date, 0) > 0.5)


def var_forecasts(returns, level, window=365, decay=0.94):
    """One-day-ahead Value at Risk (a negative return), each computed only from earlier days."""
    past = returns.shift(1)
    return {
        "Historical, 365 days": past.rolling(window).quantile(1 - level),
        "Normal, 365 days": past.rolling(window).mean() + past.rolling(window).std() * norm.ppf(1 - level),
        "EWMA (RiskMetrics)": np.sqrt((past**2).ewm(alpha=1 - decay, adjust=False).mean()) * norm.ppf(1 - level),
    }


def kupiec(breaches, days, level):
    """p-value of the Kupiec test: is the breach rate compatible with the promised one?"""
    p, rate = 1 - level, breaches / days
    ll = lambda q: (days - breaches) * np.log(1 - q) + (breaches * np.log(q) if breaches else 0)
    return float(chi2.sf(-2 * (ll(p) - ll(min(max(rate, 1e-12), 1 - 1e-12))), 1))


def main():
    import matplotlib.pyplot as plt

    prices = data.prices("BTCUSDT")
    rets = np.log(prices.close).diff().dropna()
    train = rets.loc[:SPLIT].iloc[:-1]
    start, trans, mean, std = fit_hmm(train.to_numpy())  # parameters learnt before the split only
    alpha = forward(rets.to_numpy(), start, trans, mean, std)[0]
    calm = pd.Series(alpha[:, 0], index=rets.index)
    stay = mean_stay(trans)
    regime_rows = [(name, f"{mean[i] * 365:+.0%}", f"{std[i] * np.sqrt(365):.0%}", f"{trans[i, i]:.3f}", f"{stay[i]:.0f}")
                   for i, name in enumerate(("Calm", "Turbulent"))]
    test = prices.loc[SPLIT:]
    strat_rows = [engine.row("Buy and hold", engine.run(test, engine.BuyAndHold())),
                  engine.row("Long only in the calm regime", engine.run(test, CalmOnly(calm.to_dict())))]
    var_rows = []
    simple = prices.close.pct_change().dropna()
    for level in (0.95, 0.99):
        for name, forecast in var_forecasts(simple, level).items():
            r, f = simple.loc[SPLIT:], forecast.loc[SPLIT:]
            hits = int((r < f).sum())
            var_rows.append((f"{level:.0%}", name, f"{(1 - level) * len(r):.0f}", hits, f"{kupiec(hits, len(r), level):.3f}"))

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(prices.index, prices.close)
    axes[0].set(yscale="log", title="BTC price (log scale)")
    axes[1].fill_between(calm.index, 1 - calm, alpha=0.7)
    axes[1].axvline(pd.Timestamp(SPLIT), color="black", linestyle="--")
    axes[1].set(title="Probability of the turbulent regime (filtered); parameters fitted left of the dashed line", ylim=(0, 1))
    fig.tight_layout()
    report.RESULTS.mkdir(exist_ok=True)
    fig.savefig(report.RESULTS / "regimes.png", dpi=130)

    report.write("regimes", f"""
**Two regimes fitted on BTC daily returns before {SPLIT}**

{report.table(["Regime", "Mean return per year", "Volatility per year", "Chance of staying", "Mean stay (days)"], regime_rows)}

**Out of sample, {SPLIT} to {prices.index[-1]:%Y-%m-%d}** (fees and slippage included)

{report.table(engine.HEADERS, strat_rows)}

**One-day Value at Risk, same period** (a model is rejected at 5% when the p-value is below 0.05)

{report.table(["Level", "Method", "Expected breaches", "Observed", "Kupiec p-value"], var_rows)}

![Regimes](regimes.png)

Reading: the fitted states last only a few days. On daily BTC returns this model mostly separates large-move days from ordinary ones;
it does not find long market regimes, and trading on it did worse than holding.
""")


if __name__ == "__main__":
    main()
