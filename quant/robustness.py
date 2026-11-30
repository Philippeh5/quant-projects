"""Is a backtest result robust, or was it fitted to the past?

Pick the best moving-average pair on 2019-2023, then attack it: unseen data, neighbouring parameters, and many
slightly different price histories.

    python -m quant.robustness
"""
import numpy as np
from scipy.stats import kurtosis, norm, skew

from quant import data, engine, report

SPLIT = "2024-01-01"
GRID = [(f, s) for f in (5, 10, 15, 20, 30, 40, 50) for s in (60, 80, 100, 120, 150, 200)]


def perturb(prices, noise, rng):
    """Same history with random noise on each day's return, sized as a fraction of the daily volatility.

    The whole bar is rescaled, so high >= open, close >= low stays true.
    """
    sigma = np.log(prices.close).diff().std()
    factor = np.exp(np.cumsum(rng.normal(0, noise * sigma, len(prices))))
    out = prices.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = prices[col] * factor
    return out


def score(prices, params, start=None):
    """Metrics from `start` onwards. Earlier bars are only used to warm up the moving averages."""
    if start is None:
        return engine.metrics(engine.run(prices, engine.SmaCross(*params)).equity)

    class Warmed(engine.SmaCross):
        def on_bar(self, bar):
            wanted = super().on_bar(bar)
            return wanted if bar.date >= first else 0.0

    first = prices.loc[start:].index[0]
    return engine.metrics(engine.run(prices, Warmed(*params)).equity.loc[first:])


def expected_max_sharpe(trials, variance):
    """Best Sharpe ratio (per period) that `trials` strategies with no skill at all would show, just by luck."""
    gamma = 0.5772156649015329  # Euler-Mascheroni
    return np.sqrt(variance) * ((1 - gamma) * norm.ppf(1 - 1 / trials) + gamma * norm.ppf(1 - 1 / (trials * np.e)))


def deflated_sharpe(returns, trial_sharpes):
    """Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014).

    Probability that the chosen strategy's true Sharpe ratio is above what luck alone would give after trying this many
    variants, allowing for skewed and fat-tailed returns. Sharpe ratios here are per period, not annualised.
    Returns (probability, luck threshold per period).
    """
    r = np.asarray(returns, dtype=float)
    sharpe = r.mean() / r.std(ddof=1)
    bar = expected_max_sharpe(len(trial_sharpes), np.var(trial_sharpes, ddof=1))
    spread = np.sqrt(1 - skew(r) * sharpe + (kurtosis(r, fisher=False) - 1) / 4 * sharpe**2)
    return float(norm.cdf((sharpe - bar) * np.sqrt(len(r) - 1) / spread)), float(bar)


def study(prices, n=500, noise=0.25, seed=0):
    train = prices.loc[:SPLIT].iloc[:-1]
    in_sample = {p: score(train, p)["sharpe"] for p in GRID}
    out_sample = {p: score(prices, p, SPLIT)["sharpe"] for p in GRID}
    best = max(in_sample, key=in_sample.get)
    rng = np.random.default_rng(seed)
    shaken = np.array([score(perturb(train, noise, rng), best)["sharpe"] for _ in range(n)])
    neighbours = [p for p in GRID if abs(GRID_F.index(p[0]) - GRID_F.index(best[0])) <= 1
                  and abs(GRID_S.index(p[1]) - GRID_S.index(best[1])) <= 1 and p != best]
    hold = engine.metrics(engine.run(prices.loc[SPLIT:], engine.BuyAndHold()).equity)["sharpe"]
    rank = sorted(GRID, key=out_sample.get, reverse=True).index(best) + 1
    returns = engine.run(train, engine.SmaCross(*best)).equity.pct_change().dropna()
    per_day = [value / np.sqrt(365) for value in in_sample.values()]
    dsr, luck = deflated_sharpe(returns, per_day)
    hold_train = engine.metrics(engine.run(train, engine.BuyAndHold()).equity)["sharpe"]
    return dict(hold_train=hold_train, dsr=dsr, luck=luck * np.sqrt(365), best=best, in_sample=in_sample[best], out_sample=out_sample[best], hold=hold, rank=rank, shaken=shaken,
                neighbours=[in_sample[p] for p in neighbours], all_in=np.array([in_sample[p] for p in GRID]),
                all_out=np.array([out_sample[p] for p in GRID]))


GRID_F = sorted({f for f, _ in GRID})
GRID_S = sorted({s for _, s in GRID})


def main():
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    rows, deflated, n = [], [], 500
    for ax, symbol in zip(axes, ("BTCUSDT", "ETHUSDT")):
        r = study(data.prices(symbol), n=n)
        q = np.quantile(r["shaken"], [0.05, 0.5, 0.95])
        rows.append((symbol, f"{r['best'][0]}/{r['best'][1]}", f"{r['in_sample']:.2f}", f"{np.mean(r['neighbours']):.2f}",
                     f"{q[1]:.2f} ({q[0]:.2f} to {q[2]:.2f})", f"{r['out_sample']:.2f}", f"{r['hold']:.2f}", f"{r['rank']} of {len(GRID)}"))
        deflated.append((symbol, f"{r['in_sample']:.2f}", f"{r['hold_train']:.2f}", f"{r['luck']:.2f}", f"{r['dsr']:.1%}"))
        ax[0].hist(r["shaken"], bins=30)
        ax[0].axvline(r["in_sample"], color="black", label="original history")
        ax[0].set(title=f"{symbol}: Sharpe on {n} perturbed histories", xlabel="Sharpe")
        ax[0].legend()
        ax[1].scatter(r["all_in"], r["all_out"])
        ax[1].scatter([r["in_sample"]], [r["out_sample"]], color="red", label="picked in-sample")
        ax[1].set(title=f"{symbol}: every parameter pair", xlabel="Sharpe 2019-2023", ylabel="Sharpe since 2024")
        ax[1].legend()
    fig.tight_layout()
    report.RESULTS.mkdir(exist_ok=True)
    fig.savefig(report.RESULTS / "robustness.png", dpi=130)
    headers = ["Market", "Best pair", "In-sample Sharpe", "Neighbouring pairs", "Perturbed prices: median (5% to 95%)",
               "Out-of-sample Sharpe", "Buy and hold, same period", "Out-of-sample rank"]
    report.write("robustness", f"""
Moving-average crossover, {len(GRID)} parameter pairs, picked on data before {SPLIT}. Noise added to daily returns: 25% of daily volatility.

{report.table(headers, rows)}

![Robustness](robustness.png)

**Deflated Sharpe ratio** (in-sample, corrected for the {len(GRID)} pairs tried)

{report.table(["Market", "Sharpe of the chosen pair", "Buy and hold, same period", "Best Sharpe expected from luck if the true value were zero", "Probability of a true Sharpe above that bar"], deflated)}

The {len(GRID)} pairs are strongly correlated, so they are fewer independent trials than their number: read the figure as indicative.
**This is not proof of skill.** The bar assumes a true Sharpe ratio of zero, but a rule that is long or flat rides the rise of the market:
buy and hold alone scored high in the same years. The out-of-sample columns above are the better test.

Reading: the gap between the in-sample column and the two columns that follow it, and the out-of-sample column, show how much of the
original figure survives. One split and one family of rules: this can reject a strategy, it cannot prove one.
""")


if __name__ == "__main__":
    main()
