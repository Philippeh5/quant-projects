"""Option pricing: Black-Scholes by hand, Monte Carlo as a check, implied volatility surface on Deribit BTC options.

    python -m quant.options
"""
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from quant import data, report

YEAR = 365 * 24 * 3600


def bs_price(spot, strike, t, rate, vol, kind="call"):
    """European option price. t in years, rate continuously compounded."""
    d1 = (np.log(spot / strike) + (rate + 0.5 * vol**2) * t) / (vol * np.sqrt(t))
    d2 = d1 - vol * np.sqrt(t)
    sign = 1 if kind == "call" else -1
    return sign * (spot * norm.cdf(sign * d1) - strike * np.exp(-rate * t) * norm.cdf(sign * d2))


def mc_price(spot, strike, t, rate, vol, kind="call", n=200_000, seed=0):
    """Monte Carlo price with antithetic draws. Returns (price, standard error)."""
    z = np.random.default_rng(seed).standard_normal(n // 2)
    sign = 1 if kind == "call" else -1

    def payoff(draw):
        end = spot * np.exp((rate - 0.5 * vol**2) * t + vol * np.sqrt(t) * draw)
        return np.exp(-rate * t) * np.maximum(sign * (end - strike), 0)

    pairs = 0.5 * (payoff(z) + payoff(-z))  # each antithetic pair is one independent sample
    return pairs.mean(), pairs.std(ddof=1) / np.sqrt(len(pairs))


def mc_price_control(spot, strike, t, rate, vol, kind="call", n=200_000, seed=0):
    """Antithetic Monte Carlo with a control variate: the discounted end price, whose true mean is today's price.

    Whatever error the simulation makes on that known quantity, it makes a correlated error on the option: subtract it.
    """
    z = np.random.default_rng(seed).standard_normal(n // 2)
    sign = 1 if kind == "call" else -1
    ends = [spot * np.exp((rate - 0.5 * vol**2) * t + vol * np.sqrt(t) * d) for d in (z, -z)]
    payoff = sum(np.maximum(sign * (e - strike), 0) for e in ends) / 2 * np.exp(-rate * t)
    control = sum(ends) / 2 * np.exp(-rate * t)  # expectation = spot
    beta = np.cov(payoff, control)[0, 1] / control.var(ddof=1)
    adjusted = payoff - beta * (control - spot)
    return adjusted.mean(), adjusted.std(ddof=1) / np.sqrt(len(adjusted))


def implied_vol(price, spot, strike, t, rate, kind="call"):
    """Volatility that reproduces the price; None if no volatility between 1% and 500% can."""
    f = lambda v: bs_price(spot, strike, t, rate, v, kind) - price
    if f(0.01) * f(5.0) > 0:
        return None
    return brentq(f, 0.01, 5.0, xtol=1e-8)


def smile_points(chain, min_days=7, max_days=400):
    """Out-of-the-money quotes with a real bid, converted from BTC to USD, with their implied volatility.

    Deribit quotes premiums in BTC and each expiry has its own forward (underlying_price), so we price on that
    forward with a zero rate (Black-76).
    """
    rows = []
    asof = chain.creation_timestamp.max() / 1000  # one clock for the whole snapshot, so an expiry has one maturity
    for q in chain.itertuples():
        _, expiry, strike, cp = q.instrument_name.split("-")
        end = datetime.strptime(expiry, "%d%b%y").replace(hour=8, tzinfo=timezone.utc).timestamp()
        t = (end - asof) / YEAR
        strike, fwd, kind = float(strike), q.underlying_price, "call" if cp == "C" else "put"
        otm = strike >= fwd if kind == "call" else strike < fwd
        if not (otm and q.bid_price > 0 and q.ask_price >= q.bid_price and min_days / 365 <= t <= max_days / 365):
            continue
        if not 0.6 <= strike / fwd <= 1.6:
            continue
        mid_usd = 0.5 * (q.bid_price + q.ask_price) * fwd
        vol = implied_vol(mid_usd, fwd, strike, t, 0.0, kind)
        if vol is not None:
            rows.append((t * 365, strike / fwd, vol * 100, q.mark_iv))
    return np.array(sorted(rows))


def main():
    import matplotlib.pyplot as plt

    s, k, t, r, v = 100.0, 100.0, 1.0, 0.05, 0.2
    checks = []
    for kind in ("call", "put"):
        exact, (mc, se) = bs_price(s, k, t, r, v, kind), mc_price(s, k, t, r, v, kind)
        cv, cv_se = mc_price_control(s, k, t, r, v, kind)
        checks.append((kind, f"{exact:.4f}", f"{mc:.4f} ± {se:.4f}", f"{abs(mc - exact) / se:.2f}", f"{cv:.4f} ± {cv_se:.4f}",
                       f"{(se / cv_se) ** 2:.1f}x"))
    pts = smile_points(data.options())
    days, money, vol, mark = pts.T
    gap = np.abs(vol - mark)
    asof = datetime.fromtimestamp(data.options().creation_timestamp.max() / 1000, timezone.utc)

    expiries = np.unique(days.round(3))
    shown = expiries[np.linspace(0, len(expiries) - 1, 5).astype(int)]
    fig = plt.figure(figsize=(12, 4.8))
    ax = fig.add_subplot(1, 2, 1)
    rows = []
    for e in expiries:
        m = np.isclose(days.round(3), e)
        near = lambda x: np.interp(x, money[m], vol[m]) if money[m].min() <= x <= money[m].max() else None
        vals = [near(x) for x in (0.8, 1.0, 1.2)]
        rows.append((f"{e:.0f}", *(f"{x:.1f}%" if x is not None else "—" for x in vals)))
        if e in shown:
            ax.plot(money[m], vol[m], marker=".", label=f"{e:.0f} days")
    ax.set(xlabel="strike / forward", ylabel="implied volatility (%)", title="Smile by expiry")
    ax.legend()
    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    ax3.plot_trisurf(money, days, vol, cmap="viridis", linewidth=0.1)
    ax3.set(xlabel="strike / forward", ylabel="days to expiry", zlabel="IV (%)", title="Surface")
    fig.tight_layout()
    report.RESULTS.mkdir(exist_ok=True)
    fig.savefig(report.RESULTS / "options_surface.png", dpi=130)

    report.write("options", f"""
**Black-Scholes against Monte Carlo** (spot 100, strike 100, 1 year, rate 5%, volatility 20%, 200,000 paths)

{report.table(["Option", "Black-Scholes", "Monte Carlo ± std error", "Gap in std errors", "With control variate", "Paths saved"], checks)}

"Paths saved": how many times more plain paths would be needed to reach the same error.

**BTC implied volatility**, Deribit snapshot of {asof:%Y-%m-%d %H:%M} UTC, {len(pts)} out-of-the-money quotes.
Cross-check against the exchange's own `mark_iv`: median gap {np.median(gap):.2f} volatility points, 90% of quotes within {np.quantile(gap, 0.9):.2f}.

{report.table(["Days to expiry", "IV at 80% strike", "IV at the forward", "IV at 120% strike"], rows)}

![BTC implied volatility surface](options_surface.png)
""")


if __name__ == "__main__":
    main()
