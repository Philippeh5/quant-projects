**Black-Scholes against Monte Carlo** (spot 100, strike 100, 1 year, rate 5%, volatility 20%, 200,000 paths)

| Option | Black-Scholes | Monte Carlo ± std error | Gap in std errors | With control variate | Paths saved |
|---|---|---|---|---|---|
| call | 10.4506 | 10.4512 ± 0.0233 | 0.03 | 10.4495 ± 0.0062 | 14.2x |
| put | 5.5735 | 5.5735 ± 0.0148 | 0.00 | 5.5725 ± 0.0062 | 5.7x |

"Paths saved": how many times more plain paths would be needed to reach the same error.

**BTC implied volatility**, Deribit snapshot of 2026-11-29 21:27 UTC, 248 out-of-the-money quotes.
Cross-check against the exchange's own `mark_iv`: median gap 0.09 volatility points, 90% of quotes within 0.22.

| Days to expiry | IV at 80% strike | IV at the forward | IV at 120% strike |
|---|---|---|---|
| 11 | 85.9% | 55.1% | 58.6% |
| 18 | — | 51.9% | — |
| 25 | 69.6% | 49.9% | 48.4% |
| 60 | 58.7% | 47.6% | 45.0% |
| 88 | 55.7% | 47.1% | 44.5% |
| 116 | 54.4% | 47.1% | 44.8% |
| 207 | 51.6% | 46.6% | 44.9% |
| 298 | 50.4% | 46.8% | 45.3% |

![BTC implied volatility surface](options_surface.png)
