**Two regimes fitted on BTC daily returns before 2024-01-01**

| Regime | Mean return per year | Volatility per year | Chance of staying | Mean stay (days) |
|---|---|---|---|---|
| Calm | +34% | 32% | 0.776 | 4 |
| Turbulent | +75% | 108% | 0.591 | 2 |

**Out of sample, 2024-01-01 to 2026-11-28** (fees and slippage included)

| Strategy | Total return | Per year | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|---|
| Buy and hold | +34% | +10.6% | 0.45 | -53% | 1 |
| Long only in the calm regime | +9% | +2.9% | 0.27 | -49% | 221 |

**One-day Value at Risk, same period** (a model is rejected at 5% when the p-value is below 0.05)

| Level | Method | Expected breaches | Observed | Kupiec p-value |
|---|---|---|---|---|
| 95% | Historical, 365 days | 53 | 58 | 0.501 |
| 95% | Normal, 365 days | 53 | 50 | 0.654 |
| 95% | EWMA (RiskMetrics) | 53 | 60 | 0.344 |
| 99% | Historical, 365 days | 11 | 14 | 0.322 |
| 99% | Normal, 365 days | 11 | 19 | 0.020 |
| 99% | EWMA (RiskMetrics) | 11 | 24 | 0.000 |

![Regimes](regimes.png)

Reading: the fitted states last only a few days. On daily BTC returns this model mostly separates large-move days from ordinary ones;
it does not find long market regimes, and trading on it did worse than holding.
