Moving-average crossover, 42 parameter pairs, picked on data before 2024-01-01. Noise added to daily returns: 25% of daily volatility.

| Market | Best pair | In-sample Sharpe | Neighbouring pairs | Perturbed prices: median (5% to 95%) | Out-of-sample Sharpe | Buy and hold, same period | Out-of-sample rank |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 20/60 | 1.42 | 1.16 | 1.26 (0.92 to 1.61) | 0.49 | 0.45 | 9 of 42 |
| ETHUSDT | 5/60 | 1.33 | 1.00 | 1.08 (0.78 to 1.34) | 0.62 | 0.15 | 12 of 42 |

![Robustness](robustness.png)

**Deflated Sharpe ratio** (in-sample, corrected for the 42 pairs tried)

| Market | Sharpe of the chosen pair | Buy and hold, same period | Best Sharpe expected from luck if the true value were zero | Probability of a true Sharpe above that bar |
|---|---|---|---|---|
| BTCUSDT | 1.42 | 1.06 | 0.55 | 97.6% |
| ETHUSDT | 1.33 | 1.09 | 0.26 | 99.1% |

The 42 pairs are strongly correlated, so they are fewer independent trials than their number: read the figure as indicative.
**This is not proof of skill.** The bar assumes a true Sharpe ratio of zero, but a rule that is long or flat rides the rise of the market:
buy and hold alone scored high in the same years. The out-of-sample columns above are the better test.

Reading: the gap between the in-sample column and the two columns that follow it, and the out-of-sample column, show how much of the
original figure survives. One split and one family of rules: this can reject a strategy, it cannot prove one.
