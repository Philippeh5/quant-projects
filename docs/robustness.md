# Is the backtest overfitted?

**How it works**
1. Try 42 moving-average pairs on 2019-2023 and keep the best Sharpe ratio.
2. Compare it with its neighbours: a real effect should not vanish when a parameter moves a little.
3. Add small random noise to each day's return (500 alternative histories) and re-run the chosen pair.
4. Finally look at data from 2024 onwards, which played no part in the choice.
5. Deflated Sharpe ratio: the more pairs are tried, the higher the best one scores by pure luck; this measures what is left above that.

**How it is checked**: changing the data after the split cannot change which pair is chosen; noisy bars stay consistent.

**Limits**: a single split, a single family of rules, noise that is independent from day to day. Passing does not prove an edge.
The moving averages are warmed up on past data, and no trade is counted before the test period starts.
