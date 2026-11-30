# Pairs trading

**How it works**
- Each day, a line `log(ETH) = beta * log(BTC) + level` is fitted on the previous 60, 90 or 180 days only.
- The z-score says how unusual today's gap to that line is.
- Above +2 the strategy sells ETH and buys BTC (in proportion beta); below -2 the opposite. It closes near zero, and gives up if the gap
  keeps widening (4 standard deviations).
- A position decided at a close earns from the next day.

**How it is checked**: it profits on a synthetic gap that really mean-reverts and not on one that drifts; future prices cannot change
past returns; the entry and exit rules are tested on a hand-made series.

**Limits**: one pair, daily data, no funding or borrowing cost, no cointegration test. Every setting lost money here: the ratio between
the two assets trended, which is exactly what this strategy cannot handle.
