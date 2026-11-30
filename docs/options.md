# Option pricing

**How it works**
- `bs_price` is the Black-Scholes formula written out. `mc_price` simulates 200,000 end prices and averages the discounted payoff.
- Antithetic draws (z and -z) reduce the noise; the standard error is computed on the pairs.
- `mc_price_control` adds a control variate: the simulated end price, whose true mean is known.
- `implied_vol` searches (Brent's method) for the volatility that gives back a market price.
- Deribit quotes BTC options **in BTC**: the price is converted with each expiry's forward, then priced with a zero rate (Black-76).
- Only out-of-the-money options with a real bid are kept.

**How it is checked**: Hull's textbook value, put-call parity, Monte Carlo within its error, and a comparison with Deribit's own `mark_iv`.

**Limits**: one snapshot in time; mid prices; no arbitrage-free smoothing of the surface; thin short-dated wings are noisy.
