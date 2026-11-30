# Event-driven backtester

**How it works**
- The engine walks through the days one at a time. A strategy receives **one finished bar** and returns the exposure it wants (0 to 1).
- The order is filled at the **next** open, with a fee and slippage. The strategy therefore cannot use a price before it exists.
- Cash, units and equity are tracked explicitly.

**How it is checked**: buy-and-hold against a hand calculation; changing future prices leaves past equity untouched; a rule that
reacts to the bar just closed earns nothing on a random walk, while filling it on that same bar would look spectacular.

**Limits**: long or flat only, daily bars, no order book, no partial fills, constant costs. Crypto trades every day, so ratios use 365 days.
