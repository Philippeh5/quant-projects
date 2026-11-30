# Case study: how a +104% per month backtest became +1.9%

Earlier runs of this project (November 2026), summarised here; they are not reproduced by `run.py`.

**A short strategy with tight exits** (take profit 2%, trailing stop 0.5% after 1.2%), 10x leverage, fee 0.05% per side, no slippage:

| Month | Filled on 1h candles | Filled with 1-minute detail |
|---|---:|---:|
| Nov 2025 | +256.5% | +18.4% |
| Jan 2026 | +78.8% | +0.4% |
| Feb 2026 | +127.0% | +9.9% |
| Apr 2026 | +12.1% | -8.8% |
| Jun 2026 | +227.8% | +19.4% |
| Jul 2026 | +21.6% | -5.4% |
| Sep 2026 | +21.7% | -24.6% |
| Oct 2026 | +86.5% | +5.7% |
| **Mean** | **+104.0%** | **+1.9%** |

Inside a one-hour candle the backtest has to guess the order of price moves, and with tight exits the guess is flattering.
Slippage would lower the right-hand column further.

**Other traps met**: a strategy showing +120% used future candles (`shift(-1)`); another was flagged by `freqtrade lookahead-analysis`.
**Selection**: 36 exit settings chosen on 6 months, judged on 6 unused months at 0.1% cost per side: none was kept.

Lesson: check the fill detail, look for look-ahead bias, keep months you never used, and compare with a control.

**The long strategy kept from this work** (`strategies/MeanReversionADX.py`, 1h, 15 months, fee 0.05% per side): +0.90% per month
on 1-hour candles, **-0.41% per month** with 1-minute detail (7 positive months of 15). It is published as an example of the method,
not as a profitable strategy. The validation described in its docstring predates this check.
