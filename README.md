> **Moved.** This research is now part of [backproof](https://github.com/Philippeh5/backproof): [what was measured](https://github.com/Philippeh5/backproof/blob/main/docs/research.md) and [the Freqtrade code](https://github.com/Philippeh5/backproof/tree/main/research). This repository is archived.

# Quantitative finance projects

Pricing, backtesting, overfitting, market regimes, machine learning models and trading strategies, in one place.
The aim is to measure honestly: several results below are negative.

## Main findings

- **Fill assumption matters most**: the same no-model short entry shows +111.7% per month on 1-hour candles and -7.6% with
  1-minute fills.
- **No FreqAI model made money** with 1-minute fills (5 models, long and short, 8 months). They lost less than entering on every
  candle, but that is because they trade less: against **random entries at the same activity they are no better**
  ([comparison](results/random_control.md)).
- **A tuned moving-average rule** keeps only part of its past Sharpe ratio on new data.
- **Pairs trading ETH against BTC** lost money with all nine settings, before and after 2024.

| Project | Question | Run | Explanation | Results |
|---|---|---|---|---|
| Option pricing | Do my formulas agree with a simulation and with a real exchange? | `python -m quant.options` | [docs](docs/options.md) | [results](results/options.md) |
| Backtester | How do I test a rule without cheating? | `python -m quant.engine` | [docs](docs/backtester.md) | [results](results/backtest.md) |
| Overfitting test | Does the best past parameter survive new data? | `python -m quant.robustness` | [docs](docs/robustness.md) | [results](results/robustness.md) |
| Regimes and risk | Can volatility regimes and Value at Risk be trusted? | `python -m quant.regimes` | [docs](docs/regimes.md) | [results](results/regimes.md) |
| Pairs trading | Does betting on the ETH/BTC gap closing pay? | `python -m quant.pairs` | [docs](docs/pairs.md) | [results](results/pairs.md) |
| FreqAI model comparison | Do machine learning models beat having no model? | `python freqtrade_lab/run.py` | [docs](freqtrade_lab/README.md) | [results](results/freqtrade.md) |
| Strategy audit | Which of my strategies cheat, and what is left of them? | `python freqtrade_lab/audit.py` | [docs](freqtrade_lab/STRATEGIES.md) | [results](results/audit.md) |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest        # checks, offline
.venv/bin/python -m quant.options
```

A data snapshot (Binance daily candles, Deribit option quotes) is stored in `data/`, so results can be reproduced.
`python -m quant.data` refreshes it. The Freqtrade project needs Freqtrade and its own candle data.

Community strategies are not copied here: see
[freqtrade/freqtrade-strategies](https://github.com/freqtrade/freqtrade-strategies).

Research code, not investment advice. The Freqtrade strategies are released under GPL-3.0, like Freqtrade.
