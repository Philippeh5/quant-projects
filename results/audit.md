lookahead-analysis runs on October 2026, or on July to October when a strategy trades too little for one month. Same 14 pairs and 8 months as the model comparison, futures, 0.1% cost per side, 1-minute fill detail (1-minute strategies have none finer).

**Automated check passed, no negative shift found**

| Strategy | Candles | lookahead-analysis | Lines with a negative shift | Mean per month | Positive months | Worst month | Trades per month |
|---|---|---|---|---|---|---|---|
| HeikinAshiATRStrategy | 1m | no bias found | — | +0.6% | 6 of 8 | -1.8% | 12 |
| LongADXBB | 1h | no bias found | — | -0.2% | 5 of 8 | -10.5% | 44 |
| TestStrategy75 | 1m | no bias found | — | -4.0% | 0 of 8 | -7.7% | 62 |
| TestStrategySauvegardeCopie | 1m | no bias found | — | -6.3% | 1 of 8 | -12.5% | 11 |
| ShortRSIFilter | 1h | no bias found | — | -6.4% | 3 of 8 | -29.6% | 372 |
| Maximum | 5m | no bias found | — | -43.7% | 0 of 8 | -74.5% | 607 |

**Not established: the automated check could not decide, or the strategy did not run**

| Strategy | Candles | lookahead-analysis | Lines with a negative shift | Mean per month | Positive months | Worst month | Trades per month |
|---|---|---|---|---|---|---|---|
| Strategyn02Old | 5m | not finished | — | -95.7% | 0 of 8 | -95.7% | 800 |
| Strategyn02Old2 | 5m | not finished | — | -95.7% | 0 of 8 | -95.7% | 799 |
| Strategyn02Old3 | 5m | not conclusive | — | -95.9% | 0 of 8 | -96.0% | 935 |
| FreqaiStrategy | 5m | not conclusive | — | did not run (0 of 8) | — | — | — |
| Strategyn02 | 5m | not conclusive | — | did not run (0 of 8) | — | — | — |
| TestStrategy | 1m | not conclusive | — | did not run (0 of 8) | — | — | — |

**Suspect: reads future candles somewhere. Their figures must not be taken as performance**

| Strategy | Candles | lookahead-analysis | Lines with a negative shift | Mean per month | Positive months | Worst month | Trades per month |
|---|---|---|---|---|---|---|---|
| StrategyParfaite | 1m | not conclusive | 428, 429, 436, 437 | +7.7% | 4 of 8 | -95.4% | 415 |
| Strategyn01 | 1m | biased | 371, 372, 379, 380 | +0.1% | 5 of 8 | -0.3% | 4 |
| TestStrategySauvegarde | 1m | not conclusive | 366, 367, 374, 375 | -8.1% | 0 of 8 | -12.1% | 110 |
| FullMax | 5m | biased | 281 | -20.5% | 0 of 8 | -43.0% | 87 |
| TESTTEST | 5m | biased | — | -42.4% | 0 of 8 | -49.7% | 167 |
| Strategyn03 | 3m | no bias found | 89, 90 | -43.4% | 1 of 8 | -71.2% | 263 |
| ScalpingStrategy | 1m | biased | — | -75.3% | 0 of 8 | -84.0% | 756 |
| AroonMACD2 | 5m | not conclusive | 414 | -94.3% | 0 of 8 | -95.8% | 838 |
| StrategyParfaiteCopy | 1m | not conclusive | 414, 415, 422, 423 | did not run (0 of 8) | — | — | — |
| TestShort | 1m | not conclusive | 415, 416, 423, 424 | did not run (0 of 8) | — | — | — |

**Errors**

| Strategy | Why it did not run |
|---|---|
| FreqaiStrategy | freqAI is not enabled. Please enable it in your config to use this strategy. |
| StrategyParfaiteCopy | Cannot determine parameter space for condition_minimum. |
| Strategyn02 | TypeError: Invalid comparison between dtype=str and int |
| TestShort | Cannot determine parameter space for condition_minimum. |
| TestStrategy | Configuration error: The config trailing_stop_positive_offset needs to be greater than trailing_stop_positive in your config. |

A negative shift is harmless in a training label, and a clean automated check does not prove a strategy is free of bias.
