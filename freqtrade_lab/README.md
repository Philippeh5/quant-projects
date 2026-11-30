# Freqtrade and FreqAI: do the models add anything?

**Question**: on the same pairs, months, costs and exits, does a FreqAI model do better than entering every candle without any model?

**How it works**
- `strategies/FreqAIResearch.py`: causal features (RSI, ADX, MFI, returns, Bollinger, volume); the label looks 6 hours ahead and is
  used for training only. The model's prediction is the only entry signal.
- `strategies/NaiveDirection.py`: first control. No model, enters on every candle, same exits.
- `strategies/RandomDirection.py` and `random_control.py`: second control. Random entries as rare as a model's, because trading less
  already loses less in fees. [Result](../results/random_control.md).
- `models/ForestClassifier.py`: a random forest, because the bundled one fails on text labels in Freqtrade 2026.10.
- `run.py`: each month is a separate run, trained on the 90 days before it. Orders are checked against **1-minute candles**,
  and again on 1-hour candles to show how much the fill assumption changes.

```bash
freqtrade download-data --exchange binanceusdm --trading-mode futures -t 1h 1m --timerange 20250601- -p AAVE/USDT:USDT ...
FREQTRADE_BIN=$(which freqtrade) FREQTRADE_DATA=user_data/data/binanceusdm python freqtrade_lab/run.py
python -m freqtrade_lab.report
```

**Limits**: 8 months, 14 pairs picked because their history was complete (survivorship bias), one set of exits and thresholds,
fixed costs, partial funding data. This compares models; it is not a trading system.

`strategies/MeanReversionADX.py` is an earlier rule-based strategy of this project; see [the case study](CASE_STUDY.md).
