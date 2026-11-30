# Strategies

| Folder | Content |
|---|---|
| `strategies/mine/` | Strategies from my workspace, kept as they were, including the flawed ones. Audited by `audit.py`. |
| `strategies/FreqAIResearch.py`, `NaiveDirection.py` | Model comparison and its no-model control. |
| `strategies/MeanReversionADX.py` | Rule-based strategy, see the [case study](CASE_STUDY.md). |
| `models/` | Custom FreqAI model (random forest). The other models ship with Freqtrade. |
| `history/` | Earlier experiments: strategies and result files, **measured on 1-hour candles** and therefore optimistic. |

Many files in `mine/` are early experiments built from the Freqtrade strategy template; the names are the original ones.
Community strategies that were in the same workspace are not included.

**How the audit works**: `freqtrade lookahead-analysis` on one month, a text search for negative shifts (reading a future candle),
then 8 monthly backtests with 1-minute fills. "Not conclusive" means the automated check could not decide.
