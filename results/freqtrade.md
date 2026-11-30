Binance USDⓈ-M futures, 14 pairs, 1h signals, 8 separate months, 90 days of training before each month, 0.1% cost per side.
Same exits for every row (take profit 2%, stop 5%, trailing 0.5% after 1.2%). 96 runs with 1-minute fill detail, 96 without.
Funding fees as available in the local data. Each month starts from the same wallet; the mean is not a compounded return.

| Model | Side | Mean per month (1m fills) | Same runs, 1h fills | Positive months | Months above control | Worst month | Worst drawdown | Trades per month |
|---|---|---|---|---|---|---|---|---|
| ForestClassifier | long | -11.2% | -8.6% | 1 of 8 | 6 of 8 | -19.5% | 25% | 130 |
| XGBoostClassifier | long | -18.1% | -16.5% | 0 of 8 | 6 of 8 | -31.6% | 34% | 224 |
| LightGBMClassifier | long | -18.6% | -13.3% | 1 of 8 | 7 of 8 | -39.6% | 40% | 262 |
| XGBoostRegressor | long | -21.7% | -17.3% | 0 of 8 | 5 of 8 | -37.5% | 39% | 260 |
| LightGBMRegressor | long | -23.5% | -18.2% | 0 of 8 | 4 of 8 | -40.0% | 40% | 303 |
| Control (no model) | long | -24.5% | +6.3% | 2 of 8 | — | -44.2% | 49% | 411 |
| LightGBMClassifier | short | -6.1% | +7.7% | 3 of 8 | 5 of 8 | -34.4% | 36% | 305 |
| ForestClassifier | short | -6.3% | -2.1% | 3 of 8 | 4 of 8 | -26.6% | 29% | 168 |
| LightGBMRegressor | short | -7.0% | +6.6% | 2 of 8 | 4 of 8 | -19.8% | 30% | 314 |
| XGBoostRegressor | short | -7.3% | +1.2% | 2 of 8 | 3 of 8 | -20.1% | 29% | 255 |
| Control (no model) | short | -7.6% | +111.7% | 2 of 8 | — | -34.7% | 36% | 429 |
| XGBoostClassifier | short | -7.9% | +0.6% | 1 of 8 | 5 of 8 | -28.1% | 31% | 270 |
