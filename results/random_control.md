Random entries with the same exits, costs, months and 1-minute fills: 128 runs (4 entry rates, 2 seeds),
from 66 to 499 trades per month. For each model and month, "random at the same activity" is read off these runs at the model's number
of trades.

| Model | Side | Model, mean per month | Random at the same activity | Gap (points) | Months better than random |
|---|---|---|---|---|---|
| LightGBMClassifier | long | -18.6% | -15.9% | -2.7 | 3 of 8 |
| XGBoostClassifier | long | -18.1% | -14.4% | -3.7 | 3 of 8 |
| ForestClassifier | long | -11.2% | -10.7% | -0.5 | 3 of 8 |
| LightGBMRegressor | long | -23.5% | -19.3% | -4.2 | 2 of 8 |
| XGBoostRegressor | long | -21.7% | -16.7% | -5.0 | 1 of 8 |
| LightGBMClassifier | short | -6.1% | -8.7% | +2.6 | 4 of 8 |
| XGBoostClassifier | short | -7.9% | -6.3% | -1.7 | 3 of 8 |
| ForestClassifier | short | -6.3% | -3.8% | -2.5 | 2 of 8 |
| LightGBMRegressor | short | -7.0% | -10.5% | +3.5 | 5 of 8 |
| XGBoostRegressor | short | -7.3% | -7.0% | -0.3 | 3 of 8 |

Two seeds and 8 months are few: a gap of a few points with 4 to 6 months better is what chance alone can produce.
