# Failure risk model

Run with `python train.py`. It reads `data/processed/machine_features.csv` and writes `models/`, `results/` and `data/risk_scores.csv`.

## What was run
- Label: failure in the next 48h (H = 48). The column in the CSV is called `failure_within_24h` but it is the 48h label.
- Split: the `split` column from the CSV (train / validation / test). Validation is used for tuning, calibration and the threshold. Test is used once.
- Models: rule (vibration z-score), logistic regression (impute + scale), LightGBM (`is_unbalance`, small grid on num_leaves / learning_rate / n_estimators, scored by AP on validation).
- Isotonic calibration fitted on validation. Threshold = lowest calibrated probability with median alerts per day <= 8 on validation.
- C_FAIL = 690,619 and C_INSPECT = 4,795 (means from the maintenance file). PREVENTION_RATE = 0.7 is an assumption.
- A failure counts as caught if there is at least one alert in the 48h before it.

## Test metrics
| | rule | logistic | LightGBM |
|---|---|---|---|
| AP | 0.024 | 0.767 | 0.946 |
| ROC-AUC | 0.669 | 0.998 | 0.999 |
| recall (rows) | 0.016 | 0.903 | 0.919 |
| precision (rows) | 0.012 | 0.862 | 0.864 |
| alerts/day median, max | 7, 9 | 6, 9 | 6, 9 |
| failures caught | 1 of 8 | 8 of 8 | 8 of 8 |
| lead time h (median, min, max) | 30, 30, 30 | 42, 36, 48 | 45, 36, 48 |
| Brier raw / calibrated | - | 0.006 / - | 0.003 / 0.0025 |
| net benefit at 70% (INR) | 0.07M | 3.79M | 3.79M |

Net benefit at 30 / 50 / 70 / 90% prevention (LightGBM): 1.58M / 2.68M / 3.79M / 4.89M INR.
Different splits (LightGBM): AP 0.946 / 0.922 / 0.883, recall 0.919 / 0.950 / 0.937. See `split_spread.csv`.
Missed failures (LightGBM): none, `missed_failures.csv` is empty.

## Caveats
- Only 8 failures in the test slice (we wanted 10 or more). One failure is 12 points of catch rate.
- One main split. The other two splits give lower AP, so the spread is a few points.
- The data looks synthetic. Even logistic regression gets ROC-AUC 0.998, so real data will probably be harder.
- CNC has no failures. Its results are only alert rate and scores, "transferred, unverified".
- PREVENTION_RATE is assumed, see the sensitivity table.
- Net benefit counts caught failures, not positive rows, and FP is alert rows with label 0.
- The calibrated probability is mostly 0 or close to 1, because validation has only 104 positive rows.
- Lead time cannot be more than H = 48h by construction.
