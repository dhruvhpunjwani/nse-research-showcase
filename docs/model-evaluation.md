# Model evaluation and research findings

## Experimental design

The initial model-development split contained 8,630 training records and 1,840 chronological validation records with 107 model features. Training/validation dataset integrity, chronological boundary checks and feature-leakage checks passed. Features covered lagged returns, price ranges, trend and volatility measures, volume and market-index context.

The task was to estimate next-session open, high, low and close, plus bearish, sideways and bullish outcomes. Regression was assessed using return mean absolute error (MAE) in basis points (100 basis points = 1 percentage point); direction models were assessed using accuracy, balanced accuracy, macro F1 and probability scoring. Lower MAE and log loss are better; higher classification scores are better.

## Initial chronological validation: price estimation

The following results are from the December 2026 model-development comparison on the 1,840-record validation split. They are not independent held-out or prospective performance results.

| Model / benchmark | Open MAE (bps) | High MAE (bps) | Low MAE (bps) | Close MAE (bps) |
| --- | ---: | ---: | ---: | ---: |
| Statistical benchmark | **43.43** | **66.44** | **66.65** | **86.26** |
| Linear regression | 45.63 | 67.34 | 67.63 | 89.70 |
| Ridge regression | 45.19 | 66.82 | 67.19 | 89.38 |
| Random forest | 44.03 | 70.71 | 69.38 | 88.39 |
| XGBoost | 44.55 | 69.31 | 67.01 | 88.73 |
| LightGBM | 44.77 | 68.84 | 67.23 | 88.31 |

The benchmark achieved lower return MAE than every listed model on all four targets. LightGBM's close error, for example, was 88.31 bps compared with 86.26 bps for the benchmark (approximately 2.38% higher error).

## Initial chronological validation: direction classification

| Model / baseline | Accuracy (%) | Balanced accuracy (%) | Macro F1 |
| --- | ---: | ---: | ---: |
| Majority direction | 36.90 | 33.33 | 0.1797 |
| Momentum persistence | 35.27 | 33.46 | **0.3346** |
| Logistic regression | 37.83 | 32.89 | 0.2902 |
| Random forest | **38.04** | 33.24 | 0.2771 |
| Balanced random forest | 29.08 | 34.79 | 0.2764 |
| XGBoost | 37.45 | 32.52 | 0.2776 |
| LightGBM | 36.74 | 31.92 | 0.2724 |
| Balanced logistic regression | 29.13 | **35.51** | 0.2676 |

Accuracy alone did not tell the whole story: random forest had the highest accuracy among the displayed rows, while momentum persistence had the highest macro F1. Class weighting improved balanced accuracy for some models but reduced overall accuracy.

Probability scoring also supported the need for benchmarking: the training-class-prior baseline had log loss 1.0763 and multiclass Brier score 0.6528, versus 1.0784 and 0.6565 for random forest in the initial comparison.

## From evaluation to operational design

Subsequent development included walk-forward experiments, feature ablation, model optimisation, ensembles, calibration, statistical robustness checks and independent held-out evaluation. The frozen model bundle and the held-out evaluation are verified before operational inference. Nominal experimental intervals did not achieve nominal held-out coverage; the application explicitly warns against assuming coverage is guaranteed.

The initial comparison table above is deliberately not presented as the final tuned-model or held-out score. No quantitative claim about the latter is made here.

The final application therefore:

- Defaults to a statistical benchmark and presents the experimental ML estimates separately.
- Preserves frozen model and feature provenance.
- Separates genuinely prospective experimental archives from retrospective demonstrations.
- Excludes retrospective demonstrations from prospective performance accounting.
- Holds or masks outputs when source evidence, freshness or identity checks fail.
- Retains nominal intervals as experimental, without claiming calibrated future coverage.

## Limitations and future work

The initial sample is small relative to the full exchange universe; performance on previously unseen securities and market regimes cannot be inferred from one validation split. Chronological validation does not by itself demonstrate real-world trading efficacy. Longer prospective evaluation, interval calibration, stock-level generalisation and benchmark-relative robustness are necessary before any production approval.

No live trading or order execution is enabled. This document reports aggregate development metrics only; no raw market data, individual forecasts or private watchlist records are published.
