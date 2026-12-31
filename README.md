# NSE Research — End-of-Day Forecasting & Research Dashboard

**Python · Time-series ML · Data engineering · Model governance · Windows desktop**

A local research application for exploring next-session NSE equity price estimates. I developed an end-to-end system that converts manually supplied end-of-day market files into validated, versioned datasets, benchmark and experimental model outputs, and an interactive watchlist.

**Status:** Research V1 completed and version-tagged in December 2026; deployment and independent user acceptance testing pending. This public repository is a portfolio case study and sanitised source snapshot, not the operational installation.

## The problem

An end-of-day equity forecasting workflow needs more than a trained model. Incoming datasets can be incomplete or inconsistent, corporate actions can change historical price interpretation, and forecasts must not be confused with actual observations or created retrospectively and presented as prospective results.

The objective was to build a repeatable daily research workflow with strong source validation, transparent benchmark comparisons, and a simple interface for a non-technical user.

## Engineering highlights

| Area | Implementation |
| --- | --- |
| Data ingestion | Validates and imports either a combined ZIP or matching stock and index ZIP files. Rejects mismatched, unsafe and duplicate archives. |
| Data quality | Cross-source OHLC and volume reconciliation using provider data, exchange reference records and public historical references. |
| Historical continuity | Appends validated sessions while preserving existing historical versions; does not fabricate missing adjusted closes. |
| Corporate actions | Imports user-confirmed bulk exchange CSV exports with date-range, record-count and scope checks; isolates stocks requiring review. |
| Feature engineering | Builds return, lag, momentum, volatility, range, volume and market-index features with chronological target isolation. |
| ML and baselines | Compares regression and classification models with statistical and directional baselines; preserves frozen model provenance. |
| Forecast governance | Separates prospective archived research forecasts from retrospective demonstrations, verifies provenance, and withholds unavailable results. |
| User workflow | Tkinter dashboard, searchable security catalogue, persistent watchlist, incremental stock preparation and one-click Windows launch. |

## Dashboard preview

![NSE Research desktop dashboard](assets/dashboard.png)

*Actual application interface populated exclusively with fictional demonstration data. No licensed market data or real forecasts are displayed.*

## Architecture

```mermaid
flowchart TD
    A["Local stock and index ZIP files"] --> D["Archive validation and controlled ingestion"]
    B["Exchange reference data and corporate actions"] --> E["Cross-source reconciliation"]
    C["Public historical reference data"] --> E
    D --> E
    E --> F{"Data and identity checks"}
    F -->|"Pass"| G["Immutable versioned market history"]
    F -->|"Fail or incomplete"| H["Stock review / hold affected output"]
    G --> I["Time-aware feature engineering"]
    I --> J["Statistical benchmark"]
    I --> K["Frozen experimental ML models"]
    J --> L["Forecast validation and classification"]
    K --> L
    L --> M["Versioned forecast archives and provenance"]
    M --> N["Local desktop research dashboard"]
    H --> N
```

## Project scale and verified milestones

These are development and validation pipeline measurements from the V1 development environment, not measures of trading performance.

- **14,832** original historical observations across **12** instruments in the validated core research dataset (10 equities and 2 index instruments).
- **2,800+** searchable security catalogue candidates; catalogue membership does not imply model validation or forecast eligibility.
- **142** columns in the operational inference table, including metadata; the number of inference columns is not a claim that all are model features.
- **4** operational market versions and **4** preserved core shadow-forecast sessions at the final December 2026 checkpoint.
- **4/4** selected watchlist securities displaying verified experimental outputs in the final desktop repeat-update test (1 prospective archive and 3 historical demonstrations).
- A repeat daily pipeline execution completed in **58.6 seconds** on the development machine, with exit code 0 and the execution lock released. This is one observed repeat run, not a performance guarantee.

## Modelling approach and evaluation

[View detailed model evaluation and benchmark comparisons](docs/model-evaluation.md).


The modelling workflow compares linear and ridge regression, tree-based models and direction classification against simpler statistical and directional baselines. Evaluation uses chronological splits rather than random shuffling, with separate target isolation, unseen-stock retrospective validation and prospective archive preservation.

Outputs include next-session open, high, low and close estimates, direction probabilities, and nominal close prediction intervals where validated. The interface distinguishes the statistical benchmark from the experimental ML output.

**Research finding:** early validation did not establish consistent ML superiority over the simpler benchmarks. The application therefore retains benchmark comparisons and explicitly distinguishes retrospective demonstrations from prospective experimental archives. No claim of profitable trading, guaranteed interval coverage or production forecast approval is made.

## Reliability and security

- No email integration, brokerage credentials, order placement or subscription API access.
- Local file selection with archive integrity checks and duplicate protection.
- Immutable historical prefixes and versioned evidence, with checksum verification.
- Stock-level failure isolation while preserving valid core outputs.
- Fail-closed display rules when data is stale, evidence is missing or forecast classification is invalid.
- Exclusive execution locking and persistent diagnostic logs.
- Isolated self-tests covering import validation, source recovery, historical continuity, update orchestration and interface safeguards.

## Technology stack

Python 3.12 · pandas · NumPy · scikit-learn · yfinance · Tkinter · SQLite (watchlist) · Parquet · Git · PowerShell

## Project status and next steps

Research V1 development is complete. Remaining work is independent deployment acceptance testing, further prospective evaluation over additional trading sessions, assessment of whether experimental models outperform benchmarks, and expansion of validated stock coverage.

## Run the synthetic dashboard

From the repository root, with Python 3.12 and Tkinter available:

```bash
python -m pip install pandas
python -B examples/synthetic_demo.py --self-test
python -B examples/synthetic_demo.py
```

This read-only UI demonstration uses entirely fictional data. It does not download or generate real forecasts. Full operational pipelines require private inputs and separately prepared model artifacts, which are not included.

## Public repository scope

This repository showcases the system design, research methodology, validation approach and engineering outcomes. Sanitised Python source is provided. Licensed market data, raw files, trained model artifacts, operational configuration, credentials and private Git history are not published. See [source scope](docs/source-scope.md). The application is an experimental research tool and does not execute trades.

**Author:** Dhruv Punjwani
