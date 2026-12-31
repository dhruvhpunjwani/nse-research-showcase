# Public source scope

This is a source-only portfolio snapshot of the V1 research application, not the private operational installation or its Git history.

- Python modules are exported from the tagged V1 source snapshot. A small number of self-test fixture values and artifact identifiers have been replaced with fictional examples.
- Raw licensed market files, datasets, models, databases, watchlist contents, logs, configuration and forecast archives are deliberately excluded.
- The operational pipelines require separately obtained and validated inputs and configuration; the public source is not an installed forecasting service and must not be used as one.
- Full pipeline/model performance cannot be reproduced from the public bundle alone. See [model evaluation](model-evaluation.md) for aggregate initial validation results.
- The synthetic example uses the actual UI with fictional values, does not call the real ingestion or forecasting services, and requires only Python with Tkinter and pandas.

The application is experimental, not production-approved and does not execute trades.
