from pathlib import Path
from datetime import datetime, timezone
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from src.models.preprocessing import (
    apply_preprocessor,
)

from src.trading_calendar import (
    is_trading_session,
    next_trading_session,
)

from src.evaluation.final_model_training import (
    predict_stock_median,
    predict_volatility_range,
    predict_class_prior,
)

from src.evaluation.ensemble_experiments import (
    PRICE_NAMES,
    PROBABILITY_COLUMNS,
    normalize_probabilities,
    repair_ohlc,
    file_sha256,
    heading,
    require,
)

from src.evaluation.calibration_intervals import (
    apply_temperature,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_data"
)

INFERENCE_PATH = (
    MODEL_DATA_DIR
    / "latest_features.parquet"
)

BUNDLE_PATH = (
    PROJECT_ROOT
    / "models"
    / "final_evaluation"
    / "final_model_bundle.joblib"
)

EVALUATION_DIR = (
    MODEL_DATA_DIR
    / "final_evaluation"
)

LOCK_PATH = (
    EVALUATION_DIR
    / "final_evaluation_lock.json"
)

EVALUATION_MANIFEST_PATH = (
    EVALUATION_DIR
    / "final_evaluation_manifest.json"
)

INTERVAL_METRICS_PATH = (
    EVALUATION_DIR
    / "test_interval_metrics.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "forecasts"
    / "historical_snapshots"
)


# ============================================================
# MODEL LOADING AND VALIDATION
# ============================================================

def load_json(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        return json.load(handle)


def load_forecasting_bundle():

    lock = load_json(
        LOCK_PATH
    )

    evaluation = load_json(
        EVALUATION_MANIFEST_PATH
    )

    bundle_hash = file_sha256(
        BUNDLE_PATH
    )

    require(
        bundle_hash
        == lock["model_bundle_sha256"],
        "Model bundle checksum mismatch.",
    )

    require(
        bundle_hash
        == evaluation["model_bundle_sha256"],
        "Model bundle does not match evaluation.",
    )

    require(
        file_sha256(LOCK_PATH)
        == evaluation["configuration_lock_sha256"],
        "Evaluation configuration lock mismatch.",
    )

    require(
        evaluation["test_evaluated"] is True,
        "Final evaluation is incomplete.",
    )

    # Only load our locally generated model bundle.

    bundle = joblib.load(
        BUNDLE_PATH
    )

    require(
        bundle["features"]
        == lock["selected_features"],
        "Selected feature definitions changed.",
    )

    require(
        bundle["model_configurations"]
        == lock["model_configurations"],
        "Model configuration mismatch.",
    )

    require(
        bundle["point_forecast_strategy"]
        == lock["point_forecast_strategy"],
        "Point forecasting strategy changed.",
    )

    require(
        bundle["opening_ai_weight"]
        == lock["opening_ai_weight"],
        "Opening-price model weight changed.",
    )

    require(
        bundle["probability_ai_weight"]
        == lock["probability_ai_weight"],
        "Probability model weight changed.",
    )

    require(
        bundle["calibration"]["temperature"]
        == lock["calibration_temperature"],
        "Calibration temperature changed.",
    )

    require(
        len(bundle["features"]) == 32,
        "Incorrect model feature count.",
    )

    require(
        len(bundle["models"]) == 4,
        "Incorrect trained model count.",
    )

    require(
        evaluation["production_model_approved"]
        is False,
        "Unexpected production approval status.",
    )

    print("Model bundle integrity: PASSED")
    print("Configuration lock: VERIFIED")
    print("Held-out evaluation: VERIFIED")
    print("Model feature definitions: VERIFIED")
    print("Production approval: NOT GRANTED")

    return (
        bundle,
        bundle_hash,
        evaluation,
    )


# ============================================================
# INFERENCE DATA VALIDATION
# ============================================================

def load_inference_data(
    bundle,
):

    frame = pd.read_parquet(
        INFERENCE_PATH
    )

    frame["trading_date"] = (
        pd.to_datetime(
            frame["trading_date"]
        )
        .astype("datetime64[ms]")
    )

    require(
        not frame.empty,
        "Inference dataset is empty.",
    )

    require(
        not any(
            column.startswith("target_")
            for column in frame.columns
        ),
        "Future target columns found.",
    )

    require(
        not frame["ticker"]
        .isna()
        .any(),
        "Missing ticker identifiers.",
    )

    require(
        not frame["trading_date"]
        .isna()
        .any(),
        "Missing inference dates.",
    )

    require(
        not frame.duplicated(
            ["ticker"]
        ).any(),
        "Duplicate inference tickers.",
    )

    require(
        frame["trading_date"].nunique() == 1,
        "Inference dates are inconsistent.",
    )

    require(
        set(frame["ticker"])
        == set(bundle["training_universe"]),
        "Inference universe mismatch. "
        "Universe expansion is not enabled.",
    )

    candidates = bundle[
        "preprocessor"
    ]["candidate_features"]

    missing_columns = [
        feature
        for feature in candidates
        if feature not in frame.columns
    ]

    require(
        not missing_columns,
        f"Missing features: {missing_columns}",
    )

    close = pd.to_numeric(
        frame["close"],
        errors="raise",
    ).to_numpy(dtype=float)

    require(
        np.isfinite(close).all()
        and (close > 0).all(),
        "Invalid latest closing prices.",
    )

    atr = pd.to_numeric(
        frame["atr_pct_14"],
        errors="raise",
    ).to_numpy(dtype=float)

    require(
        np.isfinite(atr).all()
        and (atr > 0).all(),
        "Missing or invalid ATR values.",
    )

    frame = (
        frame
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    as_of_date = pd.Timestamp(
        frame["trading_date"].iloc[0]
    ).normalize()

    require(
        is_trading_session(
            as_of_date.date()
        ),
        "Inference date is not a trading session.",
    )

    forecast_session = pd.Timestamp(
        next_trading_session(
            as_of_date.date()
        )
    ).normalize()

    require(
        forecast_session > as_of_date,
        "Incorrect forecast session date.",
    )

    require(
        is_trading_session(
            forecast_session.date()
        ),
        "Forecast date is not a trading session.",
    )

    require(
        pd.Timestamp(
            bundle["latest_training_target_date"]
        ) <= as_of_date,
        "Model training extends beyond snapshot.",
    )

    require(
        pd.Timestamp(
            bundle["calibration"][
                "latest_calibration_target_date"
            ]
        ) <= as_of_date,
        "Calibration extends beyond snapshot.",
    )

    raw_values = frame[
        candidates
    ].apply(
        pd.to_numeric,
        errors="raise",
    ).to_numpy(dtype=float)

    missing_counts = (
        ~np.isfinite(raw_values)
    ).sum(axis=1)

    print(
        f"Inference records: "
        f"{len(frame):,}"
    )

    print(
        f"Raw candidate features: "
        f"{len(candidates)}"
    )

    print(
        f"Historical data date: "
        f"{as_of_date.date()}"
    )

    print(
        f"Next trading session: "
        f"{forecast_session.date()}"
    )

    print(
        "Non-finite raw candidate values:",
        int(missing_counts.sum()),
    )

    print("Stock universe validation: PASSED")
    print("Trading session validation: PASSED")
    print("Future target exclusion: PASSED")
    print("Source feature coverage: PASSED")

    return (
        frame,
        as_of_date,
        forecast_session,
        missing_counts,
    )


# ============================================================
# FROZEN FEATURE PREPROCESSING
# ============================================================

def preprocess_inference(
    frame,
    bundle,
):

    processed = apply_preprocessor(
        frame,
        bundle["preprocessor"],
    )

    features = bundle[
        "features"
    ]

    X = processed[
        features
    ].copy()

    require(
        len(X) == len(frame),
        "Inference row count changed.",
    )

    require(
        X.index.equals(
            frame.index
        ),
        "Inference row alignment failed.",
    )

    require(
        list(X.columns) == features,
        "Inference feature order mismatch.",
    )

    require(
        np.isfinite(
            X.to_numpy(dtype=float)
        ).all(),
        "Invalid transformed features.",
    )

    print(
        f"Transformed observations: "
        f"{len(X):,}"
    )

    print(
        f"Selected model features: "
        f"{len(features)}"
    )

    print("Frozen preprocessing: PASSED")
    print("Inference feature alignment: PASSED")

    return X


# ============================================================
# DEFAULT STATISTICAL PRICE FORECASTS
# ============================================================

def generate_benchmark_forecasts(
    frame,
    bundle,
):

    parameters = bundle[
        "benchmark_parameters"
    ]

    stock_median = predict_stock_median(
        frame,
        parameters,
    )

    volatility_range = (
        predict_volatility_range(
            frame,
            parameters,
        )
    )

    volatility_range, _, _ = (
        repair_ohlc(
            volatility_range,
            frame["close"],
        )
    )

    composite = np.column_stack([
        stock_median[:, 0],
        volatility_range[:, 1],
        stock_median[:, 2],
        np.zeros(len(frame)),
    ])

    returns, prices, repaired_rows = (
        repair_ohlc(
            composite,
            frame["close"],
        )
    )

    print(
        "Benchmark OHLC repaired rows:",
        repaired_rows,
    )

    print(
        "Statistical price forecasting: PASSED"
    )

    return returns, prices


# ============================================================
# EXPERIMENTAL AI PRICE FORECASTS
# ============================================================

def generate_experimental_prices(
    frame,
    X,
    bundle,
    benchmark_returns,
):

    models = bundle[
        "models"
    ]

    shallow = models[
        "random_forest_regressor__compact__shallow"
    ].predict(X)

    moderate = models[
        "random_forest_regressor__compact__moderate"
    ].predict(X)

    shallow, _, _ = repair_ohlc(
        shallow,
        frame["close"],
    )

    moderate, _, _ = repair_ohlc(
        moderate,
        frame["close"],
    )

    weights = bundle[
        "regression_ensemble_weights"
    ]

    ensemble = (
        weights["shallow"] * shallow
        + weights["moderate"] * moderate
    )

    ai_weight = bundle[
        "opening_ai_weight"
    ]

    experimental = (
        benchmark_returns.copy()
    )

    experimental[:, 0] = (
        ai_weight * ensemble[:, 0]
        + (1.0 - ai_weight)
        * benchmark_returns[:, 0]
    )

    returns, prices, repaired_rows = (
        repair_ohlc(
            experimental,
            frame["close"],
        )
    )

    print(
        "Experimental OHLC repaired rows:",
        repaired_rows,
    )

    print(
        "Experimental AI price forecasting: PASSED"
    )

    return returns, prices


# ============================================================
# DIRECTION PROBABILITIES
# ============================================================

def generate_direction_probabilities(
    frame,
    X,
    bundle,
):

    prior = normalize_probabilities(
        predict_class_prior(
            frame,
            bundle[
                "benchmark_parameters"
            ],
        )
    )

    models = bundle["models"]

    shallow_model = models[
        "random_forest_classifier__compact__shallow"
    ]

    moderate_model = models[
        "random_forest_classifier__compact__moderate"
    ]

    for model in [
        shallow_model,
        moderate_model,
    ]:

        np.testing.assert_array_equal(
            model.classes_,
            np.array([0, 1, 2]),
        )

    shallow = normalize_probabilities(
        shallow_model.predict_proba(X)
    )

    moderate = normalize_probabilities(
        moderate_model.predict_proba(X)
    )

    weights = bundle[
        "probability_ensemble_weights"
    ]

    ensemble = (
        weights["shallow"] * shallow
        + weights["moderate"] * moderate
    )

    ai_weight = bundle[
        "probability_ai_weight"
    ]

    experimental = normalize_probabilities(
        ai_weight * ensemble
        + (1.0 - ai_weight) * prior
    )

    calibrated = apply_temperature(
        experimental,
        bundle["calibration"][
            "temperature"
        ],
    )

    print(
        "Statistical class probabilities: PASSED"
    )

    print(
        "Experimental probability prediction: PASSED"
    )

    print(
        "Frozen temperature scaling: PASSED"
    )

    return prior, calibrated


# ============================================================
# EXPERIMENTAL PRICE INTERVALS
# ============================================================

def generate_experimental_intervals(
    frame,
    bundle,
    benchmark_returns,
    experimental_returns,
):

    close = frame[
        "close"
    ].to_numpy(dtype=float)

    calibration = bundle[
        "calibration"
    ]

    scale = np.maximum(
        benchmark_returns[:, 1]
        - benchmark_returns[:, 2],

        calibration[
            "range_scale_floor"
        ],
    )

    require(
        np.isfinite(scale).all()
        and (scale > 0).all(),
        "Invalid interval scale.",
    )

    interval_values = {}

    for parameters in calibration[
        "interval_quantiles"
    ]:

        target = parameters[
            "target"
        ]

        coverage = parameters[
            "nominal_coverage"
        ]

        quantile = float(
            parameters["quantile"]
        )

        require(
            parameters["method"]
            == "range_scaled_residual",
            "Unexpected interval method.",
        )

        require(
            quantile >= 0
            and np.isfinite(quantile),
            "Invalid interval quantile.",
        )

        index = PRICE_NAMES.index(
            target
        )

        predicted_return = (
            experimental_returns[:, index]
        )

        half_width = (
            quantile * scale
        )

        lower_return = np.maximum(
            predicted_return - half_width,
            -0.99,
        )

        upper_return = (
            predicted_return
            + half_width
        )

        lower_price = (
            close * (1.0 + lower_return)
        )

        upper_price = (
            close * (1.0 + upper_return)
        )

        point_price = (
            close
            * (1.0 + predicted_return)
        )

        require(
            (
                (lower_price > 0)
                & (lower_price <= point_price)
                & (upper_price >= point_price)
            ).all(),
            "Invalid interval boundaries.",
        )

        level = int(
            round(coverage * 100)
        )

        prefix = (
            f"experimental_nominal_"
            f"{level}_{target}"
        )

        interval_values[
            f"{prefix}_lower"
        ] = lower_price

        interval_values[
            f"{prefix}_upper"
        ] = upper_price

    require(
        len(interval_values) == 16,
        "Unexpected interval output count.",
    )

    for target in PRICE_NAMES:

        lower_80 = interval_values[
            f"experimental_nominal_80_{target}_lower"
        ]

        upper_80 = interval_values[
            f"experimental_nominal_80_{target}_upper"
        ]

        lower_90 = interval_values[
            f"experimental_nominal_90_{target}_lower"
        ]

        upper_90 = interval_values[
            f"experimental_nominal_90_{target}_upper"
        ]

        require(
            (
                (lower_90 <= lower_80)
                & (upper_90 >= upper_80)
            ).all(),
            "Prediction intervals are not nested.",
        )

    print(
        "Experimental interval boundaries: PASSED"
    )

    print(
        "Nested interval consistency: PASSED"
    )

    print(
        "Interval reliability: NOT APPROVED"
    )

    return interval_values


# ============================================================
# FORECAST OUTPUT CONSTRUCTION
# ============================================================

def build_forecast_output(
    frame,
    as_of_date,
    forecast_session,
    missing_counts,
    bundle_hash,
    benchmark_prices,
    experimental_prices,
    prior_probabilities,
    experimental_probabilities,
    intervals,
):

    generated_at = datetime.now(
        timezone.utc
    ).isoformat()

    output = pd.DataFrame({
        "ticker":
            frame["ticker"],

        "data_as_of":
            str(as_of_date.date()),

        "forecast_session":
            str(forecast_session.date()),

        "generated_at_utc":
            generated_at,

        "reference_close":
            frame["close"],

        "forecast_mode":
            "historical_snapshot",

        "forecast_status":
            "demonstration_only",

        "default_method":
            "statistical_benchmark",

        "experimental_ai_approved":
            False,

        "prediction_intervals_approved":
            False,

        "missing_raw_candidate_values":
            missing_counts,

        "model_bundle_sha256":
            bundle_hash,
    })

    for index, target in enumerate(
        PRICE_NAMES
    ):

        output[
            f"benchmark_{target}"
        ] = benchmark_prices[:, index]

        output[
            f"experimental_{target}"
        ] = experimental_prices[:, index]

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):

        output[
            f"benchmark_{column}"
        ] = prior_probabilities[:, index]

        output[
            f"experimental_{column}"
        ] = experimental_probabilities[:, index]

    for name, values in intervals.items():

        output[name] = values

    require(
        len(output) == len(frame),
        "Forecast output record count mismatch.",
    )

    require(
        not output.duplicated(
            ["ticker", "forecast_session"]
        ).any(),
        "Duplicate forecast records.",
    )

    require(
        (
            output["forecast_status"]
            == "demonstration_only"
        ).all(),
        "Invalid historical forecast status.",
    )

    numeric_columns = (
        output.select_dtypes(
            include=[np.number]
        )
    )

    require(
        np.isfinite(
            numeric_columns.to_numpy(
                dtype=float
            )
        ).all(),
        "Non-finite forecast output.",
    )

    print("Forecast completeness: PASSED")
    print("Forecast uniqueness: PASSED")
    print("Numeric forecast validation: PASSED")

    return output


# ============================================================
# SAVE FORECAST RESULTS
# ============================================================

def save_forecasts(
    forecasts,
    as_of_date,
    forecast_session,
    source_hash,
    bundle_hash,
    evaluation,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        f"forecast_snapshot_"
        f"{as_of_date.date()}"
    )

    csv_path = (
        OUTPUT_DIR / f"{filename}.csv"
    )

    parquet_path = (
        OUTPUT_DIR / f"{filename}.parquet"
    )

    manifest_path = (
        OUTPUT_DIR / f"{filename}.json"
    )

    temporary_parquet = (
        OUTPUT_DIR
        / f"{filename}.tmp.parquet"
    )

    forecasts.to_parquet(
        temporary_parquet,
        index=False,
    )

    restored = pd.read_parquet(
        temporary_parquet
    )

    pd.testing.assert_frame_equal(
        forecasts.reset_index(drop=True),
        restored.reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )

    temporary_parquet.replace(
        parquet_path
    )

    forecasts.to_csv(
        csv_path,
        index=False,
    )

    historical_interval_metrics = (
        pd.read_csv(
            INTERVAL_METRICS_PATH
        )[
            [
                "target",
                "nominal_coverage",
                "observed_coverage_pct",
            ]
        ]
        .to_dict(orient="records")
    )

    manifest = {
        "forecast_mode":
            "historical_snapshot",

        "forecast_status":
            "demonstration_only",

        "data_as_of":
            str(as_of_date.date()),

        "forecast_session":
            str(forecast_session.date()),

        "records":
            len(forecasts),

        "model_bundle_sha256":
            bundle_hash,

        "inference_source_sha256":
            source_hash,

        "default_forecast_method":
            "statistical_benchmark",

        "experimental_ai_approved":
            False,

        "prediction_intervals_approved":
            False,

        "production_model_approved":
            evaluation[
                "production_model_approved"
            ],

        "historical_interval_test_coverage":
            historical_interval_metrics,

        "prospective_forecast":
            False,

        "live_data_verified":
            False,

        "model_retrained":
            False,

        "test_dataset_accessed":
            False,

        "warnings": [
            "Historical demonstration only.",
            "Not a current or prospective forecast.",
            "AI predictive advantage is unconfirmed.",
            "Nominal prediction intervals "
            "underperformed held-out coverage targets.",
        ],
    }

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            manifest,
            handle,
            indent=4,
        )

    print(f"{csv_path.name}: saved")
    print(f"{parquet_path.name}: saved and verified")
    print(f"{manifest_path.name}: saved")


# ============================================================
# MAIN FORECASTING PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Historical snapshot forecasting engine"
        )
    )

    parser.add_argument(
        "--historical-snapshot",
        action="store_true",
        help=(
            "Generate an explicitly labelled "
            "historical demonstration forecast."
        ),
    )

    args = parser.parse_args()

    if not args.historical_snapshot:

        parser.error(
            "Live forecasting is not yet enabled. "
            "Use --historical-snapshot."
        )

    heading(
        "PRODUCTION FORECASTING ENGINE "
        "- HISTORICAL SNAPSHOT MODE"
    )

    source_hash = file_sha256(
        INFERENCE_PATH
    )

    (
        bundle,
        bundle_hash,
        evaluation,
    ) = load_forecasting_bundle()

    heading("INFERENCE DATA VALIDATION")

    (
        frame,
        as_of_date,
        forecast_session,
        missing_counts,
    ) = load_inference_data(
        bundle
    )

    heading("FROZEN FEATURE PREPROCESSING")

    X = preprocess_inference(
        frame,
        bundle,
    )

    heading("DEFAULT STATISTICAL FORECASTS")

    (
        benchmark_returns,
        benchmark_prices,
    ) = generate_benchmark_forecasts(
        frame,
        bundle,
    )

    heading("EXPERIMENTAL AI FORECASTS")

    (
        experimental_returns,
        experimental_prices,
    ) = generate_experimental_prices(
        frame,
        X,
        bundle,
        benchmark_returns,
    )

    heading("DIRECTION PROBABILITIES")

    (
        prior_probabilities,
        experimental_probabilities,
    ) = generate_direction_probabilities(
        frame,
        X,
        bundle,
    )

    heading("EXPERIMENTAL PREDICTION INTERVALS")

    intervals = generate_experimental_intervals(
        frame,
        bundle,
        benchmark_returns,
        experimental_returns,
    )

    heading("FINAL FORECAST VALIDATION")

    forecasts = build_forecast_output(
        frame=frame,
        as_of_date=as_of_date,
        forecast_session=forecast_session,
        missing_counts=missing_counts,
        bundle_hash=bundle_hash,
        benchmark_prices=benchmark_prices,
        experimental_prices=experimental_prices,
        prior_probabilities=prior_probabilities,
        experimental_probabilities=experimental_probabilities,
        intervals=intervals,
    )

    require(
        source_hash
        == file_sha256(INFERENCE_PATH),
        "Inference dataset changed.",
    )

    require(
        bundle_hash
        == file_sha256(BUNDLE_PATH),
        "Model bundle changed.",
    )

    heading("DEFAULT STATISTICAL PRICE FORECASTS")

    print(
        forecasts[
            [
                "ticker",
                "reference_close",
                "benchmark_open",
                "benchmark_high",
                "benchmark_low",
                "benchmark_close",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    heading("EXPERIMENTAL AI PRICE FORECASTS")

    print(
        forecasts[
            [
                "ticker",
                "experimental_open",
                "experimental_high",
                "experimental_low",
                "experimental_close",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    heading("EXPERIMENTAL DIRECTION PROBABILITIES")

    print(
        forecasts[
            [
                "ticker",
                "experimental_probability_bearish",
                "experimental_probability_sideways",
                "experimental_probability_bullish",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    heading("EXPERIMENTAL NOMINAL 90% CLOSE RANGES")

    print(
        forecasts[
            [
                "ticker",
                "experimental_close",
                "experimental_nominal_90_close_lower",
                "experimental_nominal_90_close_upper",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print(
        "\nWARNING: These experimental ranges "
        "did not achieve nominal coverage "
        "during held-out testing."
    )

    heading("SAVING HISTORICAL FORECASTS")

    save_forecasts(
        forecasts,
        as_of_date,
        forecast_session,
        source_hash,
        bundle_hash,
        evaluation,
    )

    heading("FINAL SUMMARY")

    print(
        f"Stocks forecast: "
        f"{len(forecasts)}"
    )

    print(
        f"Historical data as of: "
        f"{as_of_date.date()}"
    )

    print(
        f"Forecast trading session: "
        f"{forecast_session.date()}"
    )

    print(
        "Default methodology: "
        "STATISTICAL BENCHMARK"
    )

    print(
        "AI prediction status: EXPERIMENTAL"
    )

    print(
        "Prediction interval status: EXPERIMENTAL"
    )

    print("Frozen model inference: PASSED")
    print("Trading calendar validation: PASSED")
    print("OHLC consistency: PASSED")
    print("Probability consistency: PASSED")
    print("Model retraining: NOT PERFORMED")
    print("Held-out test access: NOT PERFORMED")
    print("Live data verification: NOT PERFORMED")
    print("Forecast status: HISTORICAL DEMONSTRATION")
    print("Production approval: NOT GRANTED")

    print(
        f"Results saved to: {OUTPUT_DIR}"
    )

    print(
        "\nFORECASTING ENGINE "
        "HISTORICAL SNAPSHOT: PASSED"
    )


if __name__ == "__main__":
    main()