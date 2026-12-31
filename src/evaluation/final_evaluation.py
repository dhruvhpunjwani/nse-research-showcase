from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd

from src.models.preprocessing import (
    apply_preprocessor,
)

from src.evaluation.final_model_training import (
    BUNDLE_PATH,
    LOCK_PATH,
    OUTPUT_DIR,
    MODEL_DATA_DIR,
    PROJECT_ROOT,
    get_source_hashes,
    predict_stock_median,
    predict_volatility_range,
    predict_class_prior,
    load_json,
    save_json,
)

from src.evaluation.ensemble_experiments import (
    PRICE_NAMES,
    PROBABILITY_COLUMNS,
    KEY_COLUMNS,
    repair_ohlc,
    normalize_probabilities,
    calculate_regression_metrics,
    classify_direction,
    file_sha256,
    heading,
    require,
)

from src.evaluation.calibration_intervals import (
    apply_temperature,
    aggregate_probability_metrics,
    aggregate_interval_metrics,
    build_interval_output,
    save_verified_parquet,
)


# ============================================================
# CONFIGURATION
# ============================================================

SPLIT_DIR = MODEL_DATA_DIR / "splits"

TEST_PATH = SPLIT_DIR / "test.parquet"

SPLIT_MANIFEST_PATH = (
    SPLIT_DIR / "split_manifest.json"
)

STARTED_PATH = (
    OUTPUT_DIR / "test_evaluation_started.json"
)

RESULT_MANIFEST_PATH = (
    OUTPUT_DIR / "final_evaluation_manifest.json"
)

EXPECTED_TEST_RECORDS = 1860

EXPECTED_TEST_SESSIONS = 186

EXPECTED_STOCKS = 10

BOOTSTRAP_REPLICATIONS = 3000

BOOTSTRAP_BLOCK_LENGTH = 10

RANDOM_SEED = 42

NUMERICAL_TOLERANCE = 1e-10

EPSILON = 1e-15


# ============================================================
# FROZEN MODEL VALIDATION
# ============================================================

def load_frozen_bundle():

    require(
        not STARTED_PATH.exists(),
        "Held-out evaluation has already started. "
        "Do not repeat or modify the evaluation.",
    )

    require(
        not RESULT_MANIFEST_PATH.exists(),
        "A final evaluation report already exists.",
    )

    lock = load_json(
        LOCK_PATH
    )

    require(
        lock["held_out_test_accessed"] is False,
        "Invalid evaluation lock status.",
    )

    require(
        file_sha256(BUNDLE_PATH)
        == lock["model_bundle_sha256"],
        "Frozen model bundle has changed.",
    )

    require(
        get_source_hashes()
        == lock["evaluation_source_hashes"],
        "Development evaluation sources changed.",
    )

    for filename, expected_hash in (
        lock["development_source_hashes"].items()
    ):

        require(
            file_sha256(
                SPLIT_DIR / filename
            )
            == expected_hash,
            f"Development source changed: {filename}",
        )

    bundle = joblib.load(
        BUNDLE_PATH
    )

    require(
        bundle["training_records"] == 10470,
        "Unexpected training record count.",
    )

    require(
        bundle["features"]
        == lock["selected_features"],
        "Frozen feature definitions changed.",
    )

    require(
        bundle["model_configurations"]
        == lock["model_configurations"],
        "Frozen model configurations changed.",
    )

    require(
        len(bundle["models"]) == 4,
        "Unexpected trained estimator count.",
    )

    require(
        len(bundle["features"]) == 32,
        "Unexpected selected feature count.",
    )

    require(
        bundle["calibration"]["temperature"]
        == lock["calibration_temperature"],
        "Frozen calibration temperature changed.",
    )

    require(
        bundle["probability_ai_weight"]
        == lock["probability_ai_weight"],
        "Frozen probability weight changed.",
    )

    require(
        bundle["opening_ai_weight"]
        == lock["opening_ai_weight"],
        "Frozen regression weight changed.",
    )

    require(
        bundle["point_forecast_strategy"]
        == lock["point_forecast_strategy"],
        "Frozen forecasting strategy changed.",
    )

    print("Frozen model bundle integrity: PASSED")
    print("Development source integrity: PASSED")
    print("Frozen configurations: VERIFIED")
    print("Frozen calibration parameters: VERIFIED")

    return bundle, lock


# ============================================================
# HELD-OUT TEST ACCESS
# ============================================================

def mark_test_evaluation_started():

    marker = {
        "status":
            "held_out_evaluation_started",

        "started_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "model_bundle_sha256":
            file_sha256(BUNDLE_PATH),

        "configuration_lock_sha256":
            file_sha256(LOCK_PATH),
    }

    with STARTED_PATH.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            marker,
            handle,
            indent=4,
        )

    print("One-time evaluation marker: CREATED")


def load_held_out_data(bundle):

    split_manifest = load_json(
        SPLIT_MANIFEST_PATH
    )

    require(
        split_manifest["test_evaluated"]
        is False,
        "Original test isolation not confirmed.",
    )

    test_hash = file_sha256(
        TEST_PATH
    )

    test = pd.read_parquet(
        TEST_PATH
    )

    for column in [
        "trading_date",
        "target_date",
    ]:

        test[column] = (
            pd.to_datetime(
                test[column]
            )
            .astype("datetime64[ms]")
        )

    test = (
        test.sort_values([
            "trading_date",
            "ticker",
        ])
        .reset_index(drop=True)
    )

    require(
        len(test) == EXPECTED_TEST_RECORDS,
        "Incorrect held-out record count.",
    )

    require(
        test["trading_date"].nunique()
        == EXPECTED_TEST_SESSIONS,
        "Incorrect held-out session count.",
    )

    require(
        test["ticker"].nunique()
        == EXPECTED_STOCKS,
        "Incorrect held-out stock count.",
    )

    require(
        set(test["ticker"])
        == set(bundle["training_universe"]),
        "Held-out universe mismatch.",
    )

    require(
        not test.duplicated([
            "ticker",
            "trading_date",
        ]).any(),
        "Duplicate held-out observations.",
    )

    require(
        (
            test.groupby("trading_date")
            .size()
            == EXPECTED_STOCKS
        ).all(),
        "Incomplete held-out daily coverage.",
    )

    test_start = test[
        "trading_date"
    ].min()

    latest_training_target = pd.Timestamp(
        bundle[
            "latest_training_target_date"
        ]
    )

    latest_calibration_target = pd.Timestamp(
        bundle["calibration"][
            "latest_calibration_target_date"
        ]
    )

    require(
        latest_training_target < test_start,
        "Training/test chronology violation.",
    )

    require(
        latest_calibration_target < test_start,
        "Calibration/test chronology violation.",
    )

    require(
        (
            test["target_date"]
            > test["trading_date"]
        ).all(),
        "Invalid held-out target dates.",
    )

    require(
        (
            test["close"] > 0
        ).all(),
        "Nonpositive reference prices.",
    )

    for target in PRICE_NAMES:

        require(
            np.isfinite(
                test[
                    f"target_{target}_return"
                ].to_numpy(dtype=float)
            ).all(),
            "Invalid held-out returns.",
        )

        require(
            (
                test[f"target_{target}"] > 0
            ).all(),
            "Invalid held-out target prices.",
        )

    expected_direction = classify_direction(
        test["target_close_return"],
        bundle["sideways_threshold"],
    )

    np.testing.assert_array_equal(
        expected_direction,
        test["target_direction"].to_numpy(),
    )

    test_metadata = (
        split_manifest.get("splits", {})
    )

    if isinstance(test_metadata, dict):

        test_metadata = test_metadata.get(
            "test",
            {},
        )

    else:

        test_metadata = {}

    original_test_hash_verified = False

    if isinstance(test_metadata, dict):

        for key in [
            "sha256",
            "file_sha256",
            "output_sha256",
        ]:

            expected_hash = test_metadata.get(
                key
            )

            if (
                isinstance(expected_hash, str)
                and len(expected_hash) == 64
            ):

                require(
                    test_hash == expected_hash,
                    "Original test checksum mismatch.",
                )

                original_test_hash_verified = True

    # If the split manifest did not store a test
    # checksum, verify the test rows against the
    # original hashed labelled dataset.

    if not original_test_hash_verified:

        source_path = (
            MODEL_DATA_DIR
            / "training_dataset.parquet"
        )

        expected_source_hash = (
            split_manifest.get(
                "source_sha256"
            )
        )

        if (
            isinstance(
                expected_source_hash,
                str,
            )
            and len(expected_source_hash) == 64
            and source_path.exists()
        ):

            require(
                file_sha256(source_path)
                == expected_source_hash,
                "Original labelled source changed.",
            )

            source = pd.read_parquet(
                source_path,
                columns=test.columns.tolist(),
            )

            for column in [
                "trading_date",
                "target_date",
            ]:

                source[column] = (
                    pd.to_datetime(
                        source[column]
                    )
                    .astype("datetime64[ms]")
                )

            source = (
                source.loc[
                    source["trading_date"].isin(
                        test["trading_date"]
                    )
                ]
                .sort_values([
                    "trading_date",
                    "ticker",
                ])
                .reset_index(drop=True)
            )

            pd.testing.assert_frame_equal(
                source[test.columns],
                test,
                check_dtype=False,
                check_exact=True,
            )

            original_test_hash_verified = True

            print(
                "Original labelled source "
                "reconciliation: PASSED"
            )

    print(
        f"Held-out observations: "
        f"{len(test):,}"
    )

    print(
        f"Held-out trading sessions: "
        f"{test['trading_date'].nunique()}"
    )

    print(
        f"Test start: "
        f"{test_start.date()}"
    )

    print(
        f"Test end: "
        f"{test['trading_date'].max().date()}"
    )

    print("Training/test chronology: PASSED")
    print("Calibration/test chronology: PASSED")
    print("Target integrity: PASSED")

    if original_test_hash_verified:

        print(
            "Original test provenance: VERIFIED"
        )

    else:

        print(
            "Original test provenance: "
            "independent original checksum unavailable; "
            "current test checksum recorded"
        )

    # Use fold 0 only as a structural identifier.
    # This dataset is not a walk-forward fold.

    test["fold"] = 0

    return (
        test,
        test_hash,
        original_test_hash_verified,
    )


# ============================================================
# FROZEN PREPROCESSING
# ============================================================

def preprocess_test(
    test,
    bundle,
):

    feature_input = test.drop(
        columns=[
            column
            for column in test.columns
            if column.startswith(
                "target_"
            )
        ]
    )

    require(
        not any(
            column.startswith("target_")
            for column in feature_input.columns
        ),
        "Target leakage into preprocessing.",
    )

    processed = apply_preprocessor(
        feature_input,
        bundle["preprocessor"],
    )

    X_test = processed[
        bundle["features"]
    ]

    require(
        len(X_test) == len(test),
        "Test preprocessing record count changed.",
    )

    require(
        X_test.index.equals(test.index),
        "Test feature row alignment failed.",
    )

    require(
        list(X_test.columns)
        == bundle["features"],
        "Test feature order mismatch.",
    )

    require(
        np.isfinite(
            X_test.to_numpy(dtype=float)
        ).all(),
        "Non-finite test features.",
    )

    print("Frozen preprocessing: PASSED")
    print("Unlabelled feature transformation: PASSED")
    print("Test feature alignment: PASSED")

    return X_test


# ============================================================
# REGRESSION PREDICTIONS
# ============================================================

def make_regression_output(
    test,
    returns,
    model_name,
    kind,
    threshold,
):

    columns = KEY_COLUMNS + [
        "close",
        "target_direction",
    ] + [
        f"target_{target}"
        for target in PRICE_NAMES
    ] + [
        f"target_{target}_return"
        for target in PRICE_NAMES
    ]

    output = test[columns].copy()

    repaired, prices, repaired_rows = (
        repair_ohlc(
            returns,
            test["close"],
        )
    )

    output["model"] = model_name
    output["kind"] = kind

    for index, target in enumerate(
        PRICE_NAMES
    ):

        output[
            f"raw_predicted_{target}_return"
        ] = returns[:, index]

        output[
            f"predicted_{target}_return"
        ] = repaired[:, index]

        output[
            f"predicted_{target}"
        ] = prices[:, index]

    output["predicted_direction"] = (
        classify_direction(
            repaired[:, 3],
            threshold,
        )
    )

    print(
        f"{model_name}: "
        f"{repaired_rows} OHLC repaired rows"
    )

    return output, repaired


def generate_regression_predictions(
    test,
    X_test,
    bundle,
):

    parameters = bundle[
        "benchmark_parameters"
    ]

    stock_median = predict_stock_median(
        test,
        parameters,
    )

    volatility_range = (
        predict_volatility_range(
            test,
            parameters,
        )
    )

    volatility_range, _, _ = (
        repair_ohlc(
            volatility_range,
            test["close"],
        )
    )

    composite = np.column_stack([
        stock_median[:, 0],
        volatility_range[:, 1],
        stock_median[:, 2],
        np.zeros(len(test)),
    ])

    benchmark_output, composite = (
        make_regression_output(
            test,
            composite,
            "composite_benchmark",
            "benchmark",
            bundle["sideways_threshold"],
        )
    )

    models = bundle["models"]

    shallow = models[
        "random_forest_regressor__compact__shallow"
    ].predict(X_test)

    moderate = models[
        "random_forest_regressor__compact__moderate"
    ].predict(X_test)

    shallow, _, _ = repair_ohlc(
        shallow,
        test["close"],
    )

    moderate, _, _ = repair_ohlc(
        moderate,
        test["close"],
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

    final_returns = composite.copy()

    final_returns[:, 0] = (
        ai_weight * ensemble[:, 0]
        + (1.0 - ai_weight)
        * composite[:, 0]
    )

    final_output, _ = make_regression_output(
        test,
        final_returns,
        "final_hybrid_forecast",
        "ensemble",
        bundle["sideways_threshold"],
    )

    final_output["expected_range_scale"] = (
        np.maximum(
            composite[:, 1]
            - composite[:, 2],

            bundle["calibration"][
                "range_scale_floor"
            ],
        )
    )

    predictions = pd.concat(
        [
            benchmark_output,
            final_output,
        ],
        ignore_index=True,
    )

    require(
        len(predictions) == 3720,
        "Incorrect regression prediction count.",
    )

    return (
        predictions,
        benchmark_output,
        final_output,
    )


# ============================================================
# DIRECTION PROBABILITY PREDICTIONS
# ============================================================

def make_probability_output(
    test,
    name,
    probabilities,
):

    probabilities = (
        normalize_probabilities(
            probabilities
        )
    )

    output = test[
        KEY_COLUMNS + [
            "target_direction",
        ]
    ].copy()

    output["model"] = name

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):

        output[column] = probabilities[:, index]

    output["predicted_direction"] = (
        probabilities.argmax(axis=1)
    )

    return output


def generate_probability_predictions(
    test,
    X_test,
    bundle,
):

    prior = normalize_probabilities(
        predict_class_prior(
            test,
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
        shallow_model.predict_proba(
            X_test
        )
    )

    moderate = normalize_probabilities(
        moderate_model.predict_proba(
            X_test
        )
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

    hybrid = normalize_probabilities(
        ai_weight * ensemble
        + (1.0 - ai_weight) * prior
    )

    calibrated = apply_temperature(
        hybrid,
        bundle["calibration"][
            "temperature"
        ],
    )

    outputs = [
        make_probability_output(
            test,
            "training_class_prior",
            prior,
        ),

        make_probability_output(
            test,
            "hybrid_probability_25__uncalibrated",
            hybrid,
        ),

        make_probability_output(
            test,
            "hybrid_probability_25__calibrated",
            calibrated,
        ),
    ]

    predictions = pd.concat(
        outputs,
        ignore_index=True,
    )

    require(
        len(predictions) == 5580,
        "Incorrect probability prediction count.",
    )

    print("Frozen probability prediction: PASSED")
    print("Frozen temperature scaling: PASSED")

    return predictions


# ============================================================
# PREDICTION INTERVALS
# ============================================================

def generate_prediction_intervals(
    forecast,
    bundle,
):

    outputs = []

    mask = np.ones(
        len(forecast),
        dtype=bool,
    )

    for parameters in bundle[
        "calibration"
    ]["interval_quantiles"]:

        output = build_interval_output(
            forecast=forecast,
            mask=mask,
            target=parameters["target"],
            method=parameters["method"],
            coverage=parameters[
                "nominal_coverage"
            ],
            quantile=parameters["quantile"],
        )

        outputs.append(output)

    predictions = pd.concat(
        outputs,
        ignore_index=True,
    )

    require(
        len(predictions) == 14880,
        "Incorrect prediction interval count.",
    )

    print("Frozen prediction intervals: PASSED")

    return predictions


# ============================================================
# BENCHMARK COMPARISON
# ============================================================

def compare_regression_metrics(
    regression_metrics,
):

    benchmark = regression_metrics.loc[
        regression_metrics["model"]
        == "composite_benchmark"
    ].set_index("target")

    candidate = regression_metrics.loc[
        regression_metrics["model"]
        == "final_hybrid_forecast"
    ].set_index("target")

    results = []

    for target in PRICE_NAMES:

        benchmark_mae = float(
            benchmark.loc[
                target,
                "return_mae_bps",
            ]
        )

        candidate_mae = float(
            candidate.loc[
                target,
                "return_mae_bps",
            ]
        )

        difference = (
            benchmark_mae
            - candidate_mae
        )

        results.append({
            "target": target,

            "benchmark_return_mae_bps":
                benchmark_mae,

            "model_return_mae_bps":
                candidate_mae,

            "improvement_bps":
                difference,

            "improvement_pct":
                100 * difference / benchmark_mae
                if benchmark_mae > 0
                else np.nan,

            "beats_benchmark":
                bool(
                    difference
                    > NUMERICAL_TOLERANCE
                ),
        })

    return pd.DataFrame(results)


# ============================================================
# PAIRED HELD-OUT BOOTSTRAP
# ============================================================

def generate_bootstrap_weights(
    sessions,
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    block_length = BOOTSTRAP_BLOCK_LENGTH

    blocks_needed = int(
        np.ceil(
            sessions / block_length
        )
    )

    weights = np.zeros(
        (
            BOOTSTRAP_REPLICATIONS,
            sessions,
        ),
        dtype=np.int16,
    )

    for index in range(
        BOOTSTRAP_REPLICATIONS
    ):

        starts = rng.integers(
            0,
            sessions - block_length + 1,
            size=blocks_needed,
        )

        sampled = (
            starts[:, None]
            + np.arange(block_length)
        ).reshape(-1)[:sessions]

        weights[index] = np.bincount(
            sampled,
            minlength=sessions,
        )

    require(
        (
            weights.sum(axis=1)
            == sessions
        ).all(),
        "Bootstrap sample length mismatch.",
    )

    return weights


def bootstrap_improvement(
    daily_difference,
    weights,
    metric,
):

    daily_difference = np.asarray(
        daily_difference,
        dtype=float,
    )

    require(
        len(daily_difference)
        == EXPECTED_TEST_SESSIONS,
        "Incorrect bootstrap session count.",
    )

    bootstrap = (
        weights @ daily_difference
    ) / len(daily_difference)

    lower, upper = np.quantile(
        bootstrap,
        [0.0125, 0.9875],
    )

    observed = float(
        daily_difference.mean()
    )

    if lower > NUMERICAL_TOLERANCE:

        interpretation = (
            "positive_interval"
        )

    elif upper < -NUMERICAL_TOLERANCE:

        interpretation = (
            "negative_interval"
        )

    else:

        interpretation = "inconclusive"

    return {
        "metric": metric,

        "observed_improvement":
            observed,

        "ci_lower_97_5":
            float(lower),

        "ci_upper_97_5":
            float(upper),

        "interpretation":
            interpretation,

        "confirmed_improvement":
            bool(
                observed
                > NUMERICAL_TOLERANCE
                and lower
                > NUMERICAL_TOLERANCE
            ),
    }


def run_primary_comparisons(
    benchmark,
    forecast,
    probability_predictions,
):

    opening_actual = forecast[
        "target_open_return"
    ].to_numpy(dtype=float)

    opening_benchmark_loss = (
        10000 * np.abs(
            benchmark[
                "predicted_open_return"
            ].to_numpy(dtype=float)
            - opening_actual
        )
    )

    opening_model_loss = (
        10000 * np.abs(
            forecast[
                "predicted_open_return"
            ].to_numpy(dtype=float)
            - opening_actual
        )
    )

    opening_daily = (
        pd.DataFrame({
            "trading_date":
                forecast["trading_date"],

            "difference":
                opening_benchmark_loss
                - opening_model_loss,
        })
        .groupby("trading_date")[
            "difference"
        ]
        .mean()
        .sort_index()
    )

    prior = (
        probability_predictions.loc[
            probability_predictions["model"]
            == "training_class_prior"
        ]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    calibrated = (
        probability_predictions.loc[
            probability_predictions["model"]
            == "hybrid_probability_25__calibrated"
        ]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        prior[
            KEY_COLUMNS + ["target_direction"]
        ],

        calibrated[
            KEY_COLUMNS + ["target_direction"]
        ],

        check_exact=True,
    )

    actual = calibrated[
        "target_direction"
    ].to_numpy(dtype=int)

    prior_probabilities = prior[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    model_probabilities = calibrated[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    rows = np.arange(len(actual))

    prior_loss = -np.log(
        np.clip(
            prior_probabilities[
                rows,
                actual,
            ],
            EPSILON,
            1.0,
        )
    )

    model_loss = -np.log(
        np.clip(
            model_probabilities[
                rows,
                actual,
            ],
            EPSILON,
            1.0,
        )
    )

    probability_daily = (
        pd.DataFrame({
            "trading_date":
                calibrated["trading_date"],

            "difference":
                prior_loss - model_loss,
        })
        .groupby("trading_date")[
            "difference"
        ]
        .mean()
        .sort_index()
    )

    require(
        opening_daily.index.equals(
            probability_daily.index
        ),
        "Primary comparison date mismatch.",
    )

    weights = generate_bootstrap_weights(
        EXPECTED_TEST_SESSIONS
    )

    return pd.DataFrame([
        bootstrap_improvement(
            opening_daily,
            weights,
            "opening_return_mae_bps",
        ),

        bootstrap_improvement(
            probability_daily,
            weights,
            "direction_log_loss",
        ),
    ])


# ============================================================
# STOCK-LEVEL EVALUATION
# ============================================================

def calculate_ticker_metrics(
    regression_predictions,
    probability_predictions,
):

    regression_results = []
    probability_results = []

    for ticker, group in (
        regression_predictions.groupby(
            "ticker"
        )
    ):

        metrics = (
            calculate_regression_metrics(
                group
            )
        )

        metrics.insert(
            0,
            "ticker",
            ticker,
        )

        regression_results.append(metrics)

    for ticker, group in (
        probability_predictions.groupby(
            "ticker"
        )
    ):

        metrics = (
            aggregate_probability_metrics(
                group
            )
        )

        metrics.insert(
            0,
            "ticker",
            ticker,
        )

        probability_results.append(metrics)

    return (
        pd.concat(
            regression_results,
            ignore_index=True,
        ),

        pd.concat(
            probability_results,
            ignore_index=True,
        ),
    )


# ============================================================
# SAVE VERIFIED PARQUET
# ============================================================

def save_parquet_output(
    frame,
    filename,
):

    path = OUTPUT_DIR / filename

    temporary = OUTPUT_DIR / (
        path.stem + ".tmp.parquet"
    )

    frame.to_parquet(
        temporary,
        index=False,
    )

    restored = pd.read_parquet(
        temporary
    )

    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True),
        restored.reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )

    temporary.replace(path)

    print(
        f"{filename}: saved and verified"
    )


# ============================================================
# MAIN EVALUATION PIPELINE
# ============================================================

def main():

    heading("FINAL HELD-OUT MODEL EVALUATION")

    bundle, lock = load_frozen_bundle()

    heading("ONE-TIME TEST EVALUATION")

    mark_test_evaluation_started()

    (
        test,
        original_test_hash,
        original_test_provenance_verified,
    ) = load_held_out_data(bundle)

    heading("FROZEN TEST PREPROCESSING")

    X_test = preprocess_test(
        test,
        bundle,
    )

    heading("HELD-OUT PRICE FORECASTS")

    (
        regression_predictions,
        benchmark,
        forecast,
    ) = generate_regression_predictions(
        test,
        X_test,
        bundle,
    )

    heading("HELD-OUT DIRECTION PROBABILITIES")

    probability_predictions = (
        generate_probability_predictions(
            test,
            X_test,
            bundle,
        )
    )

    heading("HELD-OUT PREDICTION INTERVALS")

    interval_predictions = (
        generate_prediction_intervals(
            forecast,
            bundle,
        )
    )

    heading(
        "CALCULATING FINAL EVALUATION METRICS"
    )

    regression_metrics = (
        calculate_regression_metrics(
            regression_predictions
        )
    )

    regression_comparison = (
        compare_regression_metrics(
            regression_metrics
        )
    )

    probability_metrics = (
        aggregate_probability_metrics(
            probability_predictions
        )
    )

    interval_metrics = (
        aggregate_interval_metrics(
            interval_predictions
        )
    )

    primary_comparisons = (
        run_primary_comparisons(
            benchmark,
            forecast,
            probability_predictions,
        )
    )

    (
        ticker_regression,
        ticker_probability,
    ) = calculate_ticker_metrics(
        regression_predictions,
        probability_predictions,
    )

    require(
        original_test_hash
        == file_sha256(TEST_PATH),
        "Test dataset changed during evaluation.",
    )

    require(
        file_sha256(BUNDLE_PATH)
        == lock["model_bundle_sha256"],
        "Frozen model bundle changed.",
    )

    require(
        get_source_hashes()
        == lock["evaluation_source_hashes"],
        "Development evaluation sources changed.",
    )

    require(
        not regression_predictions.duplicated(
            ["model"] + KEY_COLUMNS
        ).any(),
        "Duplicate regression predictions.",
    )

    require(
        not probability_predictions.duplicated(
            ["model"] + KEY_COLUMNS
        ).any(),
        "Duplicate probability predictions.",
    )

    require(
        not interval_predictions.duplicated(
            [
                "target",
                "method",
                "nominal_coverage",
            ] + KEY_COLUMNS
        ).any(),
        "Duplicate interval predictions.",
    )

    heading("SAVING FINAL EVALUATION RESULTS")

    csv_outputs = {
        "test_regression_metrics.csv":
            regression_metrics,

        "test_benchmark_comparison.csv":
            regression_comparison,

        "test_probability_metrics.csv":
            probability_metrics,

        "test_interval_metrics.csv":
            interval_metrics,

        "test_primary_comparisons.csv":
            primary_comparisons,

        "test_ticker_regression.csv":
            ticker_regression,

        "test_ticker_probability.csv":
            ticker_probability,
    }

    for filename, frame in (
        csv_outputs.items()
    ):

        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

        print(f"{filename}: saved")

    save_parquet_output(
        regression_predictions,
        "test_regression_predictions.parquet",
    )

    save_parquet_output(
        probability_predictions,
        "test_probability_predictions.parquet",
    )

    save_parquet_output(
        interval_predictions,
        "test_prediction_intervals.parquet",
    )

    manifest = {
        "status":
            "held_out_evaluation_complete",

        "model_bundle_sha256":
            lock["model_bundle_sha256"],

        "configuration_lock_sha256":
            file_sha256(LOCK_PATH),

        "test_dataset_sha256":
            original_test_hash,

        "original_test_provenance_verified":
            original_test_provenance_verified,

        "test_records":
            len(test),

        "test_sessions":
            EXPECTED_TEST_SESSIONS,

        "test_stocks":
            EXPECTED_STOCKS,

        "test_start":
            str(
                test["trading_date"]
                .min()
                .date()
            ),

        "test_end":
            str(
                test["trading_date"]
                .max()
                .date()
            ),

        "latest_test_target_date":
            str(
                test["target_date"]
                .max()
                .date()
            ),

        "bootstrap_replications":
            BOOTSTRAP_REPLICATIONS,

        "bootstrap_block_length":
            BOOTSTRAP_BLOCK_LENGTH,

        "individual_confidence_level":
            0.975,

        "primary_comparisons":
            primary_comparisons.to_dict(
                orient="records"
            ),

        "test_model_training":
            False,

        "test_preprocessor_fitting":
            False,

        "test_calibration_fitting":
            False,

        "test_hyperparameter_optimisation":
            False,

        "test_evaluated":
            True,

        "production_model_approved":
            False,
    }

    save_json(
        manifest,
        RESULT_MANIFEST_PATH,
    )

    print(
        "final_evaluation_manifest.json: saved"
    )

    heading("FINAL PRICE PREDICTION PERFORMANCE")

    print(
        regression_comparison
        .round(6)
        .to_string(index=False)
    )

    heading("FINAL PROBABILITY PERFORMANCE")

    print(
        probability_metrics
        .sort_values("log_loss")
        .round(6)
        .to_string(index=False)
    )

    heading("FINAL PREDICTION INTERVAL COVERAGE")

    print(
        interval_metrics
        .sort_values([
            "target",
            "nominal_coverage",
        ])
        .round(4)
        .to_string(index=False)
    )

    heading("PRIMARY STATISTICAL COMPARISONS")

    print(
        primary_comparisons
        .round(6)
        .to_string(index=False)
    )

    heading("FINAL SUMMARY")

    print("Held-out observations: 1,860")
    print("Held-out trading sessions: 186")
    print("Held-out stocks: 10")

    print(
        "Regression prediction records:",
        f"{len(regression_predictions):,}",
    )

    print(
        "Probability prediction records:",
        f"{len(probability_predictions):,}",
    )

    print(
        "Prediction interval records:",
        f"{len(interval_predictions):,}",
    )

    print("Test chronology: PASSED")
    print("Frozen model integrity: PASSED")
    print("Target leakage validation: PASSED")
    print("Test-time model training: NOT PERFORMED")
    print("Test-time recalibration: NOT PERFORMED")
    print("Original datasets: UNCHANGED")
    print("Held-out test dataset: EVALUATED")
    print("Production approval: PENDING REVIEW")

    print(
        f"Results saved to: {OUTPUT_DIR}"
    )

    print(
        "\nFINAL HELD-OUT MODEL EVALUATION: PASSED"
    )


if __name__ == "__main__":
    main()