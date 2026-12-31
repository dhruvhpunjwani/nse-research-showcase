
from __future__ import annotations

import argparse
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.on_demand_reconciliation import (
    ROOT,
    PROCESSED,
    heading,
    require,
    file_sha256,
    read_json,
    write_json,
    version_id,
    verify_hashes,
)

from src.ingestion.history_correction import (
    validate_version,
)

from src.features.expanded_features import (
    OUTPUT_DIR as EXPANDED_FEATURE_DIR,
    verify_existing_version,
)

from src.features.prediction_targets import (
    SIDEWAYS_THRESHOLD,
    TARGET_COLUMNS,
    add_prediction_targets,
    validate_targets,
    validate_trading_sessions,
)

from src.models.preprocessing import (
    build_model_features,
)

from src.forecasting.forecast_engine import (
    BUNDLE_PATH,
    LOCK_PATH,
    EVALUATION_MANIFEST_PATH,
    PRICE_NAMES,
    PROBABILITY_COLUMNS,
    load_forecasting_bundle,
    preprocess_inference,
    generate_benchmark_forecasts,
    generate_experimental_prices,
    generate_direction_probabilities,
    generate_experimental_intervals,
)

from src.ingestion.daily_pipeline import (
    capture_protected_hashes,
    verify_protected_hashes,
)

from src.trading_calendar import (
    next_trading_session,
)


# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = (
    PROCESSED
    / "operational"
    / "unseen_stock_evaluation"
)

CLASS_NAMES = [
    "bearish",
    "sideways",
    "bullish",
]

OUTPUT_FILENAMES = [
    "retrospective_predictions.parquet",
    "regression_metrics.csv",
    "probability_metrics.csv",
    "interval_metrics.csv",
]

EVALUATION_SCOPE = (
    "retrospective_unseen_stock_post_calibration"
)


# ============================================================
# General utilities
# ============================================================

def protect_file(path, protected_hashes):

    path = Path(path).resolve()

    protected_hashes[str(path)] = file_sha256(path)


def validate_numeric_matrix(
    values,
    rows,
    columns,
    name,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    require(
        values.shape == (rows, columns),
        f"Unexpected {name} shape: {values.shape}",
    )

    require(
        np.isfinite(values).all(),
        f"Invalid numerical {name} values.",
    )

    return values


# ============================================================
# Expanded stock feature source
# ============================================================

def load_expanded_features(
    symbol,
    feature_version,
    protected_hashes,
):

    heading("EXPANDED STOCK FEATURE VALIDATION")

    validate_version(feature_version)

    require(
        symbol
        and all(
            character.isalnum()
            or character in "&_-"
            for character in symbol
        ),
        "Invalid canonical stock symbol.",
    )

    directory = (
        EXPANDED_FEATURE_DIR
        / symbol
        / feature_version
    )

    manifest_path = (
        directory
        / "expanded_feature_manifest.json"
    )

    manifest = read_json(manifest_path)

    identity = manifest["version_identity"]

    require(
        version_id(identity) == feature_version,
        "Expanded feature identity mismatch.",
    )

    require(
        identity["symbol"] == symbol,
        "Expanded feature symbol mismatch.",
    )

    for field in [
        "original_feature_definitions_preserved",
        "original_feature_values_preserved",
        "future_truncation_validation_passed",
        "market_context_alignment_passed",
        "latest_feature_contract_passed",
        "derived_model_feature_validation_passed",
        "frozen_preprocessing_validation_passed",
    ]:

        require(
            manifest[field] is True,
            f"Expanded feature requirement failed: {field}",
        )

    require(
        manifest["targets_generated"] is False,
        "Expanded source unexpectedly contains targets.",
    )

    require(
        manifest["production_forecast_eligible"] is False,
        "Unexpected expanded forecast approval.",
    )

    verify_existing_version(
        directory,
        identity,
    )

    protected_hashes.update(
        identity["input_hashes"]
    )

    protect_file(
        manifest_path,
        protected_hashes,
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        protected_hashes[
            str(directory / filename)
        ] = checksum

    verify_hashes(protected_hashes)

    features = pd.read_parquet(
        directory / "stock_features.parquet"
    )

    features["trading_date"] = pd.to_datetime(
        features["trading_date"],
        errors="raise",
    ).astype("datetime64[ms]")

    features = features.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    require(
        len(features)
        == manifest["summary"]["stock_feature_observations"],
        "Expanded feature observation count mismatch.",
    )

    require(
        features["ticker"].eq(symbol).all(),
        "Unexpected instrument in expanded features.",
    )

    require(
        features["instrument_group"].eq("security").all(),
        "Unexpected instrument class.",
    )

    require(
        not features.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate stock feature observations.",
    )

    require(
        set(TARGET_COLUMNS).isdisjoint(features.columns),
        "Prediction target leakage detected.",
    )

    candidates = identity["candidate_features"]
    selected = identity["selected_features"]

    require(
        set(candidates).issubset(features.columns),
        "Missing expanded candidate features.",
    )

    require(
        features["trading_date"].max()
        == pd.Timestamp(identity["market_as_of"]),
        "Expanded feature chronology mismatch.",
    )

    print(f"Unseen stock: {symbol}")
    print(f"Historical observations: {len(features):,}")
    print(f"Raw candidate features: {len(candidates)}")
    print(f"Selected model features: {len(selected)}")
    print("Feature source integrity: PASSED")

    return features, manifest, candidates, selected


# ============================================================
# Frozen model and benchmark validation
# ============================================================

def load_frozen_model(
    symbol,
    candidates,
    selected,
    protected_hashes,
):

    heading("FROZEN MODEL AND BENCHMARK VALIDATION")

    bundle, bundle_hash, evaluation = (
        load_forecasting_bundle()
    )

    require(
        symbol not in bundle["training_universe"],
        "Stock is already part of the training universe.",
    )

    require(
        bundle["features"] == selected,
        "Frozen selected feature contract mismatch.",
    )

    require(
        bundle["preprocessor"]["candidate_features"]
        == candidates,
        "Frozen candidate feature contract mismatch.",
    )

    parameters = bundle["benchmark_parameters"]

    require(
        symbol not in parameters["stock_medians"],
        "Unexpected stock-specific frozen parameters.",
    )

    require(
        bool(parameters["market_medians"]),
        "Frozen market-median fallback unavailable.",
    )

    class_prior = np.asarray(
        parameters["class_prior"],
        dtype=float,
    )

    require(
        class_prior.shape == (3,)
        and np.isfinite(class_prior).all()
        and (class_prior >= 0).all()
        and np.isclose(class_prior.sum(), 1.0),
        "Invalid frozen class prior.",
    )

    training_target_end = pd.Timestamp(
        bundle["latest_training_target_date"]
    ).normalize()

    calibration_target_end = pd.Timestamp(
        bundle["calibration"][
            "latest_calibration_target_date"
        ]
    ).normalize()

    preprocessor_end = pd.Timestamp(
        bundle["preprocessor"]["training_end"]
    ).normalize()

    cutoff = max(
        training_target_end,
        calibration_target_end,
        preprocessor_end,
    )

    for path in [
        BUNDLE_PATH,
        LOCK_PATH,
        EVALUATION_MANIFEST_PATH,
        ROOT / "src" / "models" / "preprocessing.py",
        ROOT / "src" / "features" / "prediction_targets.py",
        ROOT / "src" / "forecasting" / "forecast_engine.py",
        ROOT / "src" / "evaluation" / "final_model_training.py",
        ROOT / "src" / "evaluation" / "ensemble_experiments.py",
        ROOT / "src" / "evaluation" / "calibration_intervals.py",
        ROOT / "src" / "trading_calendar.py",
        Path(__file__),
    ]:

        protect_file(path, protected_hashes)

    print(
        f"Latest training target: "
        f"{training_target_end.date()}"
    )

    print(
        f"Latest calibration target: "
        f"{calibration_target_end.date()}"
    )

    print(
        f"Evaluation chronology cutoff: "
        f"{cutoff.date()}"
    )

    print("Unseen training universe isolation: PASSED")
    print("Stock-specific median: NOT AVAILABLE")
    print("Frozen market-median fallback: AVAILABLE")
    print("Frozen volatility parameters: VERIFIED")
    print("Frozen direction class prior: VERIFIED")
    print("Stock-specific benchmark fitting: NOT PERFORMED")

    return bundle, bundle_hash, cutoff


# ============================================================
# Prediction target construction
# ============================================================

def prepare_evaluation_data(
    features,
    candidates,
    selected,
    cutoff,
):

    heading("ISOLATED RETROSPECTIVE TARGET GENERATION")

    sessions = validate_trading_sessions(
        features[
            ["ticker", "trading_date"]
        ].copy()
    )

    targets = add_prediction_targets(
        features.copy()
    )

    labeled, unlabeled = validate_targets(
        features,
        targets,
        sessions,
        candidates,
    )

    require(
        len(unlabeled) == 1,
        "Expected one final unlabelled observation.",
    )

    # The decision cut-off is after session close.
    # A forecast may use the session on which the
    # final training/calibration target became known,
    # but its own target must be strictly later.
    eligible = labeled.loc[
        labeled["trading_date"].ge(cutoff)
        & labeled["target_date"].gt(cutoff)
    ].copy()

    eligible = eligible.sort_values(
        "trading_date"
    ).reset_index(drop=True)

    require(
        not eligible.empty,
        "No post-calibration evaluation observations.",
    )

    require(
        eligible["trading_date"].ge(cutoff).all()
        and eligible["target_date"].gt(cutoff).all(),
        "Training or calibration chronology overlap.",
    )

    expected_targets = pd.DatetimeIndex(
        sessions
    )

    expected_targets = expected_targets[
        expected_targets > cutoff
    ]

    observed_targets = pd.DatetimeIndex(
        eligible["target_date"]
    )

    require(
        observed_targets.equals(expected_targets),
        "Post-calibration target coverage incomplete.",
    )

    for _, row in eligible.iterrows():

        expected = pd.Timestamp(
            next_trading_session(
                row["trading_date"].date()
            )
        )

        require(
            row["target_date"] == expected,
            "Incorrect next-session target mapping.",
        )

    feature_columns = [
        "ticker",
        "trading_date",
        "close",
        *candidates,
    ]

    # Model input contains no actual future targets.
    frame = eligible[
        feature_columns
    ].copy()

    require(
        set(TARGET_COLUMNS).isdisjoint(frame.columns),
        "Target information leaked into model inputs.",
    )

    unscaled = build_model_features(
        frame,
        candidates,
    )

    require(
        unscaled.index.equals(frame.index),
        "Derived evaluation row alignment changed.",
    )

    require(
        set(selected).issubset(unscaled.columns),
        "Selected evaluation features unavailable.",
    )

    selected_values = unscaled[
        selected
    ].to_numpy(dtype=float)

    require(
        np.isfinite(selected_values).all(),
        "Post-calibration selected features "
        "require missing-value review.",
    )

    require(
        len(frame) == len(eligible),
        "Evaluation row alignment failed.",
    )

    print(f"Historical labelled observations: {len(labeled):,}")
    print(f"Evaluation observations: {len(eligible):,}")

    print(
        "First evaluation decision date: "
        f"{eligible['trading_date'].min().date()}"
    )

    print(
        "First evaluation target date: "
        f"{eligible['target_date'].min().date()}"
    )

    print(
        "Last evaluation target date: "
        f"{eligible['target_date'].max().date()}"
    )

    print("Target chronology validation: PASSED")
    print("Complete post-calibration coverage: PASSED")
    print("Feature-target isolation: PASSED")
    print("Naturally complete selected features: PASSED")
    print("Evaluation-time target filtering: CHRONOLOGY ONLY")

    return frame, eligible


# ============================================================
# Regression metrics
# ============================================================

def calculate_regression_metrics(
    actual_returns,
    actual_prices,
    methods,
):

    rows = []

    for name, predictions in methods.items():

        returns, prices = predictions

        for index, target in enumerate(PRICE_NAMES):

            return_error = (
                returns[:, index]
                - actual_returns[:, index]
            )

            price_error = (
                prices[:, index]
                - actual_prices[:, index]
            )

            rows.append({
                "method": name,
                "target": target,
                "observations": len(return_error),
                "return_mae_bps": float(
                    np.abs(return_error).mean() * 10000
                ),
                "return_rmse_bps": float(
                    np.sqrt(
                        np.mean(return_error ** 2)
                    ) * 10000
                ),
                "return_bias_bps": float(
                    return_error.mean() * 10000
                ),
                "price_mae": float(
                    np.abs(price_error).mean()
                ),
                "price_rmse": float(
                    np.sqrt(
                        np.mean(price_error ** 2)
                    )
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# Classification and probability metrics
# ============================================================

def calculate_probability_metrics(
    actual_classes,
    methods,
):

    actual_classes = np.asarray(
        actual_classes,
        dtype=int,
    )

    require(
        np.isin(actual_classes, [0, 1, 2]).all(),
        "Unexpected direction target values.",
    )

    one_hot = np.eye(3)[actual_classes]

    rows = []

    for name, probabilities in methods.items():

        probabilities = validate_numeric_matrix(
            probabilities,
            len(actual_classes),
            3,
            name,
        )

        require(
            (probabilities >= 0).all()
            and (probabilities <= 1).all(),
            "Invalid probability range.",
        )

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(len(actual_classes)),
            rtol=0,
            atol=1e-8,
        )

        predicted = np.argmax(
            probabilities,
            axis=1,
        )

        recalls = []
        f1_values = []

        row = {
            "method": name,
            "observations": len(actual_classes),
            "accuracy": float(
                (predicted == actual_classes).mean()
            ),
            "log_loss": float(
                -np.log(
                    np.clip(
                        probabilities[
                            np.arange(len(actual_classes)),
                            actual_classes,
                        ],
                        1e-15,
                        1.0,
                    )
                ).mean()
            ),
            "multiclass_brier_score": float(
                np.sum(
                    (probabilities - one_hot) ** 2,
                    axis=1,
                ).mean()
            ),
        }

        for index, class_name in enumerate(CLASS_NAMES):

            actual_mask = actual_classes == index
            predicted_mask = predicted == index

            tp = int(
                (actual_mask & predicted_mask).sum()
            )

            fp = int(
                (~actual_mask & predicted_mask).sum()
            )

            fn = int(
                (actual_mask & ~predicted_mask).sum()
            )

            support = int(actual_mask.sum())

            if support > 0:

                recalls.append(tp / support)

            denominator = 2 * tp + fp + fn

            f1_values.append(
                (2 * tp / denominator)
                if denominator > 0
                else 0.0
            )

            row[f"actual_{class_name}_count"] = support

            row[f"predicted_{class_name}_count"] = int(
                predicted_mask.sum()
            )

        row["balanced_accuracy"] = float(
            np.mean(recalls)
        )

        row["macro_f1"] = float(
            np.mean(f1_values)
        )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# Prediction interval metrics
# ============================================================

def calculate_interval_metrics(
    frame,
    actual_prices,
    interval_values,
):

    reference_close = frame["close"].to_numpy(
        dtype=float
    )

    rows = []

    for level in [80, 90]:

        for index, target in enumerate(PRICE_NAMES):

            prefix = (
                f"experimental_nominal_{level}_{target}"
            )

            lower = np.asarray(
                interval_values[f"{prefix}_lower"],
                dtype=float,
            )

            upper = np.asarray(
                interval_values[f"{prefix}_upper"],
                dtype=float,
            )

            actual = actual_prices[:, index]

            require(
                np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and (lower <= upper).all(),
                "Invalid experimental interval boundaries.",
            )

            covered = (
                (actual >= lower)
                & (actual <= upper)
            )

            coverage = float(covered.mean())

            rows.append({
                "target": target,
                "nominal_coverage": level / 100,
                "observations": len(actual),
                "empirical_coverage": coverage,
                "coverage_gap_percentage_points": (
                    coverage - level / 100
                ) * 100,
                "mean_interval_width": float(
                    (upper - lower).mean()
                ),
                "mean_interval_width_bps": float(
                    (
                        (upper - lower)
                        / reference_close
                        * 10000
                    ).mean()
                ),
                "interval_reliability_approved": False,
            })

    return pd.DataFrame(rows)


# ============================================================
# Metric self-tests
# ============================================================

def run_metric_self_tests():

    heading("UNSEEN-STOCK EVALUATION SELF-TESTS")

    prices = np.array([
        [101.0, 103.0, 99.0, 102.0],
        [102.0, 104.0, 98.0, 101.0],
    ])

    returns = prices / 100.0 - 1.0

    metrics = calculate_regression_metrics(
        returns,
        prices,
        {
            "perfect": (
                returns.copy(),
                prices.copy(),
            ),
        },
    )

    require(
        metrics["return_mae_bps"].eq(0).all()
        and metrics["price_mae"].eq(0).all(),
        "Perfect prediction error test failed.",
    )

    actual = np.array([0, 1, 2])

    probabilities = np.eye(3)

    metrics = calculate_probability_metrics(
        actual,
        {"perfect": probabilities},
    )

    require(
        metrics["accuracy"].eq(1).all()
        and metrics["balanced_accuracy"].eq(1).all()
        and metrics["multiclass_brier_score"].eq(0).all(),
        "Perfect classification test failed.",
    )

    require(
        metrics["log_loss"].abs().lt(1e-12).all(),
        "Log-loss self-test failed.",
    )

    print("Regression metric validation: PASSED")
    print("Direction classification metrics: PASSED")
    print("Multiclass Brier score: PASSED")
    print("Probability log-loss validation: PASSED")


# ============================================================
# Retrospective forecast execution
# ============================================================

def evaluate_frozen_model(
    frame,
    actual,
    bundle,
):

    heading("FROZEN RETROSPECTIVE FORECAST EXECUTION")

    X = preprocess_inference(
        frame,
        bundle,
    )

    benchmark_returns, benchmark_prices = (
        generate_benchmark_forecasts(
            frame,
            bundle,
        )
    )

    experimental_returns, experimental_prices = (
        generate_experimental_prices(
            frame,
            X,
            bundle,
            benchmark_returns,
        )
    )

    prior, calibrated = (
        generate_direction_probabilities(
            frame,
            X,
            bundle,
        )
    )

    intervals = generate_experimental_intervals(
        frame,
        bundle,
        benchmark_returns,
        experimental_returns,
    )

    actual_returns = actual[
        [
            f"target_{target}_return"
            for target in PRICE_NAMES
        ]
    ].to_numpy(dtype=float)

    actual_prices = actual[
        [
            f"target_{target}"
            for target in PRICE_NAMES
        ]
    ].to_numpy(dtype=float)

    actual_classes = actual[
        "target_direction"
    ].to_numpy(dtype=int)

    methods = {
        "statistical_market_fallback": (
            benchmark_returns,
            benchmark_prices,
        ),
        "experimental_frozen_hybrid": (
            experimental_returns,
            experimental_prices,
        ),
    }

    reference_close = frame["close"].to_numpy(
        dtype=float
    )

    for name, values in methods.items():

        returns, prices = values

        validate_numeric_matrix(
            returns,
            len(frame),
            4,
            f"{name} returns",
        )

        validate_numeric_matrix(
            prices,
            len(frame),
            4,
            f"{name} prices",
        )

        require(
            (prices > 0).all(),
            "Nonpositive retrospective prices.",
        )

        np.testing.assert_allclose(
            prices,
            reference_close[:, None]
            * (1.0 + returns),
            rtol=1e-10,
            atol=1e-8,
        )

    probabilities = {
        "statistical_class_prior": prior,
        "experimental_calibrated_hybrid": calibrated,
    }

    regression_metrics = calculate_regression_metrics(
        actual_returns,
        actual_prices,
        methods,
    )

    probability_metrics = calculate_probability_metrics(
        actual_classes,
        probabilities,
    )

    interval_metrics = calculate_interval_metrics(
        frame,
        actual_prices,
        intervals,
    )

    # All predictions belong to a retrospective
    # research experiment, never the shadow registry.
    predictions = frame[
        [
            "ticker",
            "trading_date",
            "close",
        ]
    ].copy()

    predictions = predictions.rename(
        columns={
            "close": "reference_close",
        }
    )

    predictions["target_date"] = actual[
        "target_date"
    ].to_numpy()

    predictions["actual_direction"] = actual_classes

    predictions["evaluation_scope"] = EVALUATION_SCOPE

    predictions["prospective_forecast"] = False

    for index, target in enumerate(PRICE_NAMES):

        predictions[f"actual_{target}"] = (
            actual_prices[:, index]
        )

        predictions[f"actual_{target}_return"] = (
            actual_returns[:, index]
        )

        predictions[f"benchmark_{target}"] = (
            benchmark_prices[:, index]
        )

        predictions[f"benchmark_{target}_return"] = (
            benchmark_returns[:, index]
        )

        predictions[f"experimental_{target}"] = (
            experimental_prices[:, index]
        )

        predictions[f"experimental_{target}_return"] = (
            experimental_returns[:, index]
        )

    for index, column in enumerate(PROBABILITY_COLUMNS):

        predictions[f"benchmark_{column}"] = (
            prior[:, index]
        )

        predictions[f"experimental_{column}"] = (
            calibrated[:, index]
        )

    predictions["benchmark_direction"] = np.argmax(
        prior,
        axis=1,
    )

    predictions["experimental_direction"] = np.argmax(
        calibrated,
        axis=1,
    )

    for column, values in intervals.items():

        predictions[column] = values

    print("Retrospective prediction alignment: PASSED")
    print("Frozen model inference: PASSED")
    print("Test-time training: NOT PERFORMED")
    print("Test-time recalibration: NOT PERFORMED")

    return (
        predictions,
        regression_metrics,
        probability_metrics,
        interval_metrics,
    )


# ============================================================
# Performance reporting
# ============================================================

def print_performance(
    regression,
    probabilities,
    intervals,
):

    heading("UNSEEN-STOCK PRICE FORECAST PERFORMANCE")

    print(
        regression.round(4).to_string(index=False)
    )

    comparison = regression.pivot(
        index="target",
        columns="method",
        values="return_mae_bps",
    )

    comparison["ai_mae_improvement_bps"] = (
        comparison["statistical_market_fallback"]
        - comparison["experimental_frozen_hybrid"]
    )

    heading("BENCHMARK VERSUS EXPERIMENTAL HYBRID")

    print(comparison.round(4).to_string())

    print(
        "\nPositive improvement means lower "
        "experimental MAE."
    )

    heading("DIRECTION AND PROBABILITY PERFORMANCE")

    print(
        probabilities.round(6).to_string(
            index=False
        )
    )

    heading("EXPERIMENTAL PREDICTION INTERVAL COVERAGE")

    print(
        intervals.round(4).to_string(index=False)
    )

    print("\nInference performance is descriptive only.")
    print("Statistical superiority: NOT ESTABLISHED")
    print("General production eligibility: NOT GRANTED")


# ============================================================
# Verify existing evaluation report
# ============================================================

def verify_existing_evaluation(
    directory,
    identity,
):

    manifest = read_json(
        directory / "evaluation_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Existing evaluation identity mismatch.",
    )

    require(
        manifest["version_id"] == directory.name,
        "Existing evaluation version mismatch.",
    )

    require(
        set(manifest["output_hashes"])
        == set(OUTPUT_FILENAMES),
        "Unexpected evaluation artifact inventory.",
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            file_sha256(directory / filename) == checksum,
            f"Evaluation artifact mismatch: {filename}",
        )

    for field in [
        "prospective_forecast",
        "model_retraining_performed",
        "test_time_recalibration_performed",
        "production_forecast_eligible",
        "live_forecasting_enabled",
    ]:

        require(
            manifest[field] is False,
            f"Unexpected evaluation flag: {field}",
        )

    print("Existing unseen-stock evaluation: VERIFIED")

    return manifest


# ============================================================
# Main execution
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--symbol",
        required=True,
    )

    parser.add_argument(
        "--feature-version",
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    symbol = args.symbol.strip().upper()

    heading("RETROSPECTIVE UNSEEN-STOCK MODEL EVALUATION")

    print(f"Stock: {symbol}")

    print(
        "Execution mode: "
        + ("EXECUTE" if args.execute else "DRY RUN")
    )

    run_metric_self_tests()

    protected_hashes = {}

    project_hashes = capture_protected_hashes()

    (
        features,
        feature_manifest,
        candidates,
        selected,
    ) = load_expanded_features(
        symbol,
        args.feature_version,
        protected_hashes,
    )

    bundle, bundle_hash, cutoff = load_frozen_model(
        symbol,
        candidates,
        selected,
        protected_hashes,
    )

    frame, actual = prepare_evaluation_data(
        features,
        candidates,
        selected,
        cutoff,
    )

    identity = {
        "schema_version": 1,
        "symbol": symbol,
        "expanded_feature_version": args.feature_version,
        "model_bundle_sha256": bundle_hash,
        "benchmark_policy": "frozen_market_median_fallback",
        "evaluation_scope": EVALUATION_SCOPE,
        "chronology_cutoff": cutoff.date().isoformat(),
        "first_decision_date": (
            frame["trading_date"].min().date().isoformat()
        ),
        "first_target_date": (
            actual["target_date"].min().date().isoformat()
        ),
        "last_target_date": (
            actual["target_date"].max().date().isoformat()
        ),
        "observations": len(frame),
        "direction_threshold": SIDEWAYS_THRESHOLD,
        "selected_features": selected,
        "input_hashes": protected_hashes,
    }

    identifier = version_id(identity)

    directory = OUTPUT_DIR / symbol / identifier

    heading("RETROSPECTIVE EVALUATION PLAN")

    print(f"Evaluation observations: {len(frame):,}")
    print(f"Evaluation version: {identifier}")
    print(f"Output directory: {directory}")

    print(
        "Benchmark methodology: "
        "FROZEN MARKET-MEDIAN FALLBACK"
    )

    print("Original held-out test records: NOT LOADED")
    print("Prospective shadow registry: NOT ACCESSED")
    print("Production forecast approval: NOT GRANTED")

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    if directory.exists():

        verify_existing_evaluation(
            directory,
            identity,
        )

        print("Duplicate evaluation: PREVENTED")

        print("\nUNSEEN-STOCK EVALUATION: ALREADY AVAILABLE")

        return

    if not args.execute:

        print("Retrospective predictions generated: NO")
        print("New reports published: NO")
        print("Model retraining: NOT PERFORMED")

        print("\nUNSEEN-STOCK EVALUATION DRY RUN: COMPLETE")

        return

    (
        predictions,
        regression,
        probabilities,
        intervals,
    ) = evaluate_frozen_model(
        frame,
        actual,
        bundle,
    )

    print_performance(
        regression,
        probabilities,
        intervals,
    )

    require(
        len(predictions) == len(frame),
        "Retrospective prediction count mismatch.",
    )

    require(
        not predictions.duplicated(
            ["ticker", "trading_date", "target_date"]
        ).any(),
        "Duplicate retrospective forecasts.",
    )

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    heading("RETROSPECTIVE EVALUATION PUBLICATION")

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="ue_",
        dir=directory.parent,
    ) as temporary:

        staging = Path(temporary) / "publish"

        staging.mkdir()

        prediction_path = (
            staging / "retrospective_predictions.parquet"
        )

        predictions.to_parquet(
            prediction_path,
            index=False,
        )

        restored = pd.read_parquet(
            prediction_path
        )

        pd.testing.assert_frame_equal(
            restored,
            predictions,
            check_dtype=True,
            check_exact=True,
        )

        print("Retrospective Parquet round-trip: PASSED")

        regression.to_csv(
            staging / "regression_metrics.csv",
            index=False,
        )

        probabilities.to_csv(
            staging / "probability_metrics.csv",
            index=False,
        )

        intervals.to_csv(
            staging / "interval_metrics.csv",
            index=False,
        )

        output_hashes = {
            filename: file_sha256(staging / filename)
            for filename in OUTPUT_FILENAMES
        }

        manifest = {
            "version_identity": identity,
            "version_id": identifier,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "output_hashes": output_hashes,
            "observations_evaluated": len(predictions),
            "regression_metric_records": len(regression),
            "probability_metric_records": len(probabilities),
            "interval_metric_records": len(intervals),
            "chronology_validation_passed": True,
            "unseen_training_universe_verified": True,
            "market_median_fallback_used": True,
            "stock_specific_parameters_refitted": False,
            "model_retraining_performed": False,
            "test_time_recalibration_performed": False,
            "original_held_out_evaluation_rerun": False,
            "prospective_forecast": False,
            "prospective_performance_eligible": False,
            "interval_reliability_approved": False,
            "statistical_superiority_established": False,
            "full_historical_price_basis_verified": False,
            "expanded_universe_approved": False,
            "production_forecast_eligible": False,
            "live_forecasting_enabled": False,
        }

        write_json(
            staging / "evaluation_manifest.json",
            manifest,
        )

        verify_hashes(protected_hashes)
        verify_protected_hashes(project_hashes)

        require(
            not directory.exists(),
            "Evaluation destination already exists.",
        )

        staging.rename(directory)

    verify_existing_evaluation(
        directory,
        identity,
    )

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    heading("FINAL SUMMARY")

    print(f"Unseen stock evaluated: {symbol}")

    print(
        f"Retrospective observations: "
        f"{len(predictions):,}"
    )

    print("Evaluation chronology: PASSED")
    print("Unseen training universe verification: PASSED")
    print("Frozen benchmark fallback: PASSED")
    print("Frozen preprocessing: PASSED")
    print("Frozen model inference: PASSED")
    print("Regression metrics: CALCULATED")
    print("Probability metrics: CALCULATED")
    print("Prediction interval metrics: CALCULATED")
    print("Original datasets: UNCHANGED")
    print("Original held-out evaluation: NOT RERUN")
    print("Model retraining: NOT PERFORMED")
    print("Test-time recalibration: NOT PERFORMED")
    print("Prospective performance: NOT MEASURED")
    print("Expanded universe approval: NOT GRANTED")
    print("Live forecasting: DISABLED")
    print(f"Evaluation directory: {directory}")

    print("\nRETROSPECTIVE UNSEEN-STOCK EVALUATION: PASSED")


if __name__ == "__main__":

    main()
