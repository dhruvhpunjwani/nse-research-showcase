from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.evaluation.ensemble_experiments import (
    get_model,
    validate_alignment,
    normalize_probabilities,
    repair_ohlc,
    file_sha256,
    require,
    heading,
    PRICE_NAMES,
    PROBABILITY_COLUMNS,
    KEY_COLUMNS,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WALK_FORWARD_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_data"
    / "walk_forward"
)

SOURCE_DIR = (
    WALK_FORWARD_DIR
    / "ensemble_experiments"
)

OUTPUT_DIR = (
    WALK_FORWARD_DIR
    / "calibration_intervals"
)

REGRESSION_PATH = (
    SOURCE_DIR
    / "regression_predictions.parquet"
)

DIRECTION_PATH = (
    SOURCE_DIR
    / "direction_predictions.parquet"
)

MANIFEST_PATH = (
    SOURCE_DIR
    / "ensemble_manifest.json"
)

EVALUATION_FOLDS = [3, 4, 5]

COVERAGE_LEVELS = [0.80, 0.90]

INTERVAL_METHODS = [
    "absolute_residual",
    "range_scaled_residual",
]

PROBABILITY_CANDIDATES = [
    "hybrid_probability_25",
    "hybrid_probability_50",
]

TEMPERATURE_GRID = np.linspace(
    0.5,
    2.0,
    61,
)

RANGE_SCALE_FLOOR = 0.001

EPSILON = 1e-15


# ============================================================
# INPUT UTILITIES
# ============================================================

def source_hashes():

    return {
        path.name: file_sha256(path)
        for path in [
            REGRESSION_PATH,
            DIRECTION_PATH,
            MANIFEST_PATH,
        ]
    }


def load_inputs():

    regression = pd.read_parquet(
        REGRESSION_PATH
    )

    direction = pd.read_parquet(
        DIRECTION_PATH
    )

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        manifest = json.load(handle)

    require(
        manifest["held_out_test_accessed"]
        is False,
        "Held-out test isolation failed.",
    )

    require(
        len(regression) == 80000,
        "Incorrect regression input size.",
    )

    require(
        len(direction) == 170000,
        "Incorrect direction input size.",
    )

    print("Source datasets: VERIFIED")
    print("Held-out test isolation: VERIFIED")

    return regression, direction


def get_calibration_masks(
    reference,
    evaluation_fold,
):

    evaluation_mask = (
        reference["fold"].to_numpy()
        == evaluation_fold
    )

    evaluation_start = reference.loc[
        evaluation_mask,
        "trading_date",
    ].min()

    calibration_mask = (
        (
            reference["fold"]
            < evaluation_fold
        )
        & (
            reference["target_date"]
            < evaluation_start
        )
    ).to_numpy()

    require(
        evaluation_mask.sum() == 1000,
        "Incorrect evaluation fold size.",
    )

    require(
        calibration_mask.sum() >= 1000,
        "Insufficient calibration observations.",
    )

    require(
        not np.any(
            calibration_mask
            & evaluation_mask
        ),
        "Calibration/evaluation overlap.",
    )

    latest_calibration_target = (
        reference.loc[
            calibration_mask,
            "target_date",
        ].max()
    )

    require(
        latest_calibration_target
        < evaluation_start,
        "Calibration chronology failed.",
    )

    return (
        calibration_mask,
        evaluation_mask,
    )


# ============================================================
# PROVISIONAL POINT FORECAST
# ============================================================

def build_point_forecast(regression):

    composite = get_model(
        regression,
        "composite_benchmark",
    )

    hybrid = get_model(
        regression,
        "hybrid_regression_50",
    )

    actual_columns = [
        "close",
        "target_direction",
    ] + [
        f"target_{target}_return"
        for target in PRICE_NAMES
    ]

    validate_alignment(
        composite,
        hybrid,
        KEY_COLUMNS + actual_columns,
    )

    forecast = composite.copy()

    raw_returns = np.column_stack([
        hybrid[
            "predicted_open_return"
        ].to_numpy(dtype=float),

        composite[
            "predicted_high_return"
        ].to_numpy(dtype=float),

        composite[
            "predicted_low_return"
        ].to_numpy(dtype=float),

        composite[
            "predicted_close_return"
        ].to_numpy(dtype=float),
    ])

    repaired, prices, repaired_rows = (
        repair_ohlc(
            raw_returns,
            forecast["close"],
        )
    )

    forecast["model"] = (
        "provisional_hybrid_forecast"
    )

    forecast["kind"] = "ensemble"

    forecast["feature_set"] = "ensemble"

    forecast["configuration"] = (
        "hybrid_open_statistical_high_low_close"
    )

    forecast["base_model"] = "ensemble"

    forecast["predicted_direction"] = 1

    for index, target in enumerate(
        PRICE_NAMES
    ):

        forecast[
            f"raw_predicted_{target}_return"
        ] = raw_returns[:, index]

        forecast[
            f"predicted_{target}_return"
        ] = repaired[:, index]

        forecast[
            f"predicted_{target}"
        ] = prices[:, index]

    expected_range = (
        composite["predicted_high_return"]
        - composite["predicted_low_return"]
    ).to_numpy(dtype=float)

    forecast["expected_range_scale"] = (
        np.maximum(
            expected_range,
            RANGE_SCALE_FLOOR,
        )
    )

    require(
        np.isfinite(
            forecast["expected_range_scale"]
        ).all(),
        "Invalid expected range scale.",
    )

    print(
        f"Point forecast records: "
        f"{len(forecast):,}"
    )

    print(
        f"OHLC repaired rows: "
        f"{repaired_rows}"
    )

    print("OHLC consistency: PASSED")

    return forecast


# ============================================================
# TEMPERATURE SCALING
# ============================================================

def apply_temperature(
    probabilities,
    temperature,
):

    require(
        temperature > 0,
        "Temperature must be positive.",
    )

    probabilities = (
        normalize_probabilities(
            probabilities
        )
    )

    logits = (
        np.log(
            np.clip(
                probabilities,
                EPSILON,
                1.0,
            )
        )
        / temperature
    )

    logits -= logits.max(
        axis=1,
        keepdims=True,
    )

    exponentials = np.exp(logits)

    return normalize_probabilities(
        exponentials
        / exponentials.sum(
            axis=1,
            keepdims=True,
        )
    )


def calculate_log_loss(
    actual,
    probabilities,
):

    probabilities = (
        normalize_probabilities(
            probabilities
        )
    )

    actual = np.asarray(
        actual,
        dtype=int,
    )

    require(
        np.isin(actual, [0, 1, 2]).all(),
        "Invalid direction labels.",
    )

    return float(
        -np.mean(
            np.log(
                np.clip(
                    probabilities[
                        np.arange(len(actual)),
                        actual,
                    ],
                    EPSILON,
                    1.0,
                )
            )
        )
    )


def fit_temperature(
    actual,
    probabilities,
):

    losses = []

    for temperature in TEMPERATURE_GRID:

        calibrated = apply_temperature(
            probabilities,
            temperature,
        )

        loss = calculate_log_loss(
            actual,
            calibrated,
        )

        losses.append(loss)

    best_index = min(
        range(len(losses)),
        key=lambda index: (
            losses[index],
            abs(
                TEMPERATURE_GRID[index]
                - 1.0
            ),
        ),
    )

    return float(
        TEMPERATURE_GRID[best_index]
    )


# ============================================================
# CALIBRATION METRICS
# ============================================================

def expected_calibration_error(
    actual,
    probabilities,
    bins=10,
):

    probabilities = (
        normalize_probabilities(
            probabilities
        )
    )

    confidence = probabilities.max(
        axis=1
    )

    prediction = probabilities.argmax(
        axis=1
    )

    correct = (
        prediction == actual
    ).astype(float)

    bin_indices = np.minimum(
        (confidence * bins).astype(int),
        bins - 1,
    )

    error = 0.0

    for index in range(bins):

        mask = bin_indices == index

        if mask.any():

            error += (
                mask.mean()
                * abs(
                    correct[mask].mean()
                    - confidence[mask].mean()
                )
            )

    return float(error)


def probability_metrics(frame):

    actual = frame[
        "target_direction"
    ].to_numpy(dtype=int)

    probabilities = (
        normalize_probabilities(
            frame[PROBABILITY_COLUMNS]
            .to_numpy(dtype=float)
        )
    )

    one_hot = np.eye(3)[actual]

    prediction = probabilities.argmax(
        axis=1
    )

    return {
        "records": len(frame),

        "log_loss": calculate_log_loss(
            actual,
            probabilities,
        ),

        "multiclass_brier": float(
            np.mean(
                np.sum(
                    (probabilities - one_hot) ** 2,
                    axis=1,
                )
            )
        ),

        "ece": expected_calibration_error(
            actual,
            probabilities,
        ),

        "accuracy_pct": float(
            100 * np.mean(
                prediction == actual
            )
        ),
    }


def make_probability_output(
    source,
    mask,
    name,
    probabilities,
    temperature,
):

    output = source.loc[
        mask,
        KEY_COLUMNS + ["target_direction"],
    ].copy()

    output["model"] = name

    output["temperature"] = temperature

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):

        output[column] = probabilities[:, index]

    output["predicted_direction"] = (
        probabilities.argmax(axis=1)
    )

    return output.reset_index(drop=True)


# ============================================================
# WALK-FORWARD PROBABILITY CALIBRATION
# ============================================================

def evaluate_probability_calibration(
    direction,
):

    prior = get_model(
        direction,
        "training_class_prior",
    )

    candidates = {
        name: get_model(
            direction,
            name,
        )
        for name in PROBABILITY_CANDIDATES
    }

    for candidate in candidates.values():

        validate_alignment(
            prior,
            candidate,
            KEY_COLUMNS + ["target_direction"],
        )

    outputs = []

    parameters = []

    for fold in EVALUATION_FOLDS:

        calibration_mask, evaluation_mask = (
            get_calibration_masks(
                prior,
                fold,
            )
        )

        prior_probabilities = (
            normalize_probabilities(
                prior.loc[
                    evaluation_mask,
                    PROBABILITY_COLUMNS,
                ].to_numpy(dtype=float)
            )
        )

        outputs.append(
            make_probability_output(
                prior,
                evaluation_mask,
                "training_class_prior",
                prior_probabilities,
                1.0,
            )
        )

        print(
            f"\nFold {fold}: "
            f"{calibration_mask.sum():,} "
            "calibration records"
        )

        for name, candidate in (
            candidates.items()
        ):

            fit_actual = candidate.loc[
                calibration_mask,
                "target_direction",
            ].to_numpy(dtype=int)

            fit_probabilities = (
                candidate.loc[
                    calibration_mask,
                    PROBABILITY_COLUMNS,
                ].to_numpy(dtype=float)
            )

            evaluation_probabilities = (
                normalize_probabilities(
                    candidate.loc[
                        evaluation_mask,
                        PROBABILITY_COLUMNS,
                    ].to_numpy(dtype=float)
                )
            )

            temperature = fit_temperature(
                fit_actual,
                fit_probabilities,
            )

            calibrated = apply_temperature(
                evaluation_probabilities,
                temperature,
            )

            outputs.append(
                make_probability_output(
                    candidate,
                    evaluation_mask,
                    name + "__uncalibrated",
                    evaluation_probabilities,
                    1.0,
                )
            )

            outputs.append(
                make_probability_output(
                    candidate,
                    evaluation_mask,
                    name + "__calibrated",
                    calibrated,
                    temperature,
                )
            )

            parameters.append({
                "fold": fold,
                "model": name,
                "temperature": temperature,
                "calibration_records":
                    int(calibration_mask.sum()),
                "evaluation_records":
                    int(evaluation_mask.sum()),
            })

            print(
                f"{name}: "
                f"temperature={temperature:.4f}"
            )

    output = pd.concat(
        outputs,
        ignore_index=True,
    )

    require(
        len(output) == 15000,
        "Unexpected probability output size.",
    )

    final_temperatures = {}

    for name, candidate in (
        candidates.items()
    ):

        final_temperatures[name] = (
            fit_temperature(
                candidate[
                    "target_direction"
                ].to_numpy(dtype=int),

                candidate[
                    PROBABILITY_COLUMNS
                ].to_numpy(dtype=float),
            )
        )

    return (
        output,
        pd.DataFrame(parameters),
        final_temperatures,
    )


# ============================================================
# RESIDUAL QUANTILES
# ============================================================

def residual_quantile(
    scores,
    coverage,
):

    scores = np.asarray(
        scores,
        dtype=float,
    )

    require(
        np.isfinite(scores).all(),
        "Non-finite calibration residuals.",
    )

    require(
        (scores >= 0).all(),
        "Negative absolute residuals.",
    )

    require(
        len(scores) > 0,
        "Empty calibration residuals.",
    )

    rank = int(
        np.ceil(
            (len(scores) + 1)
            * coverage
        )
    )

    rank = min(
        rank,
        len(scores),
    )

    return float(
        np.partition(
            scores,
            rank - 1,
        )[rank - 1]
    )


def get_interval_scale(
    forecast,
    method,
):

    if method == "absolute_residual":

        return np.ones(
            len(forecast),
            dtype=float,
        )

    if method == "range_scaled_residual":

        return forecast[
            "expected_range_scale"
        ].to_numpy(dtype=float)

    raise ValueError(
        f"Unknown interval method: {method}"
    )


def fit_interval_quantile(
    forecast,
    mask,
    target,
    method,
    coverage,
):

    actual = forecast[
        f"target_{target}_return"
    ].to_numpy(dtype=float)

    predicted = forecast[
        f"predicted_{target}_return"
    ].to_numpy(dtype=float)

    scale = get_interval_scale(
        forecast,
        method,
    )

    residuals = (
        np.abs(
            actual[mask]
            - predicted[mask]
        )
        / scale[mask]
    )

    return residual_quantile(
        residuals,
        coverage,
    )


# ============================================================
# PREDICTION INTERVAL CONSTRUCTION
# ============================================================

def build_interval_output(
    forecast,
    mask,
    target,
    method,
    coverage,
    quantile,
):

    output = forecast.loc[
        mask,
        KEY_COLUMNS + ["close"],
    ].copy()

    point = forecast.loc[
        mask,
        f"predicted_{target}_return",
    ].to_numpy(dtype=float)

    actual = forecast.loc[
        mask,
        f"target_{target}_return",
    ].to_numpy(dtype=float)

    scale = get_interval_scale(
        forecast,
        method,
    )[mask]

    half_width = (
        quantile * scale
    )

    lower = np.maximum(
        point - half_width,
        -0.99,
    )

    upper = point + half_width

    close = output[
        "close"
    ].to_numpy(dtype=float)

    alpha = 1.0 - coverage

    width = upper - lower

    interval_score = (
        width
        + (2.0 / alpha)
        * np.maximum(
            lower - actual,
            0.0,
        )
        + (2.0 / alpha)
        * np.maximum(
            actual - upper,
            0.0,
        )
    )

    output["target"] = target
    output["method"] = method
    output["nominal_coverage"] = coverage
    output["calibration_quantile"] = quantile

    output["actual_return"] = actual
    output["predicted_return"] = point

    output["lower_return"] = lower
    output["upper_return"] = upper

    output["actual_price"] = (
        forecast.loc[
            mask,
            f"target_{target}",
        ].to_numpy(dtype=float)
    )

    output["predicted_price"] = (
        close * (1.0 + point)
    )

    output["lower_price"] = (
        close * (1.0 + lower)
    )

    output["upper_price"] = (
        close * (1.0 + upper)
    )

    output["covered"] = (
        (actual >= lower)
        & (actual <= upper)
    )

    output["interval_width_bps"] = (
        width * 10000
    )

    output["interval_score_bps"] = (
        interval_score * 10000
    )

    require(
        (
            output["lower_price"] > 0
        ).all(),
        "Nonpositive interval lower bound.",
    )

    require(
        (
            (output["lower_price"]
             <= output["predicted_price"])

            &

            (output["predicted_price"]
             <= output["upper_price"])
        ).all(),
        "Invalid prediction interval bounds.",
    )

    return output.reset_index(drop=True)


# ============================================================
# WALK-FORWARD INTERVAL EVALUATION
# ============================================================

def evaluate_prediction_intervals(
    forecast,
):

    outputs = []

    for fold in EVALUATION_FOLDS:

        calibration_mask, evaluation_mask = (
            get_calibration_masks(
                forecast,
                fold,
            )
        )

        print(
            f"\nFold {fold}: "
            f"{calibration_mask.sum():,} "
            "calibration records"
        )

        for target in PRICE_NAMES:

            for method in INTERVAL_METHODS:

                for coverage in COVERAGE_LEVELS:

                    quantile = (
                        fit_interval_quantile(
                            forecast,
                            calibration_mask,
                            target,
                            method,
                            coverage,
                        )
                    )

                    output = (
                        build_interval_output(
                            forecast,
                            evaluation_mask,
                            target,
                            method,
                            coverage,
                            quantile,
                        )
                    )

                    outputs.append(output)

        print(
            f"Fold {fold}: "
            "interval validation PASSED"
        )

    output = pd.concat(
        outputs,
        ignore_index=True,
    )

    require(
        len(output) == 48000,
        "Unexpected interval record count.",
    )

    # Fit deployment-candidate parameters
    # using all existing development forecasts.
    # The test dataset is not loaded.

    full_mask = np.ones(
        len(forecast),
        dtype=bool,
    )

    final_quantiles = []

    for target in PRICE_NAMES:

        for method in INTERVAL_METHODS:

            for coverage in COVERAGE_LEVELS:

                quantile = fit_interval_quantile(
                    forecast,
                    full_mask,
                    target,
                    method,
                    coverage,
                )

                final_quantiles.append({
                    "target": target,
                    "method": method,
                    "nominal_coverage": coverage,
                    "quantile": quantile,
                })

    return output, final_quantiles


# ============================================================
# METRIC AGGREGATION
# ============================================================

def aggregate_probability_metrics(
    predictions,
    by_fold=False,
):

    columns = ["model"]

    if by_fold:

        columns.append("fold")

    results = []

    for key, group in predictions.groupby(
        columns,
        sort=False,
    ):

        if not isinstance(key, tuple):

            key = (key,)

        metadata = dict(
            zip(columns, key)
        )

        results.append({
            **metadata,
            **probability_metrics(group),
        })

    return pd.DataFrame(results)


def aggregate_interval_metrics(
    predictions,
    by_fold=False,
):

    columns = [
        "target",
        "method",
        "nominal_coverage",
    ]

    if by_fold:

        columns.append("fold")

    results = []

    for key, group in predictions.groupby(
        columns,
        sort=False,
    ):

        metadata = dict(
            zip(columns, key)
        )

        observed_coverage = float(
            group["covered"].mean()
        )

        nominal = float(
            metadata["nominal_coverage"]
        )

        results.append({
            **metadata,

            "records": len(group),

            "observed_coverage_pct":
                100 * observed_coverage,

            "coverage_gap_pct":
                100 * (
                    observed_coverage
                    - nominal
                ),

            "mean_width_bps": float(
                group[
                    "interval_width_bps"
                ].mean()
            ),

            "mean_interval_score_bps": float(
                group[
                    "interval_score_bps"
                ].mean()
            ),
        })

    return pd.DataFrame(results)


# ============================================================
# OUTPUT UTILITIES
# ============================================================

def save_verified_parquet(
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
# MAIN PIPELINE
# ============================================================

def main():

    heading(
        "PROBABILITY CALIBRATION "
        "AND PREDICTION INTERVALS"
    )

    original_hashes = source_hashes()

    regression, direction = load_inputs()

    heading("PROVISIONAL POINT FORECAST")

    forecast = build_point_forecast(
        regression
    )

    heading("WALK-FORWARD PROBABILITY CALIBRATION")

    (
        probability_predictions,
        calibration_parameters,
        final_temperatures,
    ) = evaluate_probability_calibration(
        direction
    )

    heading("WALK-FORWARD PREDICTION INTERVALS")

    (
        interval_predictions,
        final_quantiles,
    ) = evaluate_prediction_intervals(
        forecast
    )

    heading("OUTPUT INTEGRITY")

    require(
        not probability_predictions.duplicated(
            ["model"] + KEY_COLUMNS
        ).any(),
        "Duplicate calibrated probabilities.",
    )

    require(
        not interval_predictions.duplicated(
            [
                "target",
                "method",
                "nominal_coverage",
            ] + KEY_COLUMNS
        ).any(),
        "Duplicate prediction intervals.",
    )

    print("Probability output validation: PASSED")
    print("Interval output validation: PASSED")
    print("Chronological calibration: PASSED")

    pooled_probability_metrics = (
        aggregate_probability_metrics(
            probability_predictions
        )
    )

    fold_probability_metrics = (
        aggregate_probability_metrics(
            probability_predictions,
            by_fold=True,
        )
    )

    pooled_interval_metrics = (
        aggregate_interval_metrics(
            interval_predictions
        )
    )

    fold_interval_metrics = (
        aggregate_interval_metrics(
            interval_predictions,
            by_fold=True,
        )
    )

    heading("PROBABILITY CALIBRATION PERFORMANCE")

    print(
        pooled_probability_metrics
        .sort_values("log_loss")
        .round(6)
        .to_string(index=False)
    )

    heading("PREDICTION INTERVAL PERFORMANCE")

    print(
        pooled_interval_metrics
        .sort_values([
            "target",
            "nominal_coverage",
            "mean_interval_score_bps",
        ])
        .round(4)
        .to_string(index=False)
    )

    require(
        original_hashes == source_hashes(),
        "Original source files were modified.",
    )

    heading("SAVING CALIBRATION RESULTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_outputs = {
        "calibration_parameters.csv":
            calibration_parameters,

        "pooled_probability_metrics.csv":
            pooled_probability_metrics,

        "fold_probability_metrics.csv":
            fold_probability_metrics,

        "pooled_interval_metrics.csv":
            pooled_interval_metrics,

        "fold_interval_metrics.csv":
            fold_interval_metrics,
    }

    for filename, frame in (
        csv_outputs.items()
    ):

        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

        print(f"{filename}: saved")

    save_verified_parquet(
        forecast,
        "provisional_point_forecasts.parquet",
    )

    save_verified_parquet(
        probability_predictions,
        "calibrated_probabilities.parquet",
    )

    save_verified_parquet(
        interval_predictions,
        "prediction_intervals.parquet",
    )

    final_parameters = {
        "status":
            "provisional_development_parameters",

        "point_forecast_components": {
            "open": "hybrid_regression_50",
            "high": "composite_benchmark",
            "low": "composite_benchmark",
            "close": "composite_benchmark",
        },

        "temperatures":
            final_temperatures,

        "interval_quantiles":
            final_quantiles,

        "range_scale_floor":
            RANGE_SCALE_FLOOR,

        "calibration_records":
            len(forecast),

        "latest_calibration_target_date":
            str(
                forecast["target_date"]
                .max()
                .date()
            ),

        "held_out_test_accessed":
            False,

        "guaranteed_interval_coverage":
            False,

        "production_model_selected":
            False,
    }

    with (
        OUTPUT_DIR
        / "final_calibration_parameters.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            final_parameters,
            handle,
            indent=4,
        )

    print(
        "final_calibration_parameters.json: saved"
    )

    manifest = {
        "experiment":
            "chronological_calibration_intervals",

        "source_hashes":
            original_hashes,

        "evaluation_folds":
            EVALUATION_FOLDS,

        "calibration_method":
            "temperature_scaling",

        "interval_methods":
            INTERVAL_METHODS,

        "nominal_coverage_levels":
            COVERAGE_LEVELS,

        "calibration_target_date_purging":
            True,

        "probability_prediction_records":
            len(probability_predictions),

        "prediction_interval_records":
            len(interval_predictions),

        "exploratory_evaluation":
            True,

        "held_out_test_accessed":
            False,
    }

    with (
        OUTPUT_DIR
        / "calibration_manifest.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            manifest,
            handle,
            indent=4,
        )

    print("calibration_manifest.json: saved")

    heading("FINAL SUMMARY")

    print("Calibration evaluation folds: 3")
    print("Evaluation observations: 3,000")
    print("Point forecast records: 5,000")
    print("Probability prediction records: 15,000")
    print("Prediction interval records: 48,000")
    print("Interval coverage levels: 80%, 90%")

    print("Temperature scaling: PASSED")
    print("Chronological calibration: PASSED")
    print("Prediction interval validation: PASSED")
    print("Original datasets: UNCHANGED")
    print("Held-out test dataset: NOT ACCESSED")
    print("Production model selection: DEFERRED")

    print(
        f"Results saved to: {OUTPUT_DIR}"
    )

    print(
        "\nCALIBRATION AND PREDICTION INTERVALS: PASSED"
    )


if __name__ == "__main__":
    main()
    