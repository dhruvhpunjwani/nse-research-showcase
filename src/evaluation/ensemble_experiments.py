from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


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

SOURCE_DIR = (
    MODEL_DATA_DIR
    / "walk_forward"
    / "hyperparameter_search"
)

OUTPUT_DIR = (
    MODEL_DATA_DIR
    / "walk_forward"
    / "ensemble_experiments"
)

REGRESSION_PATH = SOURCE_DIR / "regression_predictions.parquet"

DIRECTION_PATH = SOURCE_DIR / "direction_predictions.parquet"

SPLIT_MANIFEST_PATH = (
    MODEL_DATA_DIR
    / "splits"
    / "split_manifest.json"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

KEY_COLUMNS = [
    "fold",
    "ticker",
    "trading_date",
    "target_date",
]

ACTUAL_COLUMNS = [
    "close",
    "target_direction",
] + [
    f"target_{name}"
    for name in PRICE_NAMES
] + [
    f"target_{name}_return"
    for name in PRICE_NAMES
]

RETURN_COLUMNS = [
    f"predicted_{name}_return"
    for name in PRICE_NAMES
]

PROBABILITY_COLUMNS = [
    "probability_bearish",
    "probability_sideways",
    "probability_bullish",
]

EXPECTED_FOLDS = {1, 2, 3, 4, 5}
EXPECTED_RECORDS = 5000

RF_SHALLOW = (
    "random_forest_regressor__compact__shallow"
)

RF_MODERATE = (
    "random_forest_regressor__compact__moderate"
)

CLASSIFIER_SHALLOW = (
    "random_forest_classifier__compact__shallow"
)

CLASSIFIER_MODERATE = (
    "random_forest_classifier__compact__moderate"
)

BENCHMARK_COMPONENTS = {
    "open": "stock_median",
    "high": "volatility_scaled_range",
    "low": "stock_median",
    "close": "price_persistence",
}


# ============================================================
# UTILITIES
# ============================================================

def heading(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_source_hashes():

    paths = [
        REGRESSION_PATH,
        DIRECTION_PATH,
        SPLIT_MANIFEST_PATH,
    ]

    return {
        str(path.relative_to(PROJECT_ROOT)):
        file_sha256(path)
        for path in paths
    }


def save_parquet(frame, filename):

    path = OUTPUT_DIR / filename

    temporary_path = (
        OUTPUT_DIR / f"{path.stem}.tmp.parquet"
    )

    frame.to_parquet(
        temporary_path,
        index=False,
    )

    restored = pd.read_parquet(
        temporary_path
    )

    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True),
        restored.reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )

    temporary_path.replace(path)

    print(f"{filename}: saved and verified")


def save_csv(frame, filename):

    frame.to_csv(
        OUTPUT_DIR / filename,
        index=False,
    )

    print(f"{filename}: saved")


# ============================================================
# LOAD INPUT DATA
# ============================================================

def load_inputs():

    regression = pd.read_parquet(
        REGRESSION_PATH
    )

    direction = pd.read_parquet(
        DIRECTION_PATH
    )

    with SPLIT_MANIFEST_PATH.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        manifest = json.load(handle)

    threshold = float(
        manifest["sideways_threshold"]
    )

    require(
        0 <= threshold < 1,
        "Invalid sideways threshold.",
    )

    require(
        len(regression) == 60000,
        "Unexpected regression record count.",
    )

    require(
        len(direction) == 135000,
        "Unexpected direction record count.",
    )

    return regression, direction, threshold


# ============================================================
# DIRECTION AND PROBABILITY VALIDATION
# ============================================================

def classify_direction(returns, threshold):

    returns = np.asarray(
        returns,
        dtype=np.float64,
    )

    return np.where(
        returns < -threshold,
        0,
        np.where(
            returns > threshold,
            2,
            1,
        ),
    ).astype(np.int64)


def normalize_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    require(
        probabilities.ndim == 2
        and probabilities.shape[1] == 3,
        "Invalid probability shape.",
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities detected.",
    )

    require(
        (
            (probabilities >= -1e-8)
            & (probabilities <= 1 + 1e-8)
        ).all(),
        "Probability outside valid bounds.",
    )

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=0,
        ),
        "Probability rows do not sum to one.",
    )

    probabilities = np.clip(
        probabilities,
        0.0,
        1.0,
    )

    return (
        probabilities
        / probabilities.sum(
            axis=1,
            keepdims=True,
        )
    )


# ============================================================
# MODEL ALIGNMENT
# ============================================================

def get_model(frame, model_name):

    selected = frame.loc[
        frame["model"] == model_name
    ].copy()

    require(
        len(selected) == EXPECTED_RECORDS,
        f"Unexpected record count: {model_name}",
    )

    require(
        not selected.duplicated(
            KEY_COLUMNS
        ).any(),
        f"Duplicate predictions: {model_name}",
    )

    require(
        set(selected["fold"]) == EXPECTED_FOLDS,
        f"Incorrect fold coverage: {model_name}",
    )

    return (
        selected
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )


def validate_alignment(
    reference,
    candidate,
    columns,
):

    pd.testing.assert_frame_equal(
        reference[columns].reset_index(
            drop=True
        ),
        candidate[columns].reset_index(
            drop=True
        ),
        check_dtype=False,
        check_exact=True,
    )


def validate_inputs(
    regression,
    direction,
    threshold,
):

    reference = get_model(
        regression,
        "price_persistence",
    )

    direction_reference = get_model(
        direction,
        "price_persistence",
    )

    require(
        reference["ticker"].nunique() == 10,
        "Unexpected stock coverage.",
    )

    require(
        reference["trading_date"].nunique()
        == 500,
        "Unexpected validation date coverage.",
    )

    require(
        (
            reference.groupby("fold")
            .size()
            == 1000
        ).all(),
        "Unexpected fold size.",
    )

    require(
        (
            reference["target_date"]
            > reference["trading_date"]
        ).all(),
        "Invalid target-date alignment.",
    )

    require(
        np.isfinite(
            reference[ACTUAL_COLUMNS]
            .to_numpy(dtype=float)
        ).all(),
        "Invalid actual values.",
    )

    require(
        (reference["close"] > 0).all(),
        "Nonpositive reference prices.",
    )

    expected_direction = classify_direction(
        reference["target_close_return"],
        threshold,
    )

    require(
        np.array_equal(
            expected_direction,
            reference["target_direction"]
            .to_numpy(),
        ),
        "Direction threshold mismatch.",
    )

    validate_alignment(
        reference,
        direction_reference,
        KEY_COLUMNS + ["target_direction"],
    )

    for model_name in regression["model"].unique():

        candidate = get_model(
            regression,
            model_name,
        )

        validate_alignment(
            reference,
            candidate,
            KEY_COLUMNS + ACTUAL_COLUMNS,
        )

        require(
            np.isfinite(
                candidate[RETURN_COLUMNS]
                .to_numpy(dtype=float)
            ).all(),
            f"Invalid regression: {model_name}",
        )

    for model_name in direction["model"].unique():

        candidate = get_model(
            direction,
            model_name,
        )

        validate_alignment(
            direction_reference,
            candidate,
            KEY_COLUMNS + ["target_direction"],
        )

        require(
            candidate["predicted_direction"]
            .isin([0, 1, 2])
            .all(),
            f"Invalid direction: {model_name}",
        )

        probabilities = candidate[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float)

        if not np.isnan(probabilities).all():

            normalize_probabilities(
                probabilities
            )

    print("Regression alignment: PASSED")
    print("Direction alignment: PASSED")
    print("Cross-dataset alignment: PASSED")
    print("Fold coverage: PASSED")
    print("Actual target integrity: PASSED")
    print("Direction threshold: PASSED")
    print("Probability integrity: PASSED")

    return reference, direction_reference


# ============================================================
# OHLC CONSISTENCY
# ============================================================

def repair_ohlc(
    predicted_returns,
    reference_close,
):

    raw = np.asarray(
        predicted_returns,
        dtype=np.float64,
    )

    close = np.asarray(
        reference_close,
        dtype=np.float64,
    )

    require(
        raw.shape == (len(close), 4),
        "Invalid OHLC prediction dimensions.",
    )

    require(
        np.isfinite(raw).all(),
        "Non-finite OHLC predictions.",
    )

    repaired = np.maximum(
        raw.copy(),
        -0.99,
    )

    repaired[:, 1] = np.maximum.reduce(
        [
            repaired[:, 0],
            repaired[:, 1],
            repaired[:, 2],
            repaired[:, 3],
        ]
    )

    repaired[:, 2] = np.minimum.reduce(
        [
            repaired[:, 0],
            repaired[:, 2],
            repaired[:, 3],
        ]
    )

    prices = (
        close[:, None]
        * (1.0 + repaired)
    )

    require(
        (prices > 0).all(),
        "Nonpositive forecast prices.",
    )

    require(
        (
            prices[:, 1]
            >= prices[:, 0]
        ).all()
        and (
            prices[:, 1]
            >= prices[:, 3]
        ).all()
        and (
            prices[:, 2]
            <= prices[:, 0]
        ).all()
        and (
            prices[:, 2]
            <= prices[:, 3]
        ).all()
        and (
            prices[:, 1]
            >= prices[:, 2]
        ).all(),
        "OHLC consistency failed.",
    )

    repaired_rows = int(
        np.any(
            raw != repaired,
            axis=1,
        ).sum()
    )

    return repaired, prices, repaired_rows


# ============================================================
# REGRESSION ENSEMBLE CONSTRUCTION
# ============================================================

def make_regression_prediction(
    name,
    reference,
    predicted_returns,
    threshold,
    configuration,
):

    output = reference.copy()

    raw = np.asarray(
        predicted_returns,
        dtype=np.float64,
    )

    repaired, prices, repaired_rows = (
        repair_ohlc(
            raw,
            reference["close"],
        )
    )

    output["model"] = name
    output["kind"] = "ensemble"
    output["feature_set"] = "ensemble"
    output["base_model"] = "ensemble"
    output["configuration"] = configuration

    for index, target in enumerate(
        PRICE_NAMES
    ):

        output[
            f"raw_predicted_{target}_return"
        ] = raw[:, index]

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

    print(f"\n{name}")
    print(f"Prediction records: {len(output):,}")
    print(f"OHLC repaired rows: {repaired_rows}")
    print("OHLC consistency: PASSED")

    diagnostics = {
        "model": name,
        "records": len(output),
        "repaired_rows": repaired_rows,
    }

    return output, diagnostics


def build_regression_ensembles(
    regression,
    reference,
    threshold,
):

    shallow = get_model(
        regression,
        RF_SHALLOW,
    )[RETURN_COLUMNS].to_numpy(dtype=float)

    moderate = get_model(
        regression,
        RF_MODERATE,
    )[RETURN_COLUMNS].to_numpy(dtype=float)

    rf_average = (
        0.5 * shallow
        + 0.5 * moderate
    )

    composite = np.column_stack(
        [
            get_model(
                regression,
                BENCHMARK_COMPONENTS[target],
            )[
                f"predicted_{target}_return"
            ].to_numpy(dtype=float)

            for target in PRICE_NAMES
        ]
    )

    composite, _, composite_repairs = repair_ohlc(
        composite,
        reference["close"],
    )

    print(
        "Composite component OHLC repairs:",
        composite_repairs,
    )

    configurations = {
        "composite_benchmark": (
            composite,
            "target_specific_benchmark",
        ),
        "random_forest_ensemble": (
            rf_average,
            "equal_weight_shallow_moderate",
        ),
        "hybrid_regression_25": (
            0.25 * rf_average
            + 0.75 * composite,
            "25pct_ai_75pct_benchmark",
        ),
        "hybrid_regression_50": (
            0.50 * rf_average
            + 0.50 * composite,
            "50pct_ai_50pct_benchmark",
        ),
    }

    outputs = []
    diagnostics = []

    for name, (
        returns,
        configuration,
    ) in configurations.items():

        output, diagnostic = (
            make_regression_prediction(
                name,
                reference,
                returns,
                threshold,
                configuration,
            )
        )

        outputs.append(output)
        diagnostics.append(diagnostic)

    return outputs, diagnostics


# ============================================================
# DIRECTION ENSEMBLE CONSTRUCTION
# ============================================================

def make_direction_prediction(
    name,
    reference,
    probabilities,
    configuration,
):

    probabilities = normalize_probabilities(
        probabilities
    )

    output = reference.copy()

    output["model"] = name
    output["kind"] = "ensemble"
    output["feature_set"] = "ensemble"
    output["base_model"] = "ensemble"
    output["configuration"] = configuration

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):

        output[column] = probabilities[:, index]

    output["predicted_direction"] = (
        np.argmax(
            probabilities,
            axis=1,
        ).astype(np.int64)
    )

    print(f"\n{name}")
    print(f"Prediction records: {len(output):,}")
    print("Probability validation: PASSED")

    return output


def build_direction_ensembles(
    direction,
    reference,
):

    shallow = normalize_probabilities(
        get_model(
            direction,
            CLASSIFIER_SHALLOW,
        )[PROBABILITY_COLUMNS]
        .to_numpy(dtype=float)
    )

    moderate = normalize_probabilities(
        get_model(
            direction,
            CLASSIFIER_MODERATE,
        )[PROBABILITY_COLUMNS]
        .to_numpy(dtype=float)
    )

    prior = normalize_probabilities(
        get_model(
            direction,
            "training_class_prior",
        )[PROBABILITY_COLUMNS]
        .to_numpy(dtype=float)
    )

    average = (
        0.5 * shallow
        + 0.5 * moderate
    )

    configurations = {
        "random_forest_probability_ensemble": (
            average,
            "equal_weight_shallow_moderate",
        ),
        "hybrid_probability_25": (
            0.25 * average
            + 0.75 * prior,
            "25pct_ai_75pct_prior",
        ),
        "hybrid_probability_50": (
            0.50 * average
            + 0.50 * prior,
            "50pct_ai_50pct_prior",
        ),
    }

    outputs = []

    for name, (
        probabilities,
        configuration,
    ) in configurations.items():

        output = make_direction_prediction(
            name,
            reference,
            probabilities,
            configuration,
        )

        outputs.append(output)

    return outputs


def regression_to_direction(
    regression_prediction,
    direction_reference,
):

    output = direction_reference.copy()

    validate_alignment(
        regression_prediction,
        direction_reference,
        KEY_COLUMNS + ["target_direction"],
    )

    for column in [
        "model",
        "kind",
        "feature_set",
        "base_model",
        "configuration",
        "predicted_direction",
    ]:

        output[column] = (
            regression_prediction[column]
            .to_numpy()
        )

    for column in PROBABILITY_COLUMNS:

        output[column] = np.nan

    return output


# ============================================================
# REGRESSION METRICS
# ============================================================

def calculate_regression_metrics(
    predictions,
    by_fold=False,
):

    group_columns = [
        "model",
        "kind",
    ]

    if by_fold:

        group_columns.append("fold")

    results = []

    for group_key, group in (
        predictions.groupby(
            group_columns,
            sort=False,
        )
    ):

        metadata = dict(
            zip(group_columns, group_key)
        )

        for target in PRICE_NAMES:

            actual_price = group[
                f"target_{target}"
            ].to_numpy(dtype=float)

            predicted_price = group[
                f"predicted_{target}"
            ].to_numpy(dtype=float)

            actual_return = group[
                f"target_{target}_return"
            ].to_numpy(dtype=float)

            predicted_return = group[
                f"predicted_{target}_return"
            ].to_numpy(dtype=float)

            require(
                (actual_price > 0).all(),
                "Invalid actual price.",
            )

            price_error = (
                predicted_price
                - actual_price
            )

            return_error = (
                predicted_return
                - actual_return
            )

            results.append({
                **metadata,
                "target": target,
                "records": len(group),
                "price_mae": float(
                    np.mean(
                        np.abs(price_error)
                    )
                ),
                "price_rmse": float(
                    np.sqrt(
                        np.mean(
                            price_error ** 2
                        )
                    )
                ),
                "price_mape_pct": float(
                    100 * np.mean(
                        np.abs(
                            price_error
                            / actual_price
                        )
                    )
                ),
                "return_mae_bps": float(
                    10000 * np.mean(
                        np.abs(return_error)
                    )
                ),
                "return_rmse_bps": float(
                    10000 * np.sqrt(
                        np.mean(
                            return_error ** 2
                        )
                    )
                ),
                "return_bias_bps": float(
                    10000 * np.mean(
                        return_error
                    )
                ),
            })

    return pd.DataFrame(results)


# ============================================================
# DIRECTION METRICS
# ============================================================

def calculate_direction_metrics(
    predictions,
    by_fold=False,
):

    group_columns = [
        "model",
        "kind",
    ]

    if by_fold:

        group_columns.append("fold")

    results = []

    class_names = [
        "bearish",
        "sideways",
        "bullish",
    ]

    for group_key, group in (
        predictions.groupby(
            group_columns,
            sort=False,
        )
    ):

        metadata = dict(
            zip(group_columns, group_key)
        )

        actual = group[
            "target_direction"
        ].to_numpy(dtype=int)

        predicted = group[
            "predicted_direction"
        ].to_numpy(dtype=int)

        recalls = []
        f1_scores = []
        class_metrics = {}

        for label, class_name in enumerate(
            class_names
        ):

            true_positive = np.sum(
                (actual == label)
                & (predicted == label)
            )

            support = np.sum(
                actual == label
            )

            predicted_count = np.sum(
                predicted == label
            )

            recall = (
                true_positive / support
                if support else 0.0
            )

            precision = (
                true_positive / predicted_count
                if predicted_count else 0.0
            )

            f1 = (
                2 * precision * recall
                / (precision + recall)
                if precision + recall else 0.0
            )

            recalls.append(recall)
            f1_scores.append(f1)

            class_metrics[
                f"{class_name}_recall"
            ] = float(recall)

        probabilities = group[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float)

        log_loss = np.nan
        multiclass_brier = np.nan

        if not np.isnan(
            probabilities
        ).all():

            probabilities = (
                normalize_probabilities(
                    probabilities
                )
            )

            true_class_probability = (
                probabilities[
                    np.arange(len(actual)),
                    actual,
                ]
            )

            log_loss = float(
                -np.mean(
                    np.log(
                        np.clip(
                            true_class_probability,
                            1e-15,
                            1.0,
                        )
                    )
                )
            )

            one_hot = np.eye(3)[actual]

            multiclass_brier = float(
                np.mean(
                    np.sum(
                        (
                            probabilities
                            - one_hot
                        ) ** 2,
                        axis=1,
                    )
                )
            )

        results.append({
            **metadata,
            "records": len(group),
            "accuracy_pct": float(
                100 * np.mean(
                    actual == predicted
                )
            ),
            "balanced_accuracy_pct": float(
                100 * np.mean(recalls)
            ),
            "macro_f1": float(
                np.mean(f1_scores)
            ),
            "log_loss": log_loss,
            "multiclass_brier": multiclass_brier,
            **class_metrics,
        })

    return pd.DataFrame(results)


# ============================================================
# BENCHMARK COMPARISON
# ============================================================

def compare_benchmarks(
    pooled_metrics,
    fold_metrics,
):

    results = []

    for target in PRICE_NAMES:

        target_metrics = pooled_metrics.loc[
            pooled_metrics["target"] == target
        ]

        benchmarks = target_metrics.loc[
            target_metrics["kind"] == "benchmark"
        ]

        benchmark = benchmarks.loc[
            benchmarks["return_mae_bps"].idxmin()
        ]

        benchmark_name = benchmark["model"]

        benchmark_mae = float(
            benchmark["return_mae_bps"]
        )

        benchmark_folds = (
            fold_metrics.loc[
                (
                    fold_metrics["model"]
                    == benchmark_name
                )
                & (
                    fold_metrics["target"]
                    == target
                )
            ]
            .set_index("fold")[
                "return_mae_bps"
            ]
            .sort_index()
        )

        candidates = target_metrics.loc[
            target_metrics["kind"] != "benchmark"
        ]

        for _, candidate in candidates.iterrows():

            candidate_mae = float(
                candidate["return_mae_bps"]
            )

            candidate_folds = (
                fold_metrics.loc[
                    (
                        fold_metrics["model"]
                        == candidate["model"]
                    )
                    & (
                        fold_metrics["target"]
                        == target
                    )
                ]
                .set_index("fold")[
                    "return_mae_bps"
                ]
                .sort_index()
            )

            require(
                candidate_folds.index.equals(
                    benchmark_folds.index
                ),
                "Benchmark fold alignment failed.",
            )

            improvement = (
                100
                * (
                    benchmark_mae
                    - candidate_mae
                )
                / benchmark_mae
            )

            results.append({
                "model": candidate["model"],
                "kind": candidate["kind"],
                "target": target,
                "benchmark": benchmark_name,
                "return_mae_bps": candidate_mae,
                "benchmark_return_mae_bps":
                    benchmark_mae,
                "improvement_pct": improvement,
                "folds_won": int(
                    (
                        candidate_folds
                        < benchmark_folds
                    ).sum()
                ),
                "beats_benchmark": bool(
                    candidate_mae < benchmark_mae
                ),
            })

    return pd.DataFrame(results)


# ============================================================
# RESULT PRESENTATION
# ============================================================

def print_results(
    regression_metrics,
    direction_metrics,
    benchmark_comparison,
):

    heading("ENSEMBLE REGRESSION PERFORMANCE")

    print(
        regression_metrics.pivot(
            index="model",
            columns="target",
            values="return_mae_bps",
        )[PRICE_NAMES]
        .sort_values("close")
        .round(4)
        .to_string()
    )

    heading("ENSEMBLE BENCHMARK COMPARISON")

    ensemble_comparison = (
        benchmark_comparison.loc[
            benchmark_comparison["kind"]
            == "ensemble"
        ]
    )

    for target in PRICE_NAMES:

        print(f"\nTARGET: {target.upper()}")

        selected = ensemble_comparison.loc[
            ensemble_comparison["target"]
            == target
        ]

        print(
            selected[
                [
                    "model",
                    "return_mae_bps",
                    "benchmark_return_mae_bps",
                    "improvement_pct",
                    "folds_won",
                    "beats_benchmark",
                ]
            ]
            .sort_values("return_mae_bps")
            .round(4)
            .to_string(index=False)
        )

    heading("ALL DIRECTION MODELS")

    print(
        direction_metrics[
            [
                "model",
                "accuracy_pct",
                "balanced_accuracy_pct",
                "macro_f1",
            ]
        ]
        .sort_values(
            "macro_f1",
            ascending=False,
        )
        .round(4)
        .to_string(index=False)
    )

    heading("PROBABILITY ENSEMBLE PERFORMANCE")

    print(
        direction_metrics.dropna(
            subset=["log_loss"]
        )[
            [
                "model",
                "log_loss",
                "multiclass_brier",
            ]
        ]
        .sort_values("log_loss")
        .round(6)
        .to_string(index=False)
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    heading("ENSEMBLE MODEL DEVELOPMENT")

    source_hashes = get_source_hashes()

    regression, direction, threshold = (
        load_inputs()
    )

    print(
        f"Source regression records: "
        f"{len(regression):,}"
    )

    print(
        f"Source direction records: "
        f"{len(direction):,}"
    )

    print(
        f"Sideways threshold: "
        f"{threshold:.6f}"
    )

    heading("INPUT VALIDATION")

    reference, direction_reference = (
        validate_inputs(
            regression,
            direction,
            threshold,
        )
    )

    heading("REGRESSION ENSEMBLES")

    regression_ensembles, diagnostics = (
        build_regression_ensembles(
            regression,
            reference,
            threshold,
        )
    )

    heading("PROBABILITY ENSEMBLES")

    probability_ensembles = (
        build_direction_ensembles(
            direction,
            direction_reference,
        )
    )

    derived_directions = [
        regression_to_direction(
            prediction,
            direction_reference,
        )
        for prediction in regression_ensembles
    ]

    all_regression = pd.concat(
        [regression] + regression_ensembles,
        ignore_index=True,
    )

    all_direction = pd.concat(
        [direction]
        + probability_ensembles
        + derived_directions,
        ignore_index=True,
    )

    heading("OUTPUT VALIDATION")

    require(
        len(all_regression) == 80000,
        "Unexpected combined regression count.",
    )

    require(
        len(all_direction) == 170000,
        "Unexpected combined direction count.",
    )

    require(
        not all_regression.duplicated(
            ["model"] + KEY_COLUMNS
        ).any(),
        "Duplicate regression predictions.",
    )

    require(
        not all_direction.duplicated(
            ["model"] + KEY_COLUMNS
        ).any(),
        "Duplicate direction predictions.",
    )

    for frame in [
        all_regression,
        all_direction,
    ]:

        require(
            (
                frame.groupby("model").size()
                == EXPECTED_RECORDS
            ).all(),
            "Incomplete model coverage.",
        )

    print("Prediction record counts: PASSED")
    print("Duplicate validation: PASSED")
    print("Complete model coverage: PASSED")

    heading("CALCULATING EVALUATION METRICS")

    pooled_regression = (
        calculate_regression_metrics(
            all_regression
        )
    )

    fold_regression = (
        calculate_regression_metrics(
            all_regression,
            by_fold=True,
        )
    )

    pooled_direction = (
        calculate_direction_metrics(
            all_direction
        )
    )

    fold_direction = (
        calculate_direction_metrics(
            all_direction,
            by_fold=True,
        )
    )

    benchmark_comparison = compare_benchmarks(
        pooled_regression,
        fold_regression,
    )

    print_results(
        pooled_regression,
        pooled_direction,
        benchmark_comparison,
    )

    require(
        source_hashes == get_source_hashes(),
        "Original source files were modified.",
    )

    print("\nOriginal dataset integrity: PASSED")

    heading("SAVING ENSEMBLE RESULTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_csv(
        pooled_regression,
        "pooled_regression.csv",
    )

    save_csv(
        fold_regression,
        "fold_regression.csv",
    )

    save_csv(
        pooled_direction,
        "pooled_direction.csv",
    )

    save_csv(
        fold_direction,
        "fold_direction.csv",
    )

    save_csv(
        benchmark_comparison,
        "benchmark_comparison.csv",
    )

    save_csv(
        pd.DataFrame(diagnostics),
        "ensemble_diagnostics.csv",
    )

    save_parquet(
        all_regression,
        "regression_predictions.parquet",
    )

    save_parquet(
        all_direction,
        "direction_predictions.parquet",
    )

    manifest = {
        "experiment": "fixed_weight_ensembles",
        "evaluation_type":
            "exploratory_walk_forward",
        "walk_forward_folds": 5,
        "validation_observations": 5000,
        "sideways_threshold": threshold,
        "source_hashes": source_hashes,
        "benchmark_components":
            BENCHMARK_COMPONENTS,
        "regression_components": [
            RF_SHALLOW,
            RF_MODERATE,
        ],
        "classification_components": [
            CLASSIFIER_SHALLOW,
            CLASSIFIER_MODERATE,
        ],
        "ai_weights": [
            0.25,
            0.50,
            1.00,
        ],
        "new_regression_ensembles": 4,
        "new_probability_ensembles": 3,
        "regression_prediction_records":
            len(all_regression),
        "direction_prediction_records":
            len(all_direction),
        "weights_optimised_on_validation": False,
        "components_selected_using_development_results":
            True,
        "held_out_test_accessed": False,
        "production_model_selected": False,
        "independent_confirmation_required": True,
    }

    with (
        OUTPUT_DIR / "ensemble_manifest.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            manifest,
            handle,
            indent=4,
        )

    print("ensemble_manifest.json: saved")

    heading("FINAL SUMMARY")

    print("Walk-forward folds: 5")
    print("Validation observations: 5,000")
    print("Regression ensemble configurations: 4")
    print("Probability ensemble configurations: 3")
    print("New model training runs: 0")

    print(
        f"Regression prediction records: "
        f"{len(all_regression):,}"
    )

    print(
        f"Direction prediction records: "
        f"{len(all_direction):,}"
    )

    print("OHLC validation: PASSED")
    print("Probability validation: PASSED")
    print("Original datasets: UNCHANGED")
    print("Held-out test dataset: NOT ACCESSED")
    print("Production model selection: DEFERRED")

    print(
        f"Results saved to: {OUTPUT_DIR}"
    )

    print(
        "\nENSEMBLE MODEL DEVELOPMENT: PASSED"
    )


if __name__ == "__main__":
    main()