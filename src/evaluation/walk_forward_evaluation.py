import warnings

import numpy as np
import pandas as pd
import sklearn
import xgboost
import lightgbm

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.utils.class_weight import (
    compute_sample_weight,
)

from src.evaluation.walk_forward import (
    MODEL_DATA_DIR,
    SPLIT_DIR,
    OUTPUT_DIR,
    FOLD_DIR,
    load_development_data,
)

from src.models.preprocessing import (
    load_json,
    save_json,
    save_parquet,
    file_sha256,
    apply_preprocessor,
)

from src.models.baseline_regression import (
    PRICE_NAMES,
    RETURN_TARGETS,
    PRICE_TARGETS,
    build_models as build_linear_models,
    repair_ohlc,
)

from src.models.baseline_classification import (
    build_models as build_logistic_models,
)

from src.models.random_forest import (
    build_models as build_forest_models,
)

from src.models.gradient_boosting import (
    build_models as build_boosting_models,
)

from src.evaluation.naive_benchmarks import (
    generate_benchmarks,
    regression_metrics,
    classification_metrics,
    classify_direction,
)


# ============================================================
# CONFIGURATION
# ============================================================

RESULT_DIR = OUTPUT_DIR / "evaluation"

CLASSES = np.array([0, 1, 2])

PROBABILITY_COLUMNS = [
    "probability_bearish",
    "probability_sideways",
    "probability_bullish",
]

IDENTITY_COLUMNS = [
    "ticker",
    "trading_date",
    "target_date",
    "close",
    "target_direction",
] + PRICE_TARGETS + RETURN_TARGETS


# ============================================================
# BUILD ALL MODEL CONFIGURATIONS
# ============================================================

def build_all_models():

    linear = build_linear_models()

    logistic = build_logistic_models()

    forest = build_forest_models()

    xgb, _, _ = build_boosting_models(
        "xgboost"
    )

    lgbm, _, _ = build_boosting_models(
        "lightgbm"
    )

    models = {
        **linear,
        **logistic,
        **forest,
        **xgb,
        **lgbm,
    }

    assert len(models) == 13

    return models


# ============================================================
# LOAD AND VERIFY INDEPENDENT FOLD
# ============================================================

def load_fold(
    development,
    fold_number,
    source_hashes,
):

    path = FOLD_DIR / (
        f"fold_{fold_number:02d}"
    )

    manifest = load_json(
        path / "fold_manifest.json"
    )

    preprocessor = load_json(
        path / "preprocessing_manifest.json"
    )

    if (
        manifest["source_files"]
        != source_hashes
    ):

        raise ValueError(
            "Fold source data does not match "
            "current development dataset."
        )

    if not preprocessor["walk_forward"]:

        raise ValueError(
            "Invalid fold preprocessor."
        )

    assert preprocessor["fold"] == fold_number

    assert preprocessor["fitted_on"] == (
        "training_only"
    )

    for filename, expected_hash in (
        manifest["output_files"].items()
    ):

        actual_hash = file_sha256(
            path / filename
        )

        if actual_hash != expected_hash:

            raise ValueError(
                f"Fold {fold_number}: "
                f"{filename} has changed."
            )

    features = list(
        preprocessor["selected_features"]
    )

    if len(features) != len(set(features)):

        raise ValueError(
            "Duplicate model feature names."
        )

    if any(
        column.startswith("target_")
        or column in [
            "ticker",
            "trading_date",
            "close",
        ]
        for column in features
    ):

        raise ValueError(
            "Potential feature leakage."
        )

    datasets = {}

    for name, date_key in [
        ("train", "training_dates"),
        ("validation", "validation_dates"),
    ]:

        dates = pd.to_datetime(
            manifest[date_key]
        )

        raw = development.loc[
            development["trading_date"].isin(
                dates
            )
        ].copy().reset_index(drop=True)

        processed = pd.read_parquet(
            path / f"{name}.parquet"
        ).reset_index(drop=True)

        assert len(raw) == len(processed)

        expected = raw[
            IDENTITY_COLUMNS
        ].copy()

        actual = processed[
            IDENTITY_COLUMNS
        ].copy()

        for column in [
            "trading_date",
            "target_date",
        ]:

            expected[column] = pd.to_datetime(
                expected[column]
            ).astype("datetime64[ms]")

            actual[column] = pd.to_datetime(
                actual[column]
            ).astype("datetime64[ms]")

        pd.testing.assert_frame_equal(
            expected,
            actual,
            check_exact=True,
        )

        replayed = apply_preprocessor(
            raw,
            preprocessor,
        )

        pd.testing.assert_frame_equal(
            replayed.reset_index(drop=True),
            processed[features],
            check_exact=True,
        )

        assert np.isfinite(
            processed[features].to_numpy(
                dtype=float
            )
        ).all()

        datasets[name] = {
            "raw": raw,
            "processed": processed,
        }

    train = datasets["train"]["raw"]

    validation = datasets[
        "validation"
    ]["raw"]

    assert (
        train["target_date"].max()
        < validation["trading_date"].min()
    )

    assert len(train) == manifest[
        "training_rows"
    ]

    assert len(validation) == manifest[
        "validation_rows"
    ]

    print(
        f"Fold {fold_number} data integrity: PASSED"
    )

    return datasets, features


# ============================================================
# VOLATILITY-SCALED RANGE BENCHMARK
# ============================================================

def volatility_range_benchmark(
    train,
    validation,
):

    train_atr = pd.to_numeric(
        train["atr_pct_14"],
        errors="raise",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    train_atr = train_atr.where(
        train_atr > 0
    )

    valid = train_atr.notna()

    if not valid.any():

        raise ValueError(
            "No valid training ATR values."
        )

    # Estimate scaling factors from training only.

    high_factor = float(
        (
            train.loc[
                valid,
                "target_high_return",
            ]
            / train_atr.loc[valid]
        ).median()
    )

    low_factor = float(
        (
            train.loc[
                valid,
                "target_low_return",
            ]
            / train_atr.loc[valid]
        ).median()
    )

    atr_median = float(
        train_atr.median()
    )

    validation_atr = pd.to_numeric(
        validation["atr_pct_14"],
        errors="raise",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    validation_atr = (
        validation_atr.where(
            validation_atr > 0
        ).fillna(atr_median)
    ).to_numpy(dtype=float)

    predictions = np.zeros(
        (len(validation), 4),
        dtype=float,
    )

    predictions[:, 1] = np.maximum(
        high_factor * validation_atr,
        0,
    )

    predictions[:, 2] = np.minimum(
        low_factor * validation_atr,
        0,
    )

    return predictions, {
        "high_factor": high_factor,
        "low_factor": low_factor,
        "training_atr_median": atr_median,
    }


# ============================================================
# VALIDATE AND NORMALISE CLASS PROBABILITIES
# ============================================================

def normalize_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 3
    ):

        raise ValueError(
            "Invalid probability dimensions."
        )

    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Invalid probability values."
        )

    row_sums = probabilities.sum(
        axis=1,
        keepdims=True,
    )

    np.testing.assert_allclose(
        row_sums,
        1,
        rtol=0,
        atol=1e-6,
    )

    return probabilities / row_sums


# ============================================================
# RECORD REGRESSION PREDICTIONS
# ============================================================

def record_regression(
    name,
    kind,
    fold_number,
    validation,
    predicted_returns,
    threshold,
):

    predicted_returns = np.asarray(
        predicted_returns,
        dtype=float,
    )

    assert predicted_returns.shape == (
        len(validation),
        4,
    )

    if not np.isfinite(
        predicted_returns
    ).all():

        raise ValueError(
            f"{name}: non-finite predictions."
        )

    close = validation[
        "close"
    ].to_numpy(dtype=float)

    (
        repaired_returns,
        repaired_prices,
        diagnostics,
    ) = repair_ohlc(
        predicted_returns,
        close,
    )

    output = validation[
        IDENTITY_COLUMNS
    ].copy()

    output["model"] = name

    output["kind"] = kind

    output["fold"] = fold_number

    for index, target in enumerate(
        PRICE_NAMES
    ):

        output[
            f"raw_predicted_{target}_return"
        ] = predicted_returns[:, index]

        output[
            f"predicted_{target}_return"
        ] = repaired_returns[:, index]

        output[
            f"predicted_{target}"
        ] = repaired_prices[:, index]

    output[
        "predicted_direction"
    ] = classify_direction(
        repaired_returns[:, 3],
        threshold,
    )

    direction_output = output[
        [
            "ticker",
            "trading_date",
            "target_date",
            "target_direction",
            "predicted_direction",
            "model",
            "kind",
            "fold",
        ]
    ].copy()

    for column in PROBABILITY_COLUMNS:

        direction_output[column] = np.nan

    return (
        output,
        direction_output,
        diagnostics,
    )


# ============================================================
# RECORD CLASSIFICATION PREDICTIONS
# ============================================================

def record_classification(
    name,
    kind,
    fold_number,
    validation,
    probabilities,
):

    probabilities = normalize_probabilities(
        probabilities
    )

    assert len(probabilities) == len(validation)

    output = validation[
        [
            "ticker",
            "trading_date",
            "target_date",
            "target_direction",
        ]
    ].copy()

    output["model"] = name

    output["kind"] = kind

    output["fold"] = fold_number

    output["predicted_direction"] = CLASSES[
        np.argmax(
            probabilities,
            axis=1,
        )
    ]

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):

        output[column] = probabilities[:, index]

    return output


# ============================================================
# TRAIN AND EVALUATE ONE FOLD
# ============================================================

def evaluate_fold(
    development,
    fold_number,
    source_hashes,
    threshold,
):

    datasets, features = load_fold(
        development,
        fold_number,
        source_hashes,
    )

    train_raw = datasets["train"]["raw"]

    validation_raw = datasets[
        "validation"
    ]["raw"]

    train = datasets["train"]["processed"]

    validation = datasets[
        "validation"
    ]["processed"]

    X_train = train[features]

    X_validation = validation[features]

    y_regression = train[
        RETURN_TARGETS
    ]

    y_classification = train[
        "target_direction"
    ].to_numpy(dtype=int)

    np.testing.assert_array_equal(
        np.unique(y_classification),
        CLASSES,
    )

    balanced_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_classification,
    )

    regression_frames = []

    direction_frames = []

    diagnostic_rows = []

    # --------------------------------------------------------
    # Original naive benchmarks
    # --------------------------------------------------------

    benchmarks, _, _ = generate_benchmarks(
        train_raw,
        validation_raw,
    )

    volatility_predictions, volatility_config = (
        volatility_range_benchmark(
            train_raw,
            validation_raw,
        )
    )

    benchmarks[
        "volatility_scaled_range"
    ] = volatility_predictions

    for name, predictions in benchmarks.items():

        (
            regression_output,
            direction_output,
            diagnostics,
        ) = record_regression(
            name,
            "benchmark",
            fold_number,
            validation_raw,
            predictions,
            threshold,
        )

        regression_frames.append(
            regression_output
        )

        direction_frames.append(
            direction_output
        )

        diagnostic_rows.append({
            "fold": fold_number,
            "model": name,
            **diagnostics,
        })

        print(
            f"{name}: evaluation COMPLETE"
        )

    # --------------------------------------------------------
    # Training class-prior benchmark
    # --------------------------------------------------------

    counts = np.bincount(
        y_classification,
        minlength=3,
    )

    probabilities = np.tile(
        counts / counts.sum(),
        (len(validation), 1),
    )

    direction_frames.append(
        record_classification(
            "training_class_prior",
            "benchmark",
            fold_number,
            validation_raw,
            probabilities,
        )
    )

    # --------------------------------------------------------
    # Train all 13 machine learning configurations
    # --------------------------------------------------------

    models = build_all_models()

    for model_index, (
        name,
        model,
    ) in enumerate(
        models.items(),
        start=1,
    ):

        print(
            f"Fold {fold_number} | "
            f"Model {model_index}/13 | "
            f"TRAINING: {name}"
        )

        if name.endswith("_regression") and (
            "logistic" not in name
        ):

            task = "regression"

        elif name.endswith("_regressor"):

            task = "regression"

        else:

            task = "classification"

        if task == "regression":

            model.fit(
                X_train,
                y_regression,
            )

            predicted_returns = model.predict(
                X_validation
            )

            (
                regression_output,
                direction_output,
                diagnostics,
            ) = record_regression(
                name,
                "machine_learning",
                fold_number,
                validation_raw,
                predicted_returns,
                threshold,
            )

            regression_frames.append(
                regression_output
            )

            direction_frames.append(
                direction_output
            )

            diagnostic_rows.append({
                "fold": fold_number,
                "model": name,
                **diagnostics,
            })

        else:

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    ConvergenceWarning,
                )

                if name in [
                    "balanced_xgboost_classifier",
                    "balanced_lightgbm_classifier",
                ]:

                    model.fit(
                        X_train,
                        y_classification,
                        sample_weight=balanced_weights,
                    )

                else:

                    model.fit(
                        X_train,
                        y_classification,
                    )

            np.testing.assert_array_equal(
                model.classes_,
                CLASSES,
            )

            probabilities = model.predict_proba(
                X_validation
            )

            direction_frames.append(
                record_classification(
                    name,
                    "machine_learning",
                    fold_number,
                    validation_raw,
                    probabilities,
                )
            )

        print(
            f"Fold {fold_number} | "
            f"{name}: COMPLETE"
        )

    regression = pd.concat(
        regression_frames,
        ignore_index=True,
    )

    direction = pd.concat(
        direction_frames,
        ignore_index=True,
    )

    assert regression["model"].nunique() == 10

    assert direction["model"].nunique() == 19

    assert len(regression) == (
        len(validation) * 10
    )

    assert len(direction) == (
        len(validation) * 19
    )

    return (
        regression,
        direction,
        diagnostic_rows,
        volatility_config,
    )


# ============================================================
# REGRESSION METRICS
# ============================================================

def calculate_regression_metrics(
    predictions,
    grouped_by,
):

    results = []

    for keys, group in predictions.groupby(
        grouped_by,
        sort=False,
    ):

        if not isinstance(keys, tuple):

            keys = (keys,)

        identity = dict(
            zip(grouped_by, keys)
        )

        for target in PRICE_NAMES:

            metrics = regression_metrics(
                group[
                    f"target_{target}"
                ].to_numpy(dtype=float),

                group[
                    f"predicted_{target}"
                ].to_numpy(dtype=float),

                group[
                    f"target_{target}_return"
                ].to_numpy(dtype=float),

                group[
                    f"predicted_{target}_return"
                ].to_numpy(dtype=float),
            )

            results.append({
                **identity,
                "target": target,
                **metrics,
            })

    return pd.DataFrame(results)


# ============================================================
# DIRECTION METRICS
# ============================================================

def calculate_direction_metrics(
    predictions,
    grouped_by,
):

    results = []

    for keys, group in predictions.groupby(
        grouped_by,
        sort=False,
    ):

        if not isinstance(keys, tuple):

            keys = (keys,)

        identity = dict(
            zip(grouped_by, keys)
        )

        actual = group[
            "target_direction"
        ].to_numpy(dtype=int)

        predicted = group[
            "predicted_direction"
        ].to_numpy(dtype=int)

        metrics = classification_metrics(
            actual,
            predicted,
        )

        probabilities = group[
            PROBABILITY_COLUMNS
        ]

        if probabilities.notna().all().all():

            probabilities = normalize_probabilities(
                probabilities.to_numpy(dtype=float)
            )

            metrics["log_loss"] = float(
                log_loss(
                    actual,
                    probabilities,
                    labels=CLASSES,
                )
            )

            observed = (
                actual[:, None]
                == CLASSES[None, :]
            ).astype(float)

            metrics["multiclass_brier"] = float(
                np.mean(
                    np.sum(
                        (probabilities - observed) ** 2,
                        axis=1,
                    )
                )
            )

        else:

            if probabilities.notna().any().any():

                raise ValueError(
                    "Incomplete probability records."
                )

            metrics["log_loss"] = np.nan

            metrics["multiclass_brier"] = np.nan

        results.append({
            **identity,
            **metrics,
        })

    return pd.DataFrame(results)


# ============================================================
# COMPARE WITH POOLED NAIVE BENCHMARKS
# ============================================================

def compare_pooled_benchmarks(
    pooled,
    fold_metrics,
):

    naive = pooled.loc[
        pooled["kind"] == "benchmark"
    ]

    best = naive.loc[
        naive.groupby(
            "target"
        )["return_mae_bps"].idxmin()
    ][
        [
            "target",
            "model",
            "return_mae_bps",
        ]
    ].rename(
        columns={
            "model": "best_naive_benchmark",

            "return_mae_bps":
                "benchmark_return_mae_bps",
        }
    )

    comparison = pooled.loc[
        pooled["kind"] == "machine_learning"
    ].merge(
        best,
        on="target",
        validate="many_to_one",
    )

    comparison["improvement_pct"] = (
        (
            comparison[
                "benchmark_return_mae_bps"
            ]
            - comparison["return_mae_bps"]
        )
        / comparison[
            "benchmark_return_mae_bps"
        ]
        * 100
    )

    # Count fold-level wins against the same fixed
    # pooled benchmark, rather than changing the
    # benchmark to the best one after every fold.

    wins = []

    for _, row in comparison.iterrows():

        model_rows = fold_metrics.loc[
            (
                fold_metrics["model"]
                == row["model"]
            )
            & (
                fold_metrics["target"]
                == row["target"]
            )
        ]

        benchmark_rows = fold_metrics.loc[
            (
                fold_metrics["model"]
                == row["best_naive_benchmark"]
            )
            & (
                fold_metrics["target"]
                == row["target"]
            )
        ]

        paired = model_rows.merge(
            benchmark_rows,
            on="fold",
            suffixes=("_model", "_benchmark"),
            validate="one_to_one",
        )

        assert len(paired) == 5

        wins.append(
            int(
                (
                    paired[
                        "return_mae_bps_model"
                    ]
                    < paired[
                        "return_mae_bps_benchmark"
                    ]
                ).sum()
            )
        )

    comparison["folds_won"] = wins

    comparison["beats_benchmark"] = (
        comparison["improvement_pct"] > 0
    )

    return comparison


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("WALK-FORWARD MODEL EVALUATION")

    print("=" * 75)

    manifest = load_json(
        OUTPUT_DIR
        / "walk_forward_manifest.json"
    )

    (
        development,
        _,
        source_hashes,
        _,
    ) = load_development_data()

    assert manifest["source_files"] == (
        source_hashes
    )

    threshold = float(
        manifest["sideways_threshold"]
    )

    regression_frames = []

    direction_frames = []

    diagnostic_rows = []

    volatility_settings = {}

    for summary in manifest["folds"]:

        fold_number = summary["fold"]

        print("\n" + "=" * 75)

        print(
            f"EVALUATING FOLD {fold_number}"
        )

        print("=" * 75)

        (
            regression,
            direction,
            diagnostics,
            volatility_config,
        ) = evaluate_fold(
            development,
            fold_number,
            source_hashes,
            threshold,
        )

        regression_frames.append(
            regression
        )

        direction_frames.append(
            direction
        )

        diagnostic_rows.extend(
            diagnostics
        )

        volatility_settings[
            str(fold_number)
        ] = volatility_config

        print(
            f"Fold {fold_number}: COMPLETE"
        )

    # --------------------------------------------------------
    # Pool all out-of-sample predictions
    # --------------------------------------------------------

    regression = pd.concat(
        regression_frames,
        ignore_index=True,
    )

    direction = pd.concat(
        direction_frames,
        ignore_index=True,
    )

    for frame in [
        regression,
        direction,
    ]:

        if frame.duplicated(
            [
                "model",
                "ticker",
                "trading_date",
            ]
        ).any():

            raise ValueError(
                "Duplicate out-of-sample predictions."
            )

        for column in [
            "trading_date",
            "target_date",
        ]:

            frame[column] = pd.to_datetime(
                frame[column]
            ).astype("datetime64[ms]")

    assert len(regression) == 50000

    assert len(direction) == 95000

    assert (
        regression.groupby(
            "model"
        ).size() == 5000
    ).all()

    assert (
        direction.groupby(
            "model"
        ).size() == 5000
    ).all()

    print(
        "Out-of-sample prediction integrity: PASSED"
    )

    # --------------------------------------------------------
    # Calculate pooled and per-fold metrics
    # --------------------------------------------------------

    pooled_regression = (
        calculate_regression_metrics(
            regression,
            ["model", "kind"],
        )
    )

    fold_regression = (
        calculate_regression_metrics(
            regression,
            ["fold", "model", "kind"],
        )
    )

    pooled_direction = (
        calculate_direction_metrics(
            direction,
            ["model", "kind"],
        )
    )

    fold_direction = (
        calculate_direction_metrics(
            direction,
            ["fold", "model", "kind"],
        )
    )

    ticker_regression = (
        calculate_regression_metrics(
            regression,
            ["model", "kind", "ticker"],
        )
    )

    comparison = compare_pooled_benchmarks(
        pooled_regression,
        fold_regression,
    )

    # --------------------------------------------------------
    # Display pooled regression results
    # --------------------------------------------------------

    print("\nPOOLED REGRESSION LEADERBOARD")

    print("=" * 75)

    table = pooled_regression.pivot(
        index="model",
        columns="target",
        values="return_mae_bps",
    ).reindex(
        columns=PRICE_NAMES
    ).sort_values("close")

    print(
        table.round(4).to_string()
    )

    print("\nPOOLED BENCHMARK COMPARISON")

    print("=" * 75)

    print(
        comparison[
            [
                "model",
                "target",
                "return_mae_bps",
                "best_naive_benchmark",
                "benchmark_return_mae_bps",
                "improvement_pct",
                "folds_won",
                "beats_benchmark",
            ]
        ].sort_values(
            ["target", "return_mae_bps"]
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Display directional performance
    # --------------------------------------------------------

    print("\nPOOLED DIRECTION LEADERBOARD")

    print("=" * 75)

    print(
        pooled_direction[
            [
                "model",
                "accuracy_pct",
                "balanced_accuracy_pct",
                "macro_f1",
            ]
        ].sort_values(
            "macro_f1",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nPOOLED PROBABILITY PERFORMANCE")

    print("=" * 75)

    print(
        pooled_direction.dropna(
            subset=["log_loss"]
        )[
            [
                "model",
                "log_loss",
                "multiclass_brier",
            ]
        ].sort_values(
            "log_loss"
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Verify original datasets were not modified
    # --------------------------------------------------------

    for filename, expected_hash in (
        source_hashes.items()
    ):

        assert file_sha256(
            SPLIT_DIR / filename
        ) == expected_hash

    print(
        "\nOriginal data integrity: PASSED"
    )

    # --------------------------------------------------------
    # Save evaluation results
    # --------------------------------------------------------

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_outputs = {
        "pooled_regression_metrics.csv":
            pooled_regression,

        "fold_regression_metrics.csv":
            fold_regression,

        "pooled_direction_metrics.csv":
            pooled_direction,

        "fold_direction_metrics.csv":
            fold_direction,

        "regression_metrics_by_ticker.csv":
            ticker_regression,

        "benchmark_comparison.csv":
            comparison,

        "ohlc_diagnostics.csv":
            pd.DataFrame(diagnostic_rows),
    }

    print("\nSAVING RESULTS")

    print("=" * 75)

    for filename, frame in (
        csv_outputs.items()
    ):

        frame.to_csv(
            RESULT_DIR / filename,
            index=False,
        )

        print(
            f"{filename}: saved"
        )

    save_parquet(
        regression,
        RESULT_DIR
        / "regression_predictions.parquet",
    )

    save_parquet(
        direction,
        RESULT_DIR
        / "direction_predictions.parquet",
    )

    # --------------------------------------------------------
    # Save evaluation manifest
    # --------------------------------------------------------

    evaluation_manifest = {
        "version": 1,

        "evaluation_method":
            "expanding_window_walk_forward",

        "fold_count": len(
            manifest["folds"]
        ),

        "model_configurations": 13,

        "model_configuration_training_runs": 65,

        "price_benchmark_count": 5,

        "probabilistic_direction_benchmark_count": 1,

        "validation_observations":
            5000,

        "regression_prediction_records":
            len(regression),

        "direction_prediction_records":
            len(direction),

        "sideways_threshold": threshold,

        "source_files": source_hashes,

        "walk_forward_manifest_sha256":
            file_sha256(
                OUTPUT_DIR
                / "walk_forward_manifest.json"
            ),

        "volatility_benchmark_parameters":
            volatility_settings,

        "package_versions": {
            "scikit_learn":
                sklearn.__version__,

            "xgboost":
                xgboost.__version__,

            "lightgbm":
                lightgbm.__version__,
        },

        "preprocessing_policy":
            "independent_fold_training_only",

        "hyperparameter_tuning_completed": False,

        "probability_calibration_completed": False,

        "test_evaluated": False,
    }

    save_json(
        evaluation_manifest,
        RESULT_DIR
        / "evaluation_manifest.json",
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nFINAL SUMMARY")

    print("=" * 75)

    print("Walk-forward folds evaluated: 5")

    print("Machine learning configurations: 13")

    print("Configuration training runs: 65")

    print("Price benchmarks: 5")

    print("Probabilistic direction benchmarks: 1")

    print(
        f"Regression prediction records: "
        f"{len(regression):,}"
    )

    print(
        f"Direction prediction records: "
        f"{len(direction):,}"
    )

    print("Independent fold preprocessing: VERIFIED")

    print("Duplicate prediction validation: PASSED")

    print("Original datasets: UNCHANGED")

    print("Held-out test dataset: NOT ACCESSED")

    print(
        f"Results saved to: {RESULT_DIR}"
    )

    print(
        "\nWALK-FORWARD MODEL EVALUATION: PASSED"
    )


if __name__ == "__main__":
    main()
    