import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
)

from src.evaluation.naive_benchmarks import (
    regression_metrics,
    classification_metrics,
    classify_direction,
    file_sha256,
)

from src.models.preprocessing import (
    apply_preprocessor,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_DATA_DIR = (
    ROOT / "data" / "processed" / "model_data"
)

SPLIT_DIR = MODEL_DATA_DIR / "splits"

PREPROCESSED_DIR = (
    MODEL_DATA_DIR / "preprocessed"
)

BENCHMARK_DIR = MODEL_DATA_DIR / "benchmarks"

RESULT_DIR = (
    MODEL_DATA_DIR / "baseline_regression"
)

MODEL_DIR = (
    ROOT / "models" / "baseline_regression"
)


# ============================================================
# CONFIGURATION
# ============================================================

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

RETURN_TARGETS = [
    f"target_{name}_return"
    for name in PRICE_NAMES
]

PRICE_TARGETS = [
    f"target_{name}"
    for name in PRICE_NAMES
]

RIDGE_ALPHA = 100.0


# ============================================================
# UTILITIES
# ============================================================

def load_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_datasets():

    preprocessor = load_json(
        PREPROCESSED_DIR
        / "preprocessing_manifest.json"
    )

    split_manifest = load_json(
        SPLIT_DIR / "split_manifest.json"
    )

    benchmark_manifest = load_json(
        BENCHMARK_DIR / "benchmark_manifest.json"
    )

    features = list(
        preprocessor["selected_features"]
    )

    threshold = float(
        split_manifest["sideways_threshold"]
    )

    if not features:
        raise ValueError(
            "No model features selected."
        )

    if len(features) != len(set(features)):
        raise ValueError(
            "Duplicate model feature names."
        )

    forbidden = {
        "close",
        "ticker",
        "trading_date",
        "target_date",
    }

    for column in features:

        if (
            column in forbidden
            or column.startswith("target_")
        ):
            raise ValueError(
                f"Potential leakage: {column}"
            )

    if preprocessor["fitted_on"] != "training_only":
        raise ValueError(
            "Invalid preprocessing fitting policy."
        )

    datasets = {}

    for name in ["train", "validation"]:

        raw_path = SPLIT_DIR / f"{name}.parquet"

        raw_hash = file_sha256(raw_path)

        # Confirm that preprocessing and benchmarks
        # used the same underlying datasets

        expected_preprocessing_hash = (
            preprocessor["source_files"][
                f"{name}.parquet"
            ]
        )

        expected_benchmark_hash = (
            benchmark_manifest[
                "source_file_hashes"
            ][f"{name}.parquet"]
        )

        if (
            raw_hash
            != expected_preprocessing_hash
            or raw_hash
            != expected_benchmark_hash
        ):
            raise ValueError(
                f"{name}: source dataset mismatch."
            )

        raw = pd.read_parquet(raw_path)

        processed = pd.read_parquet(
            PREPROCESSED_DIR
            / f"{name}.parquet"
        )

        if len(raw) != len(processed):
            raise ValueError(
                f"{name}: record count mismatch."
            )

        identity_columns = [
            "ticker",
            "trading_date",
            "close",
            "target_date",
            "target_direction",
        ] + PRICE_TARGETS + RETURN_TARGETS

        expected = raw[
            identity_columns
        ].copy().reset_index(drop=True)

        actual = processed[
            identity_columns
        ].copy().reset_index(drop=True)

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

        # Replay the saved preprocessing parameters

        replayed = apply_preprocessor(
            raw,
            preprocessor,
        ).reset_index(drop=True)

        stored = processed[
            features
        ].reset_index(drop=True)

        pd.testing.assert_frame_equal(
            replayed,
            stored,
            check_exact=True,
        )

        if not np.isfinite(
            stored.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{name}: invalid model inputs."
            )

        if not np.isfinite(
            processed[
                RETURN_TARGETS
            ].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{name}: invalid target values."
            )

        datasets[name] = processed

        print(
            f"{name.upper()} dataset integrity: PASSED"
        )

    train = datasets["train"]

    validation = datasets["validation"]

    if (
        pd.to_datetime(
            train["target_date"]
        ).max()
        >= pd.to_datetime(
            validation["trading_date"]
        ).min()
    ):
        raise ValueError(
            "Training and validation overlap."
        )

    print(
        "Chronological boundary validation: PASSED"
    )

    print("Feature leakage checks: PASSED")

    return (
        train,
        validation,
        features,
        threshold,
        preprocessor,
    )


# ============================================================
# DEFINE REGRESSION MODELS
# ============================================================

def build_models():

    return {
        "linear_regression": LinearRegression(
            fit_intercept=True,
        ),

        "ridge_regression": Ridge(
            alpha=RIDGE_ALPHA,
            fit_intercept=True,
            solver="svd",
        ),
    }


# ============================================================
# CONVERT RETURNS INTO PRICES
# ============================================================

def convert_to_prices(
    predicted_returns,
    close,
):

    if not np.isfinite(
        predicted_returns
    ).all():
        raise ValueError(
            "Model generated non-finite predictions."
        )

    prices = close[:, None] * (
        1 + predicted_returns
    )

    if not np.isfinite(prices).all():
        raise ValueError(
            "Non-finite predicted prices."
        )

    return prices


# ============================================================
# OHLC CONSISTENCY
# ============================================================

def repair_ohlc(
    predicted_returns,
    close,
):

    raw = predicted_returns.copy()

    nonpositive = (
        raw <= -1
    ).any(axis=1)

    invalid_ohlc = (
        (raw[:, 1] < raw[:, 0])
        | (raw[:, 1] < raw[:, 3])
        | (raw[:, 2] > raw[:, 0])
        | (raw[:, 2] > raw[:, 3])
        | (raw[:, 1] < raw[:, 2])
    )

    repaired = np.where(
        raw <= -1,
        -0.99,
        raw,
    )

    # High cannot be below open, low or close

    repaired[:, 1] = np.maximum.reduce([
        repaired[:, 0],
        repaired[:, 1],
        repaired[:, 2],
        repaired[:, 3],
    ])

    # Low cannot be above open or close

    repaired[:, 2] = np.minimum.reduce([
        repaired[:, 0],
        repaired[:, 2],
        repaired[:, 3],
    ])

    prices = convert_to_prices(
        repaired,
        close,
    )

    assert (prices > 0).all()

    assert (
        prices[:, 1]
        >= np.maximum(
            prices[:, 0],
            prices[:, 3],
        )
    ).all()

    assert (
        prices[:, 2]
        <= np.minimum(
            prices[:, 0],
            prices[:, 3],
        )
    ).all()

    assert (
        prices[:, 1] >= prices[:, 2]
    ).all()

    diagnostics = {
        "raw_nonpositive_price_rows": int(
            nonpositive.sum()
        ),

        "raw_ohlc_violation_rows": int(
            invalid_ohlc.sum()
        ),

        "repaired_rows": int(
            np.any(
                raw != repaired,
                axis=1,
            ).sum()
        ),
    }

    return repaired, prices, diagnostics


# ============================================================
# EVALUATE EACH MODEL
# ============================================================

def evaluate_model(
    name,
    validation,
    predicted_returns,
    threshold,
):

    close = validation[
        "close"
    ].to_numpy(dtype=float)

    actual_prices = validation[
        PRICE_TARGETS
    ].to_numpy(dtype=float)

    actual_returns = validation[
        RETURN_TARGETS
    ].to_numpy(dtype=float)

    actual_direction = validation[
        "target_direction"
    ].to_numpy(dtype=int)

    raw_prices = convert_to_prices(
        predicted_returns,
        close,
    )

    (
        repaired_returns,
        repaired_prices,
        diagnostics,
    ) = repair_ohlc(
        predicted_returns,
        close,
    )

    regression_results = []

    # Report both raw and consistency-adjusted predictions

    variants = {
        "raw": (
            predicted_returns,
            raw_prices,
        ),

        "ohlc_repaired": (
            repaired_returns,
            repaired_prices,
        ),
    }

    for variant, (
        returns,
        prices,
    ) in variants.items():

        for index, target in enumerate(
            PRICE_NAMES
        ):

            metrics = regression_metrics(
                actual_prices[:, index],
                prices[:, index],
                actual_returns[:, index],
                returns[:, index],
            )

            regression_results.append({
                "model": name,
                "variant": variant,
                "target": target,
                **metrics,
            })

    predicted_direction = classify_direction(
        repaired_returns[:, 3],
        threshold,
    )

    direction_result = {
        "model": name,

        **classification_metrics(
            actual_direction,
            predicted_direction,
        ),
    }

    # Preserve record-level predictions

    output = validation[
        [
            "ticker",
            "trading_date",
            "target_date",
            "close",
        ]
        + PRICE_TARGETS
        + RETURN_TARGETS
        + ["target_direction"]
    ].copy()

    output["model"] = name

    for index, target in enumerate(
        PRICE_NAMES
    ):

        output[
            f"raw_predicted_{target}"
        ] = raw_prices[:, index]

        output[
            f"raw_predicted_{target}_return"
        ] = predicted_returns[:, index]

        output[
            f"predicted_{target}"
        ] = repaired_prices[:, index]

        output[
            f"predicted_{target}_return"
        ] = repaired_returns[:, index]

    output[
        "predicted_direction"
    ] = predicted_direction

    print(f"\n{name} diagnostics:")

    for key, value in diagnostics.items():
        print(f"  {key}: {value:,}")

    return (
        regression_results,
        direction_result,
        output,
        diagnostics,
    )


# ============================================================
# COMPARE AGAINST NAIVE BENCHMARKS
# ============================================================

def compare_benchmarks(
    regression_results,
):

    benchmarks = pd.read_csv(
        BENCHMARK_DIR
        / "validation_regression_metrics.csv"
    )

    best_indices = benchmarks.groupby(
        "target"
    )["return_mae_bps"].idxmin()

    best = benchmarks.loc[
        best_indices,
        [
            "target",
            "benchmark",
            "return_mae_bps",
        ],
    ].rename(
        columns={
            "benchmark": "best_naive_benchmark",

            "return_mae_bps":
                "benchmark_return_mae_bps",
        }
    )

    comparison = regression_results.loc[
        regression_results["variant"]
        == "ohlc_repaired"
    ].merge(
        best,
        on="target",
        how="left",
        validate="many_to_one",
    )

    comparison["improvement_pct"] = (
        (
            comparison[
                "benchmark_return_mae_bps"
            ]

            - comparison[
                "return_mae_bps"
            ]
        )

        / comparison[
            "benchmark_return_mae_bps"
        ]

        * 100
    )

    comparison["beats_benchmark"] = (
        comparison["improvement_pct"] > 0
    )

    return comparison


# ============================================================
# SAVE MODEL AND VERIFY
# ============================================================

def save_model(
    name,
    model,
    features,
    preprocessor,
    X_validation,
    expected_predictions,
    threshold,
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    bundle = {
        "model_name": name,

        "model": model,

        "features": features,

        "target_columns": RETURN_TARGETS,

        "preprocessor": preprocessor,

        "sideways_threshold": threshold,

        "forecast_horizon_sessions": 1,

        "sklearn_version": sklearn.__version__,
    }

    path = MODEL_DIR / f"{name}.joblib"

    joblib.dump(
        bundle,
        path,
    )

    # Verify the saved model reproduces predictions

    restored = joblib.load(path)

    predictions = restored[
        "model"
    ].predict(X_validation)

    np.testing.assert_allclose(
        predictions,
        expected_predictions,
        rtol=1e-10,
        atol=1e-12,
    )

    print(
        f"{path.name}: saved and verified"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("LINEAR AND RIDGE REGRESSION")
    print("=" * 75)

    (
        train,
        validation,
        features,
        threshold,
        preprocessor,
    ) = load_datasets()

    X_train = train[features]

    y_train = train[RETURN_TARGETS]

    X_validation = validation[features]

    print(
        f"Training records: {len(X_train):,}"
    )

    print(
        f"Validation records: {len(X_validation):,}"
    )

    print(
        f"Model features: {len(features)}"
    )

    print(
        f"Regression targets: {len(RETURN_TARGETS)}"
    )

    print(f"Ridge alpha: {RIDGE_ALPHA}")

    models = build_models()

    regression_rows = []

    direction_rows = []

    prediction_frames = []

    all_diagnostics = {}

    # --------------------------------------------------------
    # Train and evaluate
    # --------------------------------------------------------

    for name, model in models.items():

        print("\n" + "=" * 75)

        print(f"TRAINING: {name}")

        model.fit(
            X_train,
            y_train,
        )

        print("Training: COMPLETE")

        if hasattr(model, "rank_"):
            print(
                f"Design matrix rank: {model.rank_}"
            )

        print(
            f"Maximum absolute coefficient: "
            f"{np.max(np.abs(model.coef_)):.8f}"
        )

        predicted_returns = model.predict(
            X_validation
        )

        assert predicted_returns.shape == (
            len(validation),
            len(RETURN_TARGETS),
        )

        (
            regression_results,
            direction_result,
            predictions,
            diagnostics,
        ) = evaluate_model(
            name,
            validation,
            predicted_returns,
            threshold,
        )

        regression_rows.extend(
            regression_results
        )

        direction_rows.append(
            direction_result
        )

        prediction_frames.append(
            predictions
        )

        all_diagnostics[name] = diagnostics

        save_model(
            name,
            model,
            features,
            preprocessor,
            X_validation,
            predicted_returns,
            threshold,
        )

    # --------------------------------------------------------
    # Consolidate results
    # --------------------------------------------------------

    regression = pd.DataFrame(
        regression_rows
    )

    direction = pd.DataFrame(
        direction_rows
    )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    comparison = compare_benchmarks(
        regression
    )

    assert len(predictions) == (
        len(validation) * len(models)
    )

    # --------------------------------------------------------
    # Regression comparison
    # --------------------------------------------------------

    print("\nREGRESSION BENCHMARK COMPARISON")
    print("=" * 75)

    print(
        comparison[
            [
                "model",
                "target",
                "price_mape_pct",
                "return_mae_bps",
                "benchmark_return_mae_bps",
                "improvement_pct",
                "beats_benchmark",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Direction comparison
    # --------------------------------------------------------

    print("\nDIRECTION CLASSIFICATION")
    print("=" * 75)

    naive_direction = pd.read_csv(
        BENCHMARK_DIR
        / "validation_direction_metrics.csv"
    ).rename(
        columns={"benchmark": "model"}
    )

    combined_direction = pd.concat(
        [
            direction,
            naive_direction,
        ],
        ignore_index=True,
        sort=False,
    )

    print(
        combined_direction[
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

    # --------------------------------------------------------
    # Save evaluation files
    # --------------------------------------------------------

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    regression.to_csv(
        RESULT_DIR / "regression_metrics.csv",
        index=False,
    )

    direction.to_csv(
        RESULT_DIR / "direction_metrics.csv",
        index=False,
    )

    comparison.to_csv(
        RESULT_DIR / "benchmark_comparison.csv",
        index=False,
    )

    for column in [
        "trading_date",
        "target_date",
    ]:

        predictions[column] = pd.to_datetime(
            predictions[column]
        ).astype("datetime64[ms]")

    prediction_path = (
        RESULT_DIR
        / "validation_predictions.parquet"
    )

    predictions.to_parquet(
        prediction_path,
        index=False,
    )

    pd.testing.assert_frame_equal(
        predictions,
        pd.read_parquet(prediction_path),
        check_exact=True,
    )

    # --------------------------------------------------------
    # Save model metadata
    # --------------------------------------------------------

    manifest = {
        "models": list(models.keys()),

        "feature_count": len(features),

        "features": features,

        "regression_targets": RETURN_TARGETS,

        "ridge_alpha": RIDGE_ALPHA,

        "hyperparameter_tuning_completed": False,

        "training_rows": len(train),

        "validation_rows": len(validation),

        "fitted_on": "training_only",

        "evaluated_on": "validation_only",

        "test_evaluated": False,

        "sideways_threshold": threshold,

        "model_diagnostics": all_diagnostics,

        "sklearn_version": sklearn.__version__,

        "source_files": {
            "preprocessing_manifest.json":
                file_sha256(
                    PREPROCESSED_DIR
                    / "preprocessing_manifest.json"
                ),

            "benchmark_manifest.json":
                file_sha256(
                    BENCHMARK_DIR
                    / "benchmark_manifest.json"
                ),

            "train.parquet":
                file_sha256(
                    PREPROCESSED_DIR
                    / "train.parquet"
                ),

            "validation.parquet":
                file_sha256(
                    PREPROCESSED_DIR
                    / "validation.parquet"
                ),
        },
    }

    with open(
        RESULT_DIR
        / "regression_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            allow_nan=False,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nFINAL SUMMARY")
    print("=" * 75)

    print("Regression models trained: 2")

    print(
        f"Validation prediction records: "
        f"{len(predictions):,}"
    )

    print(
        "Training-only model fitting: PASSED"
    )

    print(
        "Saved-model prediction consistency: PASSED"
    )

    print(
        "OHLC consistency validation: PASSED"
    )

    print(
        "Held-out test dataset: NOT ACCESSED"
    )

    print(f"Models saved to: {MODEL_DIR}")

    print(f"Results saved to: {RESULT_DIR}")

    print(
        "\nBASELINE REGRESSION TRAINING: PASSED"
    )


if __name__ == "__main__":
    main()