import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
)

from src.models.baseline_regression import (
    ROOT,
    MODEL_DATA_DIR,
    BENCHMARK_DIR,
    RETURN_TARGETS,
    load_datasets,
    evaluate_model,
    compare_benchmarks,
)

from src.models.baseline_classification import (
    CLASSES,
    CLASS_NAMES,
    evaluate_probabilities,
)

from src.evaluation.naive_benchmarks import (
    file_sha256,
)


# ============================================================
# PATHS
# ============================================================

MODEL_DIR = (
    ROOT / "models" / "random_forest"
)

RESULT_DIR = (
    MODEL_DATA_DIR / "random_forest"
)

PREPROCESSED_DIR = (
    MODEL_DATA_DIR / "preprocessed"
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

N_ESTIMATORS = 200

MAX_DEPTH = 8

MIN_SAMPLES_LEAF = 20

MAX_FEATURES = 0.5

N_JOBS = 4

RANDOM_STATE = 42


COMMON_PARAMETERS = {
    "n_estimators": N_ESTIMATORS,
    "max_depth": MAX_DEPTH,
    "min_samples_leaf": MIN_SAMPLES_LEAF,
    "max_features": MAX_FEATURES,
    "n_jobs": N_JOBS,
    "random_state": RANDOM_STATE,
    "bootstrap": True,
}


# ============================================================
# BUILD MODELS
# ============================================================

def build_models():

    return {
        "random_forest_regressor":
            RandomForestRegressor(
                **COMMON_PARAMETERS,
                criterion="squared_error",
            ),

        "random_forest_classifier":
            RandomForestClassifier(
                **COMMON_PARAMETERS,
                class_weight=None,
                criterion="gini",
            ),

        "balanced_random_forest_classifier":
            RandomForestClassifier(
                **COMMON_PARAMETERS,
                class_weight="balanced",
                criterion="gini",
            ),
    }


# ============================================================
# SAVE AND VERIFY MODEL
# ============================================================

def save_model(
    name,
    model,
    task,
    features,
    preprocessor,
    threshold,
    X_validation,
    expected_predictions,
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    bundle = {
        "model_name": name,

        "model": model,

        "task": task,

        "features": features,

        "preprocessor": preprocessor,

        "sideways_threshold": threshold,

        "forecast_horizon_sessions": 1,

        "sklearn_version": sklearn.__version__,

        "hyperparameter_tuning_completed": False,
    }

    if task == "regression":

        bundle["target_columns"] = (
            RETURN_TARGETS
        )

    else:

        bundle["target"] = "target_direction"

        bundle["classes"] = CLASSES.tolist()

        bundle["class_names"] = CLASS_NAMES

        bundle[
            "probability_calibration_completed"
        ] = False

    path = MODEL_DIR / f"{name}.joblib"

    joblib.dump(
        bundle,
        path,
        compress=3,
    )

    restored = joblib.load(path)

    if task == "regression":

        restored_predictions = restored[
            "model"
        ].predict(X_validation)

    else:

        restored_predictions = restored[
            "model"
        ].predict_proba(X_validation)

    np.testing.assert_allclose(
        restored_predictions,
        expected_predictions,
        rtol=1e-10,
        atol=1e-12,
    )

    print(
        f"{path.name}: saved and verified"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def extract_feature_importance(
    name,
    model,
    features,
):

    importance = pd.DataFrame({
        "model": name,

        "feature": features,

        "importance": (
            model.feature_importances_
        ),
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    importance["rank"] = (
        importance.index + 1
    )

    np.testing.assert_allclose(
        importance["importance"].sum(),
        1.0,
        atol=1e-8,
    )

    print(f"\n{name} TOP 15 FEATURES")

    print("=" * 75)

    print(
        importance[
            [
                "rank",
                "feature",
                "importance",
            ]
        ].head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    return importance


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    frame,
    filename,
):

    output = frame.copy()

    for column in [
        "trading_date",
        "target_date",
    ]:

        output[column] = pd.to_datetime(
            output[column]
        ).astype("datetime64[ms]")

    output = output.reset_index(drop=True)

    path = RESULT_DIR / filename

    output.to_parquet(
        path,
        index=False,
    )

    restored = pd.read_parquet(path)

    pd.testing.assert_frame_equal(
        output,
        restored,
        check_exact=True,
    )

    print(f"{filename}: saved and verified")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("RANDOM FOREST MODEL DEVELOPMENT")

    print("=" * 75)

    (
        train,
        validation,
        features,
        threshold,
        preprocessor,
    ) = load_datasets()

    X_train = train[features]

    X_validation = validation[features]

    y_train_regression = train[
        RETURN_TARGETS
    ]

    y_train_classification = train[
        "target_direction"
    ].to_numpy(dtype=int)

    y_validation_classification = validation[
        "target_direction"
    ].to_numpy(dtype=int)

    np.testing.assert_array_equal(
        np.sort(
            np.unique(y_train_classification)
        ),
        CLASSES,
    )

    print(
        f"Training records: {len(X_train):,}"
    )

    print(
        f"Validation records: {len(X_validation):,}"
    )

    print(f"Model features: {len(features)}")

    print(f"Trees per model: {N_ESTIMATORS}")

    print(f"Maximum tree depth: {MAX_DEPTH}")

    print(
        f"Minimum samples per leaf: "
        f"{MIN_SAMPLES_LEAF}"
    )

    models = build_models()

    regression_rows = []

    direction_rows = []

    regression_predictions = []

    classification_predictions = []

    importance_frames = []

    diagnostics = {}

    confusion_matrices = {}

    # --------------------------------------------------------
    # Train Random Forest Regressor
    # --------------------------------------------------------

    name = "random_forest_regressor"

    regressor = models[name]

    print("\n" + "=" * 75)

    print(f"TRAINING: {name}")

    regressor.fit(
        X_train,
        y_train_regression,
    )

    print("Training: COMPLETE")

    predicted_returns = regressor.predict(
        X_validation
    )

    assert predicted_returns.shape == (
        len(validation),
        len(RETURN_TARGETS),
    )

    (
        metrics,
        direction_metrics,
        predictions,
        model_diagnostics,
    ) = evaluate_model(
        name,
        validation,
        predicted_returns,
        threshold,
    )

    regression_rows.extend(metrics)

    direction_rows.append(
        direction_metrics
    )

    regression_predictions.append(
        predictions
    )

    diagnostics[name] = model_diagnostics

    save_model(
        name=name,
        model=regressor,
        task="regression",
        features=features,
        preprocessor=preprocessor,
        threshold=threshold,
        X_validation=X_validation,
        expected_predictions=predicted_returns,
    )

    importance_frames.append(
        extract_feature_importance(
            name,
            regressor,
            features,
        )
    )

    # --------------------------------------------------------
    # Train Random Forest Classifiers
    # --------------------------------------------------------

    classifier_names = [
        "random_forest_classifier",
        "balanced_random_forest_classifier",
    ]

    for name in classifier_names:

        model = models[name]

        print("\n" + "=" * 75)

        print(f"TRAINING: {name}")

        model.fit(
            X_train,
            y_train_classification,
        )

        print("Training: COMPLETE")

        np.testing.assert_array_equal(
            model.classes_,
            CLASSES,
        )

        probabilities = model.predict_proba(
            X_validation
        )

        (
            metrics,
            predictions,
            matrix,
        ) = evaluate_probabilities(
            name,
            validation,
            y_validation_classification,
            probabilities,
        )

        direction_rows.append(metrics)

        classification_predictions.append(
            predictions
        )

        confusion_matrices[name] = matrix

        save_model(
            name=name,
            model=model,
            task="classification",
            features=features,
            preprocessor=preprocessor,
            threshold=threshold,
            X_validation=X_validation,
            expected_predictions=probabilities,
        )

        importance_frames.append(
            extract_feature_importance(
                name,
                model,
                features,
            )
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

    regression_output = pd.concat(
        regression_predictions,
        ignore_index=True,
    )

    classification_output = pd.concat(
        classification_predictions,
        ignore_index=True,
    )

    importance = pd.concat(
        importance_frames,
        ignore_index=True,
    )

    assert len(
        regression_output
    ) == len(validation)

    assert len(
        classification_output
    ) == len(validation) * 2

    assert len(
        importance
    ) == len(features) * 3

    # --------------------------------------------------------
    # Compare regression with naive benchmarks
    # --------------------------------------------------------

    comparison = compare_benchmarks(
        regression
    )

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
    # Compare all regression models trained so far
    # --------------------------------------------------------

    linear_metrics = pd.read_csv(
        MODEL_DATA_DIR
        / "baseline_regression"
        / "benchmark_comparison.csv"
    )

    combined_regression = pd.concat(
        [
            linear_metrics,
            comparison,
        ],
        ignore_index=True,
        sort=False,
    )

    print("\nALL REGRESSION MODELS")

    print("=" * 75)

    regression_table = combined_regression.pivot(
        index="model",
        columns="target",
        values="return_mae_bps",
    ).reindex(
        columns=[
            "open",
            "high",
            "low",
            "close",
        ]
    )

    print(
        regression_table.round(4).to_string()
    )

    # --------------------------------------------------------
    # Compare all direction models trained so far
    # --------------------------------------------------------

    naive_direction = pd.read_csv(
        BENCHMARK_DIR
        / "validation_direction_metrics.csv"
    ).rename(
        columns={"benchmark": "model"}
    )

    linear_direction = pd.read_csv(
        MODEL_DATA_DIR
        / "baseline_regression"
        / "direction_metrics.csv"
    )

    logistic_direction = pd.read_csv(
        MODEL_DATA_DIR
        / "baseline_classification"
        / "classification_metrics.csv"
    )

    combined_direction = pd.concat(
        [
            naive_direction,
            linear_direction,
            logistic_direction,
            direction,
        ],
        ignore_index=True,
        sort=False,
    )

    combined_direction = (
        combined_direction.sort_values(
            "macro_f1",
            ascending=False,
        )
    )

    print("\nALL DIRECTION MODELS")

    print("=" * 75)

    print(
        combined_direction[
            [
                "model",
                "accuracy_pct",
                "balanced_accuracy_pct",
                "macro_f1",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Probability performance
    # --------------------------------------------------------

    probability_comparison = (
        combined_direction.dropna(
            subset=["log_loss"]
        )
    )

    print("\nPROBABILITY PERFORMANCE")

    print("=" * 75)

    print(
        probability_comparison[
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
    # Save metrics and predictions
    # --------------------------------------------------------

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nSAVING RESULTS")

    print("=" * 75)

    csv_outputs = {
        "regression_metrics.csv":
            regression,

        "direction_metrics.csv":
            direction,

        "benchmark_comparison.csv":
            comparison,

        "all_regression_models.csv":
            combined_regression,

        "all_direction_models.csv":
            combined_direction,

        "feature_importance.csv":
            importance,
    }

    for filename, frame in csv_outputs.items():

        frame.to_csv(
            RESULT_DIR / filename,
            index=False,
        )

        print(f"{filename}: saved")

    for name, matrix in (
        confusion_matrices.items()
    ):

        matrix.to_csv(
            RESULT_DIR
            / f"{name}_confusion_matrix.csv"
        )

    save_predictions(
        regression_output,
        "regression_predictions.parquet",
    )

    save_predictions(
        classification_output,
        "classification_predictions.parquet",
    )

    # --------------------------------------------------------
    # Save model manifest
    # --------------------------------------------------------

    manifest = {
        "version": 1,

        "models": list(models.keys()),

        "feature_count": len(features),

        "features": features,

        "training_rows": len(train),

        "validation_rows": len(validation),

        "regression_targets": RETURN_TARGETS,

        "classification_target":
            "target_direction",

        "forecast_horizon_sessions": 1,

        "sideways_threshold": threshold,

        "parameters": {
            name: model.get_params()
            for name, model in models.items()
        },

        "model_diagnostics": diagnostics,

        "feature_importance_method":
            "mean_decrease_in_impurity",

        "hyperparameter_tuning_completed": False,

        "probability_calibration_completed": False,

        "fitted_on": "training_only",

        "evaluated_on": "validation_only",

        "test_evaluated": False,

        "sklearn_version": sklearn.__version__,

        "source_files": {
            filename: file_sha256(
                PREPROCESSED_DIR / filename
            )

            for filename in [
                "train.parquet",
                "validation.parquet",
                "preprocessing_manifest.json",
            ]
        },
    }

    with open(
        RESULT_DIR / "random_forest_manifest.json",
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

    print("Random Forest models trained: 3")

    print(
        f"Regression prediction records: "
        f"{len(regression_output):,}"
    )

    print(
        f"Classification prediction records: "
        f"{len(classification_output):,}"
    )

    print(
        f"Feature importance records: "
        f"{len(importance):,}"
    )

    print("Saved-model consistency: PASSED")

    print("OHLC consistency: PASSED")

    print("Probability validation: PASSED")

    print("Training-only model fitting: PASSED")

    print("Held-out test dataset: NOT ACCESSED")

    print(f"Models saved to: {MODEL_DIR}")

    print(f"Results saved to: {RESULT_DIR}")

    print(
        "\nRANDOM FOREST MODEL TRAINING: PASSED"
    )


if __name__ == "__main__":
    main()