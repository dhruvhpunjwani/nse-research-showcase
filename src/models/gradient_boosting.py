import argparse
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.multioutput import MultiOutputRegressor
from sklearn.utils.class_weight import compute_sample_weight

from src.models.baseline_regression import (
    ROOT,
    MODEL_DATA_DIR,
    BENCHMARK_DIR,
    RETURN_TARGETS,
    PRICE_NAMES,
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
# CONFIGURATION
# ============================================================

PREPROCESSED_DIR = (
    MODEL_DATA_DIR / "preprocessed"
)

COMMON_PARAMETERS = {
    "n_estimators": 200,
    "learning_rate": 0.03,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_alpha": 0.1,
    "reg_lambda": 10.0,
    "n_jobs": 4,
    "random_state": 42,
}


# ============================================================
# BUILD GRADIENT BOOSTING MODELS
# ============================================================

def build_models(engine):

    if engine == "xgboost":

        import xgboost

        from xgboost import (
            XGBRegressor,
            XGBClassifier,
        )

        parameters = {
            **COMMON_PARAMETERS,
            "tree_method": "hist",
            "min_child_weight": 10,
            "verbosity": 0,
            "importance_type": "gain",
        }

        base_regressor = XGBRegressor(
            **parameters,
            objective="reg:squarederror",
        )

        classifier = XGBClassifier(
            **parameters,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
        )

        balanced_classifier = XGBClassifier(
            **parameters,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
        )

        version = xgboost.__version__

    elif engine == "lightgbm":

        import lightgbm

        from lightgbm import (
            LGBMRegressor,
            LGBMClassifier,
        )

        parameters = {
            **COMMON_PARAMETERS,
            "num_leaves": 15,
            "min_child_samples": 20,
            "subsample_freq": 1,
            "verbosity": -1,
            "importance_type": "gain",
        }

        base_regressor = LGBMRegressor(
            **parameters,
            objective="regression",
        )

        classifier = LGBMClassifier(
            **parameters,
            objective="multiclass",
        )

        balanced_classifier = LGBMClassifier(
            **parameters,
            objective="multiclass",
        )

        version = lightgbm.__version__

    else:

        raise ValueError(
            f"Unsupported engine: {engine}"
        )

    # Train one independent regressor per OHLC target.
    # Avoid nested parallelism.

    regressor = MultiOutputRegressor(
        base_regressor,
        n_jobs=1,
    )

    models = {
        f"{engine}_regressor": regressor,

        f"{engine}_classifier": classifier,

        f"balanced_{engine}_classifier":
            balanced_classifier,
    }

    return models, parameters, version


# ============================================================
# SAVE AND VERIFY MODEL
# ============================================================

def save_model(
    model_dir,
    name,
    model,
    task,
    engine,
    engine_version,
    features,
    preprocessor,
    threshold,
    X_validation,
    expected_predictions,
):

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    bundle = {
        "model_name": name,
        "model": model,
        "task": task,
        "engine": engine,
        "engine_version": engine_version,
        "sklearn_version": sklearn.__version__,
        "features": features,
        "preprocessor": preprocessor,
        "sideways_threshold": threshold,
        "forecast_horizon_sessions": 1,
        "hyperparameter_tuning_completed": False,
    }

    if task == "regression":

        bundle["target_columns"] = RETURN_TARGETS

    else:

        bundle["target"] = "target_direction"

        bundle["classes"] = CLASSES.tolist()

        bundle["class_names"] = CLASS_NAMES

        bundle[
            "probability_calibration_completed"
        ] = False

    path = model_dir / f"{name}.joblib"

    joblib.dump(
        bundle,
        path,
        compress=3,
    )

    # Verify locally generated model artifact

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
        rtol=1e-7,
        atol=1e-9,
    )

    print(
        f"{path.name}: saved and verified"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def extract_importance(
    name,
    model,
    features,
    task,
):

    frames = []

    if task == "regression":

        estimators = zip(
            PRICE_NAMES,
            model.estimators_,
        )

    else:

        estimators = [
            ("direction", model)
        ]

    for target, estimator in estimators:

        importance = np.asarray(
            estimator.feature_importances_,
            dtype=float,
        )

        if len(importance) != len(features):

            raise ValueError(
                "Feature importance dimension mismatch."
            )

        if (
            not np.isfinite(importance).all()
            or (importance < 0).any()
        ):

            raise ValueError(
                "Invalid feature importance values."
            )

        total = importance.sum()

        if total > 0:

            importance = importance / total

        frame = pd.DataFrame({
            "model": name,
            "target": target,
            "feature": features,
            "importance": importance,
        })

        frame = frame.sort_values(
            "importance",
            ascending=False,
        ).reset_index(drop=True)

        frame["rank"] = frame.index + 1

        frames.append(frame)

        print(
            f"\n{name} -- {target} TOP 10 FEATURES"
        )

        print("=" * 75)

        print(
            frame[
                [
                    "rank",
                    "feature",
                    "importance",
                ]
            ].head(10).to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )


# ============================================================
# SAVE AND VALIDATE PREDICTIONS
# ============================================================

def save_predictions(
    result_dir,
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

    path = result_dir / filename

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

    print(
        f"{filename}: saved and verified"
    )


# ============================================================
# DISPLAY COMPARISONS
# ============================================================

def print_regression_comparison(comparison):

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


def build_leaderboards(
    engine,
    comparison,
    direction,
):

    # Previously trained machine learning models

    forest_dir = (
        MODEL_DATA_DIR / "random_forest"
    )

    previous_regression = pd.read_csv(
        forest_dir / "all_regression_models.csv"
    )

    previous_direction = pd.read_csv(
        forest_dir / "all_direction_models.csv"
    )

    # Include the other gradient boosting algorithm
    # if it has already been trained.

    other_engine = (
        "lightgbm"
        if engine == "xgboost"
        else "xgboost"
    )

    other_dir = (
        MODEL_DATA_DIR / other_engine
    )

    other_regression_path = (
        other_dir / "benchmark_comparison.csv"
    )

    other_direction_path = (
        other_dir / "direction_metrics.csv"
    )

    regression_frames = [
        previous_regression
    ]

    direction_frames = [
        previous_direction
    ]

    if (
        other_regression_path.exists()
        and other_direction_path.exists()
    ):

        other_manifest_path = (
            other_dir
            / f"{other_engine}_manifest.json"
        )

        with open(
            other_manifest_path,
            encoding="utf-8",
        ) as file:

            other_manifest = json.load(file)

        # Prevent comparisons against stale data

        current_hash = file_sha256(
            PREPROCESSED_DIR
            / "validation.parquet"
        )

        previous_hash = other_manifest[
            "source_files"
        ]["validation.parquet"]

        if current_hash != previous_hash:

            raise ValueError(
                "Previous gradient boosting results "
                "use a different validation dataset."
            )

        regression_frames.append(
            pd.read_csv(
                other_regression_path
            )
        )

        direction_frames.append(
            pd.read_csv(
                other_direction_path
            )
        )

    regression_frames.append(comparison)

    direction_frames.append(direction)

    regression = pd.concat(
        regression_frames,
        ignore_index=True,
        sort=False,
    )

    classification = pd.concat(
        direction_frames,
        ignore_index=True,
        sort=False,
    )

    regression = regression.drop_duplicates(
        subset=["model", "target"],
        keep="last",
    )

    classification = (
        classification.drop_duplicates(
            subset=["model"],
            keep="last",
        )
    )

    print("\nALL REGRESSION MODELS")

    print("=" * 75)

    regression_table = regression.pivot(
        index="model",
        columns="target",
        values="return_mae_bps",
    ).reindex(
        columns=PRICE_NAMES
    ).sort_values("close")

    print(
        regression_table.round(4).to_string()
    )

    print("\nALL DIRECTION MODELS")

    print("=" * 75)

    classification = classification.sort_values(
        "macro_f1",
        ascending=False,
    )

    print(
        classification[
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

    print("\nPROBABILITY PERFORMANCE")

    print("=" * 75)

    probability_results = (
        classification.dropna(
            subset=["log_loss"]
        ).sort_values("log_loss")
    )

    print(
        probability_results[
            [
                "model",
                "log_loss",
                "multiclass_brier",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    return regression, classification


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def train_engine(engine):

    model_dir = ROOT / "models" / engine

    result_dir = MODEL_DATA_DIR / engine

    print("=" * 75)

    print(
        f"{engine.upper()} MODEL DEVELOPMENT"
    )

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
            np.unique(
                y_train_classification
            )
        ),
        CLASSES,
    )

    # Class weights derived exclusively from training

    balanced_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train_classification,
    )

    models, parameters, version = build_models(
        engine
    )

    print(
        f"Engine version: {version}"
    )

    print(
        f"Training records: {len(train):,}"
    )

    print(
        f"Validation records: {len(validation):,}"
    )

    print(
        f"Model features: {len(features)}"
    )

    print(
        "Boosting rounds per estimator: "
        f"{parameters['n_estimators']}"
    )

    regression_rows = []

    direction_rows = []

    regression_predictions = []

    classification_predictions = []

    importance_frames = []

    confusion_matrices = {}

    diagnostics = {}

    # --------------------------------------------------------
    # Train regression models
    # --------------------------------------------------------

    name = f"{engine}_regressor"

    regressor = models[name]

    print("\n" + "=" * 75)

    print(f"TRAINING: {name}")

    regressor.fit(
        X_train,
        y_train_regression,
    )

    print("Training: COMPLETE")

    predicted_returns = np.asarray(
        regressor.predict(X_validation),
        dtype=float,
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
        model_dir,
        name,
        regressor,
        "regression",
        engine,
        version,
        features,
        preprocessor,
        threshold,
        X_validation,
        predicted_returns,
    )

    importance_frames.append(
        extract_importance(
            name,
            regressor,
            features,
            "regression",
        )
    )

    # --------------------------------------------------------
    # Train classification models
    # --------------------------------------------------------

    classifier_names = [
        f"{engine}_classifier",
        f"balanced_{engine}_classifier",
    ]

    for name in classifier_names:

        model = models[name]

        print("\n" + "=" * 75)

        print(f"TRAINING: {name}")

        if name.startswith("balanced_"):

            model.fit(
                X_train,
                y_train_classification,
                sample_weight=balanced_weights,
            )

        else:

            model.fit(
                X_train,
                y_train_classification,
            )

        print("Training: COMPLETE")

        np.testing.assert_array_equal(
            model.classes_,
            CLASSES,
        )

        probabilities = np.asarray(
            model.predict_proba(
                X_validation
            ),
            dtype=float,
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
            model_dir,
            name,
            model,
            "classification",
            engine,
            version,
            features,
            preprocessor,
            threshold,
            X_validation,
            probabilities,
        )

        importance_frames.append(
            extract_importance(
                name,
                model,
                features,
                "classification",
            )
        )

    # --------------------------------------------------------
    # Consolidate outputs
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
    ) == len(features) * 6

    print("\nPrediction record counts: PASSED")

    # --------------------------------------------------------
    # Benchmark comparisons
    # --------------------------------------------------------

    comparison = compare_benchmarks(
        regression
    )

    print_regression_comparison(
        comparison
    )

    (
        all_regression,
        all_direction,
    ) = build_leaderboards(
        engine,
        comparison,
        direction,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    result_dir.mkdir(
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
            all_regression,

        "all_direction_models.csv":
            all_direction,

        "feature_importance.csv":
            importance,
    }

    for filename, frame in csv_outputs.items():

        frame.to_csv(
            result_dir / filename,
            index=False,
        )

        print(
            f"{filename}: saved"
        )

    for name, matrix in (
        confusion_matrices.items()
    ):

        matrix.to_csv(
            result_dir
            / f"{name}_confusion_matrix.csv"
        )

    save_predictions(
        result_dir,
        regression_output,
        "regression_predictions.parquet",
    )

    save_predictions(
        result_dir,
        classification_output,
        "classification_predictions.parquet",
    )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    manifest = {
        "version": 1,

        "engine": engine,

        "engine_version": version,

        "sklearn_version": sklearn.__version__,

        "models": list(models.keys()),

        "feature_count": len(features),

        "features": features,

        "training_rows": len(train),

        "validation_rows": len(validation),

        "regression_targets":
            RETURN_TARGETS,

        "classification_target":
            "target_direction",

        "regression_strategy":
            "independent_estimator_per_target",

        "forecast_horizon_sessions": 1,

        "sideways_threshold": threshold,

        "parameters": parameters,

        "balanced_classifier_method":
            "training_only_sample_weights",

        "model_diagnostics": diagnostics,

        "feature_importance_method":
            "normalised_gain",

        "hyperparameter_tuning_completed": False,

        "probability_calibration_completed": False,

        "early_stopping_used": False,

        "fitted_on": "training_only",

        "evaluated_on": "validation_only",

        "test_evaluated": False,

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

    manifest_path = (
        result_dir
        / f"{engine}_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            allow_nan=False,
        )

    print(
        f"{manifest_path.name}: saved"
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nFINAL SUMMARY")

    print("=" * 75)

    print(
        f"{engine.upper()} model configurations: 3"
    )

    print(
        "Independent regression estimators: 4"
    )

    print(
        "Classification estimators: 2"
    )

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

    print(
        f"Models saved to: {model_dir}"
    )

    print(
        f"Results saved to: {result_dir}"
    )

    print(
        f"\n{engine.upper()} MODEL TRAINING: PASSED"
    )


# ============================================================
# COMMAND LINE ENTRY POINT
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate gradient "
            "boosting stock prediction models."
        )
    )

    parser.add_argument(
        "--engine",
        required=True,
        choices=[
            "xgboost",
            "lightgbm",
        ],
        help="Gradient boosting engine.",
    )

    arguments = parser.parse_args()

    train_engine(
        arguments.engine
    )


if __name__ == "__main__":
    main()