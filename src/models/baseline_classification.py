import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    confusion_matrix,
    log_loss,
)

from src.models.baseline_regression import (
    ROOT,
    MODEL_DATA_DIR,
    BENCHMARK_DIR,
    load_datasets,
)

from src.evaluation.naive_benchmarks import (
    classification_metrics,
    file_sha256,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = (
    ROOT / "models" / "baseline_classification"
)

RESULT_DIR = (
    MODEL_DATA_DIR / "baseline_classification"
)

PREPROCESSED_DIR = (
    MODEL_DATA_DIR / "preprocessed"
)

CLASSES = np.array([0, 1, 2])

CLASS_NAMES = [
    "bearish",
    "sideways",
    "bullish",
]

REGULARISATION_C = 0.1

MAX_ITERATIONS = 3000

RANDOM_STATE = 42


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def build_models():

    return {
        "logistic_regression": LogisticRegression(
            C=REGULARISATION_C,
            solver="lbfgs",
            max_iter=MAX_ITERATIONS,
            class_weight=None,
            random_state=RANDOM_STATE,
        ),

        "balanced_logistic_regression":
            LogisticRegression(
                C=REGULARISATION_C,
                solver="lbfgs",
                max_iter=MAX_ITERATIONS,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
    }


# ============================================================
# VALIDATE CLASS DISTRIBUTION
# ============================================================

def validate_classes(labels, name):

    unique = np.sort(
        np.unique(labels)
    )

    np.testing.assert_array_equal(
        unique,
        CLASSES,
    )

    counts = np.bincount(
        labels,
        minlength=3,
    )

    print(f"\n{name} CLASS DISTRIBUTION")
    print("=" * 65)

    for index, label in enumerate(
        CLASS_NAMES
    ):

        print(
            f"{label}: {counts[index]:,} "
            f"({counts[index] / len(labels) * 100:.2f}%)"
        )

    return counts


# ============================================================
# PROBABILITY VALIDATION
# ============================================================

def validate_probabilities(
    probabilities,
    rows,
    name,
):

    if probabilities.shape != (rows, 3):

        raise ValueError(
            f"{name}: invalid probability shape."
        )

    if not np.isfinite(
        probabilities
    ).all():

        raise ValueError(
            f"{name}: non-finite probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            f"{name}: probabilities outside [0, 1]."
        )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1,
        atol=1e-8,
    )

    print(
        f"{name} probability validation: PASSED"
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_probabilities(
    name,
    validation,
    actual,
    probabilities,
):

    validate_probabilities(
        probabilities,
        len(actual),
        name,
    )

    # Correct floating-point probability summation errors.
    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    row_sums = probabilities.sum(
        axis=1,
        keepdims=True,
    )

    np.testing.assert_allclose(
        row_sums,
        1.0,
        rtol=0,
        atol=1e-6,
    )

    probabilities = probabilities / row_sums

    predicted = CLASSES[
        np.argmax(
            probabilities,
            axis=1,
        )
    ]

    metrics = classification_metrics(
        actual,
        predicted,
    )

    # Log loss measures probabilistic prediction quality

    metrics["log_loss"] = float(
        log_loss(
            actual,
            probabilities,
            labels=CLASSES,
        )
    )

    # Multiclass Brier score: lower is better

    observed = (
        actual[:, None]
        == CLASSES[None, :]
    ).astype(float)

    metrics["multiclass_brier"] = float(
        np.mean(
            np.sum(
                (
                    probabilities - observed
                ) ** 2,
                axis=1,
            )
        )
    )

    metrics["model"] = name

    # Store predictions and class probabilities

    output = validation[
        [
            "ticker",
            "trading_date",
            "target_date",
            "close",
            "target_direction",
        ]
    ].copy()

    output["model"] = name

    output["predicted_direction"] = predicted

    for index, label in enumerate(
        CLASS_NAMES
    ):

        output[
            f"probability_{label}"
        ] = probabilities[:, index]

    output["maximum_class_probability"] = (
        probabilities.max(axis=1)
    )

    # Confusion matrix

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=CLASSES,
    )

    matrix_frame = pd.DataFrame(
        matrix,
        index=[
            f"actual_{name}"
            for name in CLASS_NAMES
        ],
        columns=[
            f"predicted_{name}"
            for name in CLASS_NAMES
        ],
    )

    print(f"\n{name} CONFUSION MATRIX")

    print(
        matrix_frame.to_string()
    )

    return (
        metrics,
        output,
        matrix_frame,
    )


# ============================================================
# SAVE AND VERIFY MODEL
# ============================================================

def save_model(
    name,
    model,
    features,
    preprocessor,
    threshold,
    X_validation,
    expected_probabilities,
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    bundle = {
        "model_name": name,

        "model": model,

        "features": features,

        "target": "target_direction",

        "classes": CLASSES.tolist(),

        "class_names": CLASS_NAMES,

        "preprocessor": preprocessor,

        "sideways_threshold": threshold,

        "forecast_horizon_sessions": 1,

        "probability_calibration_completed": False,

        "sklearn_version": sklearn.__version__,
    }

    path = MODEL_DIR / f"{name}.joblib"

    joblib.dump(
        bundle,
        path,
    )

    restored = joblib.load(path)

    restored_probabilities = restored[
        "model"
    ].predict_proba(X_validation)

    np.testing.assert_allclose(
        restored_probabilities,
        expected_probabilities,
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
    print("BASELINE DIRECTION CLASSIFICATION")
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

    y_train = train[
        "target_direction"
    ].to_numpy(dtype=int)

    y_validation = validation[
        "target_direction"
    ].to_numpy(dtype=int)

    training_counts = validate_classes(
        y_train,
        "TRAINING",
    )

    validate_classes(
        y_validation,
        "VALIDATION",
    )

    print(
        f"\nTraining records: {len(X_train):,}"
    )

    print(
        f"Validation records: {len(X_validation):,}"
    )

    print(f"Model features: {len(features)}")

    print(
        f"Regularisation C: {REGULARISATION_C}"
    )

    models = build_models()

    metrics_rows = []

    prediction_frames = []

    matrices = {}

    iterations = {}

    # --------------------------------------------------------
    # Train both classifiers
    # --------------------------------------------------------

    for name, model in models.items():

        print("\n" + "=" * 75)

        print(f"TRAINING: {name}")

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                ConvergenceWarning,
            )

            model.fit(
                X_train,
                y_train,
            )

        print("Training: COMPLETE")

        np.testing.assert_array_equal(
            model.classes_,
            CLASSES,
        )

        iterations[name] = [
            int(value)
            for value in model.n_iter_
        ]

        print(
            f"Iterations: {iterations[name]}"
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
            y_validation,
            probabilities,
        )

        metrics_rows.append(metrics)

        prediction_frames.append(
            predictions
        )

        matrices[name] = matrix

        save_model(
            name,
            model,
            features,
            preprocessor,
            threshold,
            X_validation,
            probabilities,
        )

    # --------------------------------------------------------
    # Probabilistic naive benchmark
    #
    # Use historical class frequencies from training only.
    # --------------------------------------------------------

    class_prior = (
        training_counts
        / training_counts.sum()
    )

    prior_probabilities = np.tile(
        class_prior,
        (len(validation), 1),
    )

    (
        prior_metrics,
        prior_predictions,
        prior_matrix,
    ) = evaluate_probabilities(
        "training_class_prior",
        validation,
        y_validation,
        prior_probabilities,
    )

    metrics_rows.append(prior_metrics)

    prediction_frames.append(
        prior_predictions
    )

    matrices[
        "training_class_prior"
    ] = prior_matrix

    # --------------------------------------------------------
    # Consolidate results
    # --------------------------------------------------------

    metrics = pd.DataFrame(metrics_rows)

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    assert len(predictions) == (
        len(validation) * 3
    )

    # --------------------------------------------------------
    # Compare with existing benchmarks
    # --------------------------------------------------------

    naive = pd.read_csv(
        BENCHMARK_DIR
        / "validation_direction_metrics.csv"
    ).rename(
        columns={"benchmark": "model"}
    )

    combined = pd.concat(
        [
            metrics,
            naive,
        ],
        ignore_index=True,
        sort=False,
    )

    print(
        "\nDIRECTION CLASSIFICATION COMPARISON"
    )

    print("=" * 75)

    print(
        combined[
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

    print("\nPROBABILITY PERFORMANCE")

    print("=" * 75)

    print(
        metrics[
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
    # Class-level performance
    # --------------------------------------------------------

    print("\nCLASS-LEVEL RECALL")

    print("=" * 75)

    print(
        metrics[
            [
                "model",
                "bearish_recall",
                "sideways_recall",
                "bullish_recall",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Save evaluation results
    # --------------------------------------------------------

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics.to_csv(
        RESULT_DIR / "classification_metrics.csv",
        index=False,
    )

    combined.to_csv(
        RESULT_DIR / "benchmark_comparison.csv",
        index=False,
    )

    for name, matrix in matrices.items():

        matrix.to_csv(
            RESULT_DIR
            / f"{name}_confusion_matrix.csv"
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

    print(
        "\nPrediction dataset round-trip: PASSED"
    )

    # --------------------------------------------------------
    # Save classification manifest
    # --------------------------------------------------------

    manifest = {
        "version": 1,

        "models": list(models.keys()),

        "feature_count": len(features),

        "features": features,

        "training_rows": len(train),

        "validation_rows": len(validation),

        "classes": CLASSES.tolist(),

        "class_names": CLASS_NAMES,

        "sideways_threshold": threshold,

        "forecast_horizon_sessions": 1,

        "regularisation_c": REGULARISATION_C,

        "max_iterations": MAX_ITERATIONS,

        "convergence_iterations": iterations,

        "training_class_prior": {
            name: float(class_prior[index])
            for index, name in enumerate(
                CLASS_NAMES
            )
        },

        "fitted_on": "training_only",

        "evaluated_on": "validation_only",

        "hyperparameter_tuning_completed": False,

        "probability_calibration_completed": False,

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
        RESULT_DIR / "classification_manifest.json",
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

    print("Classification models trained: 2")

    print("Probabilistic naive benchmarks: 1")

    print(
        f"Validation prediction records: "
        f"{len(predictions):,}"
    )

    print("Model convergence: PASSED")

    print("Probability validation: PASSED")

    print("Saved-model verification: PASSED")

    print("Training-only model fitting: PASSED")

    print("Held-out test dataset: NOT ACCESSED")

    print(f"Models saved to: {MODEL_DIR}")

    print(f"Results saved to: {RESULT_DIR}")

    print(
        "\nBASELINE CLASSIFICATION TRAINING: PASSED"
    )


if __name__ == "__main__":
    main()