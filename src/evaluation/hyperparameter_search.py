import numpy as np
import pandas as pd

from src.evaluation.walk_forward import (
    OUTPUT_DIR,
    SPLIT_DIR,
    load_development_data,
)

from src.evaluation.walk_forward_evaluation import (
    load_fold,
    record_regression,
    record_classification,
    calculate_regression_metrics,
    calculate_direction_metrics,
    compare_pooled_benchmarks,
)

from src.evaluation.feature_ablation import (
    verify_reference_coverage,
)

from src.models.preprocessing import (
    load_json,
    save_json,
    save_parquet,
    file_sha256,
)

from src.models.baseline_regression import (
    RETURN_TARGETS,
    PRICE_NAMES,
)

from src.models.random_forest import (
    build_models,
)


# ============================================================
# CONFIGURATION
# ============================================================

REFERENCE_DIR = (
    OUTPUT_DIR / "feature_ablation"
)

RESULT_DIR = (
    OUTPUT_DIR / "hyperparameter_search"
)

MODEL_FEATURE_SETS = {
    "random_forest_regressor": "compact",

    "random_forest_classifier": "compact",

    "balanced_random_forest_classifier": "full",
}

SEARCH_CONFIGURATIONS = {
    "shallow": {
        "n_estimators": 200,
        "max_depth": 4,
        "min_samples_leaf": 50,
        "max_features": 0.5,
    },

    "moderate": {
        "n_estimators": 200,
        "max_depth": 6,
        "min_samples_leaf": 35,
        "max_features": 0.5,
    },

    "wider": {
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_leaf": 40,
        "max_features": 0.75,
    },
}

GROUP_COLUMNS = [
    "model",
    "kind",
    "feature_set",
    "base_model",
    "configuration",
]


# ============================================================
# LOAD REFERENCE EXPERIMENTS
# ============================================================

def load_reference_results(source_hashes):

    manifest = load_json(
        REFERENCE_DIR
        / "feature_ablation_manifest.json"
    )

    if manifest["source_files"] != source_hashes:

        raise ValueError(
            "Feature-ablation source data mismatch."
        )

    if manifest["test_evaluated"]:

        raise ValueError(
            "Unexpected test evaluation detected."
        )

    current_schedule_hash = file_sha256(
        OUTPUT_DIR / "walk_forward_manifest.json"
    )

    if (
        manifest["walk_forward_manifest_sha256"]
        != current_schedule_hash
    ):

        raise ValueError(
            "Walk-forward schedule mismatch."
        )

    regression = pd.read_parquet(
        REFERENCE_DIR
        / "regression_predictions.parquet"
    )

    direction = pd.read_parquet(
        REFERENCE_DIR
        / "direction_predictions.parquet"
    )

    assert len(regression) == 45000

    assert len(direction) == 90000

    for frame in [regression, direction]:

        frame["configuration"] = "original"

    print(
        "Reference experiment integrity: PASSED"
    )

    return (
        regression,
        direction,
        manifest,
    )


# ============================================================
# TRAIN ONE HYPERPARAMETER CONFIGURATION
# ============================================================

def evaluate_configuration(
    base_name,
    feature_set,
    features,
    configuration_name,
    parameters,
    fold_number,
    datasets,
    threshold,
):

    train = datasets[
        "train"
    ]["processed"]

    validation = datasets[
        "validation"
    ]["processed"]

    validation_raw = datasets[
        "validation"
    ]["raw"]

    if not features:

        raise ValueError(
            "Empty feature configuration."
        )

    if not set(features).issubset(
        train.columns
    ):

        raise ValueError(
            "Missing training features."
        )

    if not set(features).issubset(
        validation.columns
    ):

        raise ValueError(
            "Missing validation features."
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

    X_train = train[features]

    X_validation = validation[features]

    model = build_models()[base_name]

    model.set_params(
        **parameters
    )

    name = (
        f"{base_name}"
        f"__{feature_set}"
        f"__{configuration_name}"
    )

    print(
        f"Fold {fold_number} | "
        f"TRAINING: {name}"
    )

    regression_output = None

    diagnostics = None

    if base_name.endswith("_regressor"):

        model.fit(
            X_train,
            train[RETURN_TARGETS],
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

    else:

        y_train = train[
            "target_direction"
        ].to_numpy(dtype=int)

        model.fit(
            X_train,
            y_train,
        )

        np.testing.assert_array_equal(
            model.classes_,
            np.array([0, 1, 2]),
        )

        probabilities = model.predict_proba(
            X_validation
        )

        direction_output = (
            record_classification(
                name,
                "machine_learning",
                fold_number,
                validation_raw,
                probabilities,
            )
        )

    outputs = [
        direction_output
    ]

    if regression_output is not None:

        outputs.append(
            regression_output
        )

    for frame in outputs:

        frame["base_model"] = base_name

        frame["feature_set"] = feature_set

        frame["configuration"] = (
            configuration_name
        )

    diagnostic_row = {
        "fold": fold_number,
        "model": name,
        "feature_set": feature_set,
        "configuration": configuration_name,
        "feature_count": len(features),
    }

    if diagnostics is not None:

        diagnostic_row.update(
            diagnostics
        )

    print(
        f"{name}: COMPLETE"
    )

    return (
        regression_output,
        direction_output,
        diagnostic_row,
    )


# ============================================================
# VALIDATE EXPERIMENT OUTPUTS
# ============================================================

def validate_outputs(
    regression,
    direction,
):

    assert len(regression) == 60000

    assert len(direction) == 135000

    assert regression["model"].nunique() == 12

    assert direction["model"].nunique() == 27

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
                "Duplicate experiment predictions."
            )

        if not (
            frame.groupby("model").size()
            == 5000
        ).all():

            raise ValueError(
                "Inconsistent prediction coverage."
            )

        for column in [
            "trading_date",
            "target_date",
        ]:

            frame[column] = pd.to_datetime(
                frame[column]
            ).astype("datetime64[ms]")

    print(
        "Experiment prediction integrity: PASSED"
    )


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_results(
    regression,
    direction,
):

    pooled_regression = (
        calculate_regression_metrics(
            regression,
            GROUP_COLUMNS,
        )
    )

    fold_regression = (
        calculate_regression_metrics(
            regression,
            ["fold"] + GROUP_COLUMNS,
        )
    )

    pooled_direction = (
        calculate_direction_metrics(
            direction,
            GROUP_COLUMNS,
        )
    )

    fold_direction = (
        calculate_direction_metrics(
            direction,
            ["fold"] + GROUP_COLUMNS,
        )
    )

    comparison = compare_pooled_benchmarks(
        pooled_regression,
        fold_regression,
    )

    return {
        "pooled_regression":
            pooled_regression,

        "fold_regression":
            fold_regression,

        "pooled_direction":
            pooled_direction,

        "fold_direction":
            fold_direction,

        "benchmark_comparison":
            comparison,
    }


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(results):

    regression = results[
        "pooled_regression"
    ]

    direction = results[
        "pooled_direction"
    ]

    comparison = results[
        "benchmark_comparison"
    ]

    print("\nREGRESSION OPTIMISATION")

    print("=" * 75)

    table = regression.pivot(
        index="model",
        columns="target",
        values="return_mae_bps",
    ).reindex(
        columns=PRICE_NAMES
    ).sort_values("close")

    print(
        table.round(4).to_string()
    )

    print("\nTOP PRICE MODELS BY TARGET")

    print("=" * 75)

    for target in PRICE_NAMES:

        subset = comparison.loc[
            comparison["target"] == target
        ].sort_values(
            "return_mae_bps"
        ).head(4)

        print(
            f"\nTARGET: {target.upper()}"
        )

        print(
            subset[
                [
                    "model",
                    "return_mae_bps",
                    "benchmark_return_mae_bps",
                    "improvement_pct",
                    "folds_won",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\nDIRECTION OPTIMISATION")

    print("=" * 75)

    print(
        direction[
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

    print("\nPROBABILITY OPTIMISATION")

    print("=" * 75)

    print(
        direction.dropna(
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


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("CONTROLLED HYPERPARAMETER OPTIMISATION")

    print("=" * 75)

    schedule = load_json(
        OUTPUT_DIR
        / "walk_forward_manifest.json"
    )

    (
        development,
        _,
        source_hashes,
        _,
    ) = load_development_data()

    assert schedule[
        "source_files"
    ] == source_hashes

    threshold = float(
        schedule["sideways_threshold"]
    )

    (
        reference_regression,
        reference_direction,
        reference_manifest,
    ) = load_reference_results(
        source_hashes
    )

    regression_frames = [
        reference_regression
    ]

    direction_frames = [
        reference_direction
    ]

    diagnostic_rows = []

    training_runs = 0

    # --------------------------------------------------------
    # Evaluate controlled search space
    # --------------------------------------------------------

    for definition in schedule["folds"]:

        fold_number = definition["fold"]

        print("\n" + "=" * 75)

        print(
            f"HYPERPARAMETER SEARCH FOLD {fold_number}"
        )

        print("=" * 75)

        datasets, available_features = load_fold(
            development,
            fold_number,
            source_hashes,
        )

        validation = datasets[
            "validation"
        ]["raw"]

        verify_reference_coverage(
            reference_regression,
            validation,
            fold_number,
        )

        verify_reference_coverage(
            reference_direction,
            validation,
            fold_number,
        )

        definitions = reference_manifest[
            "feature_definitions"
        ][str(fold_number)]

        for base_name, feature_set in (
            MODEL_FEATURE_SETS.items()
        ):

            selected_features = definitions[
                feature_set
            ]

            if not set(
                selected_features
            ).issubset(
                available_features
            ):

                raise ValueError(
                    "Feature definition mismatch."
                )

            if (
                len(selected_features)
                != len(set(selected_features))
            ):

                raise ValueError(
                    "Duplicate selected features."
                )

            for configuration_name, parameters in (
                SEARCH_CONFIGURATIONS.items()
            ):

                (
                    regression,
                    direction,
                    diagnostics,
                ) = evaluate_configuration(
                    base_name,
                    feature_set,
                    selected_features,
                    configuration_name,
                    parameters,
                    fold_number,
                    datasets,
                    threshold,
                )

                if regression is not None:

                    regression_frames.append(
                        regression
                    )

                direction_frames.append(
                    direction
                )

                diagnostic_rows.append(
                    diagnostics
                )

                training_runs += 1

                print(
                    f"Overall progress: "
                    f"{training_runs}/45"
                )

    assert training_runs == 45

    # --------------------------------------------------------
    # Consolidate predictions
    # --------------------------------------------------------

    regression = pd.concat(
        regression_frames,
        ignore_index=True,
    )

    direction = pd.concat(
        direction_frames,
        ignore_index=True,
    )

    validate_outputs(
        regression,
        direction,
    )

    results = calculate_results(
        regression,
        direction,
    )

    display_results(results)

    # --------------------------------------------------------
    # Verify source integrity
    # --------------------------------------------------------

    for filename, expected_hash in (
        source_hashes.items()
    ):

        assert file_sha256(
            SPLIT_DIR / filename
        ) == expected_hash

    print(
        "\nOriginal dataset integrity: PASSED"
    )

    # --------------------------------------------------------
    # Save optimisation outputs
    # --------------------------------------------------------

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, frame in results.items():

        frame.to_csv(
            RESULT_DIR / f"{name}.csv",
            index=False,
        )

        print(f"{name}.csv: saved")

    pd.DataFrame(
        diagnostic_rows
    ).to_csv(
        RESULT_DIR
        / "search_diagnostics.csv",
        index=False,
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
    # Save experiment manifest
    # --------------------------------------------------------

    manifest = {
        "version": 1,

        "experiment":
            "controlled_hyperparameter_search",

        "fold_count": 5,

        "candidate_models":
            MODEL_FEATURE_SETS,

        "search_configurations":
            SEARCH_CONFIGURATIONS,

        "new_training_runs": training_runs,

        "reference_regression_records":
            len(reference_regression),

        "reference_direction_records":
            len(reference_direction),

        "regression_prediction_records":
            len(regression),

        "direction_prediction_records":
            len(direction),

        "source_files":
            source_hashes,

        "walk_forward_manifest_sha256":
            file_sha256(
                OUTPUT_DIR
                / "walk_forward_manifest.json"
            ),

        "feature_ablation_manifest_sha256":
            file_sha256(
                REFERENCE_DIR
                / "feature_ablation_manifest.json"
            ),

        "reference_prediction_hashes": {
            filename: file_sha256(
                REFERENCE_DIR / filename
            )
            for filename in [
                "regression_predictions.parquet",
                "direction_predictions.parquet",
            ]
        },

        "search_evaluation":
            "development_walk_forward_folds",

        "production_models_selected": False,

        "probability_calibration_completed": False,

        "test_evaluated": False,
    }

    save_json(
        manifest,
        RESULT_DIR
        / "hyperparameter_search_manifest.json",
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nFINAL SUMMARY")

    print("=" * 75)

    print("Walk-forward folds: 5")

    print("Hyperparameter configurations: 3")

    print("Model types: 3")

    print(
        f"New training runs: {training_runs}"
    )

    print(
        f"Regression predictions: "
        f"{len(regression):,}"
    )

    print(
        f"Direction predictions: "
        f"{len(direction):,}"
    )

    print("Independent preprocessing: VERIFIED")

    print("Original datasets: UNCHANGED")

    print("Held-out test dataset: NOT ACCESSED")

    print(
        f"Results saved to: {RESULT_DIR}"
    )

    print(
        "\nHYPERPARAMETER OPTIMISATION: PASSED"
    )


if __name__ == "__main__":
    main()