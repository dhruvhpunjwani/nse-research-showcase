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
# PATHS AND CONFIGURATION
# ============================================================

EVALUATION_DIR = OUTPUT_DIR / "evaluation"

RESULT_DIR = OUTPUT_DIR / "feature_ablation"

MODEL_NAMES = [
    "random_forest_regressor",
    "random_forest_classifier",
    "balanced_random_forest_classifier",
]

CALENDAR_FEATURES = {
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "days_since_previous_session",
    "is_calendar_month_end",
}

MARKET_PREFIXES = (
    "nifty50_",
    "banknifty_",
)

RELATIVE_MARKET_PREFIXES = (
    "excess_return_",
    "correlation_",
    "beta_",
)

COMPACT_FEATURES = [
    "return_1d",
    "return_2d",
    "return_5d",
    "return_10d",
    "return_20d",
    "overnight_gap",
    "intraday_return",
    "daily_range_pct",
    "close_position",
    "price_to_sma_20",
    "price_to_sma_50",
    "price_to_ema_12",
    "price_to_ema_26",
    "volatility_10d",
    "volatility_20d",
    "atr_pct_14",
    "atr_pct_21",
    "rsi_14",
    "macd_histogram_to_close",
    "relative_volume_20",
    "volume_change_1d",
    "mfi_14",
    "nifty50_return_1d",
    "nifty50_return_5d",
    "nifty50_volatility_20d",
    "banknifty_return_1d",
    "banknifty_return_5d",
    "banknifty_volatility_20d",
    "excess_return_nifty50_1d",
    "beta_nifty50_20d",
    "day_of_week_sin",
    "day_of_week_cos",
]


# ============================================================
# DEFINE FEATURE SUBSETS
# ============================================================

def build_feature_subsets(features):

    stock_only = [
        column
        for column in features

        if not column.startswith(
            MARKET_PREFIXES
            + RELATIVE_MARKET_PREFIXES
        )
    ]

    market_only = [
        column
        for column in features

        if (
            column.startswith(
                MARKET_PREFIXES
            )
            or column in CALENDAR_FEATURES
        )
    ]

    compact = [
        column
        for column in COMPACT_FEATURES
        if column in features
    ]

    subsets = {
        "stock_only": stock_only,
        "market_only": market_only,
        "compact": compact,
    }

    for name, columns in subsets.items():

        if not columns:

            raise ValueError(
                f"Empty feature subset: {name}"
            )

        if len(columns) != len(set(columns)):

            raise ValueError(
                f"Duplicate features: {name}"
            )

        if not set(columns).issubset(
            features
        ):

            raise ValueError(
                f"Unknown features: {name}"
            )

        if any(
            column.startswith("target_")
            for column in columns
        ):

            raise ValueError(
                f"Target leakage: {name}"
            )

    return subsets


# ============================================================
# LOAD EXISTING FULL-FEATURE RESULTS
# ============================================================

def load_reference_predictions(
    source_hashes,
):

    manifest = load_json(
        EVALUATION_DIR
        / "evaluation_manifest.json"
    )

    if manifest["source_files"] != source_hashes:

        raise ValueError(
            "Existing predictions use different "
            "development datasets."
        )

    current_hash = file_sha256(
        OUTPUT_DIR
        / "walk_forward_manifest.json"
    )

    if (
        manifest[
            "walk_forward_manifest_sha256"
        ]
        != current_hash
    ):

        raise ValueError(
            "Walk-forward schedule has changed."
        )

    regression = pd.read_parquet(
        EVALUATION_DIR
        / "regression_predictions.parquet"
    )

    direction = pd.read_parquet(
        EVALUATION_DIR
        / "direction_predictions.parquet"
    )

    regression = regression.loc[
        (
            regression["kind"]
            == "benchmark"
        )
        | (
            regression["model"]
            == "random_forest_regressor"
        )
    ].copy()

    direction = direction.loc[
        (
            direction["kind"]
            == "benchmark"
        )
        | direction["model"].isin(
            MODEL_NAMES
        )
    ].copy()

    assert len(regression) == 30000

    assert len(direction) == 45000

    # Full-feature predictions are reused without
    # retraining the corresponding models.

    for frame in [
        regression,
        direction,
    ]:

        frame["feature_set"] = np.where(
            frame["kind"] == "benchmark",
            "benchmark",
            "full",
        )

        frame["base_model"] = frame["model"]

    return regression, direction


# ============================================================
# VERIFY REFERENCE PREDICTION COVERAGE
# ============================================================

def verify_reference_coverage(
    frame,
    validation,
    fold_number,
):

    columns = [
        "ticker",
        "trading_date",
        "target_date",
        "target_direction",
    ]

    expected = validation[
        columns
    ].copy().sort_values(
        [
            "trading_date",
            "ticker",
        ]
    ).reset_index(drop=True)

    reference = frame.loc[
        frame["fold"] == fold_number
    ]

    for name, group in reference.groupby(
        "model"
    ):

        actual = group[
            columns
        ].copy().sort_values(
            [
                "trading_date",
                "ticker",
            ]
        ).reset_index(drop=True)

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


# ============================================================
# TRAIN AND EVALUATE ONE FEATURE SUBSET
# ============================================================

def evaluate_subset(
    name,
    selected_features,
    fold_number,
    datasets,
    threshold,
):

    train = datasets["train"]["processed"]

    validation = datasets[
        "validation"
    ]["processed"]

    validation_raw = datasets[
        "validation"
    ]["raw"]

    X_train = train[selected_features]

    X_validation = validation[
        selected_features
    ]

    y_regression = train[
        RETURN_TARGETS
    ]

    y_direction = train[
        "target_direction"
    ].to_numpy(dtype=int)

    models = build_models()

    regression_frames = []

    direction_frames = []

    diagnostic_rows = []

    for base_name, model in models.items():

        model_name = (
            f"{base_name}__{name}"
        )

        print(
            f"Fold {fold_number} | "
            f"{name} | "
            f"TRAINING: {base_name}"
        )

        if base_name.endswith(
            "_regressor"
        ):

            model.fit(
                X_train,
                y_regression,
            )

            predicted_returns = model.predict(
                X_validation
            )

            (
                regression,
                direction,
                diagnostics,
            ) = record_regression(
                model_name,
                "machine_learning",
                fold_number,
                validation_raw,
                predicted_returns,
                threshold,
            )

            regression["feature_set"] = name

            regression["base_model"] = base_name

            direction["feature_set"] = name

            direction["base_model"] = base_name

            regression_frames.append(
                regression
            )

            direction_frames.append(
                direction
            )

            diagnostic_rows.append({
                "fold": fold_number,

                "model": model_name,

                "feature_set": name,

                **diagnostics,
            })

        else:

            model.fit(
                X_train,
                y_direction,
            )

            np.testing.assert_array_equal(
                model.classes_,
                np.array([0, 1, 2]),
            )

            probabilities = model.predict_proba(
                X_validation
            )

            direction = record_classification(
                model_name,
                "machine_learning",
                fold_number,
                validation_raw,
                probabilities,
            )

            direction["feature_set"] = name

            direction["base_model"] = base_name

            direction_frames.append(
                direction
            )

        print(
            f"{model_name}: COMPLETE"
        )

    return (
        pd.concat(
            regression_frames,
            ignore_index=True,
        ),

        pd.concat(
            direction_frames,
            ignore_index=True,
        ),

        diagnostic_rows,
    )


# ============================================================
# VALIDATE EXPERIMENT PREDICTIONS
# ============================================================

def validate_predictions(
    regression,
    direction,
):

    for frame in [
        regression,
        direction,
    ]:

        if frame.duplicated(
            [
                "ticker",
                "trading_date",
                "model",
            ]
        ).any():

            raise ValueError(
                "Duplicate experiment predictions."
            )

        counts = frame.groupby(
            "model"
        ).size()

        if not (counts == 5000).all():

            raise ValueError(
                "Inconsistent model prediction counts."
            )

        for column in [
            "trading_date",
            "target_date",
        ]:

            frame[column] = pd.to_datetime(
                frame[column]
            ).astype("datetime64[ms]")

    assert len(regression) == 45000

    assert len(direction) == 90000

    print(
        "Feature-ablation prediction integrity: PASSED"
    )


# ============================================================
# CALCULATE PERFORMANCE COMPARISONS
# ============================================================

def build_comparisons(
    regression,
    direction,
):

    pooled_regression = (
        calculate_regression_metrics(
            regression,
            [
                "model",
                "kind",
                "feature_set",
                "base_model",
            ],
        )
    )

    fold_regression = (
        calculate_regression_metrics(
            regression,
            [
                "fold",
                "model",
                "kind",
                "feature_set",
                "base_model",
            ],
        )
    )

    pooled_direction = (
        calculate_direction_metrics(
            direction,
            [
                "model",
                "kind",
                "feature_set",
                "base_model",
            ],
        )
    )

    fold_direction = (
        calculate_direction_metrics(
            direction,
            [
                "fold",
                "model",
                "kind",
                "feature_set",
                "base_model",
            ],
        )
    )

    benchmark_comparison = (
        compare_pooled_benchmarks(
            pooled_regression,
            fold_regression,
        )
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
            benchmark_comparison,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("FEATURE ABLATION EXPERIMENTS")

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

    (
        reference_regression,
        reference_direction,
    ) = load_reference_predictions(
        source_hashes
    )

    regression_frames = [
        reference_regression
    ]

    direction_frames = [
        reference_direction
    ]

    feature_definitions = {}

    feature_rows = []

    diagnostic_rows = []

    # --------------------------------------------------------
    # Run experiments across all five folds
    # --------------------------------------------------------

    for definition in manifest["folds"]:

        fold_number = definition["fold"]

        print("\n" + "=" * 75)

        print(
            f"FEATURE ABLATION FOLD {fold_number}"
        )

        print("=" * 75)

        datasets, features = load_fold(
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

        subsets = build_feature_subsets(
            features
        )

        feature_definitions[
            str(fold_number)
        ] = {
            "full": features,
            **subsets,
        }

        feature_rows.append({
            "fold": fold_number,

            "feature_set": "full",

            "feature_count": len(features),
        })

        for name, selected in subsets.items():

            print(
                f"\n{name}: "
                f"{len(selected)} features"
            )

            feature_rows.append({
                "fold": fold_number,

                "feature_set": name,

                "feature_count": len(selected),
            })

            (
                regression,
                direction,
                diagnostics,
            ) = evaluate_subset(
                name,
                selected,
                fold_number,
                datasets,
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

    # --------------------------------------------------------
    # Consolidate all predictions
    # --------------------------------------------------------

    regression = pd.concat(
        regression_frames,
        ignore_index=True,
    )

    direction = pd.concat(
        direction_frames,
        ignore_index=True,
    )

    validate_predictions(
        regression,
        direction,
    )

    results = build_comparisons(
        regression,
        direction,
    )

    feature_summary = pd.DataFrame(
        feature_rows
    )

    # --------------------------------------------------------
    # Display feature counts
    # --------------------------------------------------------

    print("\nFEATURE SET SUMMARY")

    print("=" * 75)

    print(
        feature_summary.pivot(
            index="fold",
            columns="feature_set",
            values="feature_count",
        ).to_string()
    )

    # --------------------------------------------------------
    # Regression comparison
    # --------------------------------------------------------

    print("\nREGRESSION FEATURE ABLATION")

    print("=" * 75)

    price_results = results[
        "pooled_regression"
    ]

    price_table = price_results.pivot(
        index="model",
        columns="target",
        values="return_mae_bps",
    ).reindex(
        columns=PRICE_NAMES
    ).sort_values("close")

    print(
        price_table.round(4).to_string()
    )

    print("\nBENCHMARK COMPARISON")

    print("=" * 75)

    print(
        results["benchmark_comparison"][
            [
                "model",
                "target",
                "return_mae_bps",
                "benchmark_return_mae_bps",
                "improvement_pct",
                "folds_won",
            ]
        ].sort_values(
            ["target", "return_mae_bps"]
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Direction comparison
    # --------------------------------------------------------

    direction_results = results[
        "pooled_direction"
    ]

    print("\nDIRECTION FEATURE ABLATION")

    print("=" * 75)

    print(
        direction_results[
            [
                "model",
                "feature_set",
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

    print("\nPROBABILITY FEATURE ABLATION")

    print("=" * 75)

    print(
        direction_results.dropna(
            subset=["log_loss"]
        )[
            [
                "model",
                "feature_set",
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
    # Check source integrity
    # --------------------------------------------------------

    for filename, expected_hash in (
        source_hashes.items()
    ):

        assert file_sha256(
            SPLIT_DIR / filename
        ) == expected_hash

    # --------------------------------------------------------
    # Save results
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

    feature_summary.to_csv(
        RESULT_DIR / "feature_summary.csv",
        index=False,
    )

    pd.DataFrame(
        diagnostic_rows
    ).to_csv(
        RESULT_DIR / "ohlc_diagnostics.csv",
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

    experiment_manifest = {
        "version": 1,

        "experiment": "feature_ablation",

        "base_models": MODEL_NAMES,

        "feature_sets": [
            "full",
            "stock_only",
            "market_only",
            "compact",
        ],

        "fold_count": 5,

        "new_model_training_runs": 45,

        "reused_full_feature_runs": 15,

        "feature_definitions":
            feature_definitions,

        "source_files": source_hashes,

        "walk_forward_manifest_sha256":
            file_sha256(
                OUTPUT_DIR
                / "walk_forward_manifest.json"
            ),

        "reference_evaluation_manifest_sha256":
            file_sha256(
                EVALUATION_DIR
                / "evaluation_manifest.json"
            ),

        "regression_prediction_records":
            len(regression),

        "direction_prediction_records":
            len(direction),

        "preprocessing_policy":
            "independent_fold_training_only",

        "test_evaluated": False,
    }

    save_json(
        experiment_manifest,
        RESULT_DIR
        / "feature_ablation_manifest.json",
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nFINAL SUMMARY")

    print("=" * 75)

    print("Feature configurations evaluated: 4")

    print("Walk-forward folds evaluated: 5")

    print("New configuration training runs: 45")

    print("Full-feature runs reused: 15")

    print(
        f"Regression prediction records: "
        f"{len(regression):,}"
    )

    print(
        f"Direction prediction records: "
        f"{len(direction):,}"
    )

    print("Original data integrity: PASSED")

    print("Held-out test dataset: NOT ACCESSED")

    print(
        f"Results saved to: {RESULT_DIR}"
    )

    print(
        "\nFEATURE ABLATION EXPERIMENTS: PASSED"
    )


if __name__ == "__main__":
    main()