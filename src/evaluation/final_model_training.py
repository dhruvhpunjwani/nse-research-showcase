from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from src.models.preprocessing import (
    fit_preprocessor,
    prepare_labelled_dataset,
)

from src.models.random_forest import (
    build_models,
)

from src.evaluation.walk_forward import (
    load_development_data,
)

from src.evaluation.walk_forward_evaluation import (
    load_fold,
    volatility_range_benchmark,
)

from src.evaluation.hyperparameter_search import (
    SEARCH_CONFIGURATIONS,
)

from src.evaluation.ensemble_experiments import (
    PRICE_NAMES,
    PROBABILITY_COLUMNS,
    KEY_COLUMNS,
    RETURN_COLUMNS,
    get_model,
    repair_ohlc,
    validate_alignment,
    file_sha256,
    heading,
    require,
)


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

WALK_FORWARD_DIR = (
    MODEL_DATA_DIR
    / "walk_forward"
)

ABLATION_MANIFEST_PATH = (
    WALK_FORWARD_DIR
    / "feature_ablation"
    / "feature_ablation_manifest.json"
)

CALIBRATION_PATH = (
    WALK_FORWARD_DIR
    / "calibration_intervals"
    / "final_calibration_parameters.json"
)

REGRESSION_REFERENCE_PATH = (
    WALK_FORWARD_DIR
    / "ensemble_experiments"
    / "regression_predictions.parquet"
)

DIRECTION_REFERENCE_PATH = (
    WALK_FORWARD_DIR
    / "ensemble_experiments"
    / "direction_predictions.parquet"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "final_evaluation"
)

OUTPUT_DIR = (
    MODEL_DATA_DIR
    / "final_evaluation"
)

BUNDLE_PATH = (
    MODEL_DIR
    / "final_model_bundle.joblib"
)

LOCK_PATH = (
    OUTPUT_DIR
    / "final_evaluation_lock.json"
)

RETURN_TARGETS = [
    f"target_{target}_return"
    for target in PRICE_NAMES
]

SELECTED_CONFIGURATIONS = {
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
}

SELECTED_PROBABILITY_MODEL = (
    "hybrid_probability_25"
)

SELECTED_INTERVAL_METHOD = (
    "range_scaled_residual"
)

COVERAGE_LEVELS = [
    0.80,
    0.90,
]


# ============================================================
# INPUT UTILITIES
# ============================================================

def load_json(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        return json.load(handle)


def save_json(data, path):

    temporary = path.with_suffix(
        ".tmp.json"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            data,
            handle,
            indent=4,
        )

    temporary.replace(path)


def get_source_hashes():

    paths = [
        ABLATION_MANIFEST_PATH,
        CALIBRATION_PATH,
        REGRESSION_REFERENCE_PATH,
        DIRECTION_REFERENCE_PATH,
    ]

    return {
        str(path.relative_to(PROJECT_ROOT)):
        file_sha256(path)

        for path in paths
    }


# ============================================================
# FEATURE CONFIGURATION
# ============================================================

def load_compact_features():

    manifest = load_json(
        ABLATION_MANIFEST_PATH
    )

    require(
        manifest["test_evaluated"] is False,
        "Unexpected test evaluation status.",
    )

    definitions = manifest[
        "feature_definitions"
    ]

    require(
        len(definitions) == 5,
        "Unexpected feature definition count.",
    )

    compact_definitions = [
        list(definition["compact"])
        for definition in definitions.values()
    ]

    compact = compact_definitions[0]

    require(
        len(compact) == 32,
        "Incorrect compact feature count.",
    )

    require(
        len(set(compact)) == 32,
        "Duplicate compact feature names.",
    )

    require(
        all(
            definition == compact
            for definition in compact_definitions
        ),
        "Compact features differ across folds.",
    )

    require(
        not any(
            feature.startswith("target_")
            or feature in [
                "ticker",
                "close",
                "trading_date",
            ]
            for feature in compact
        ),
        "Potential feature leakage.",
    )

    for name, parameters in (
        SELECTED_CONFIGURATIONS.items()
    ):

        require(
            parameters
            == SEARCH_CONFIGURATIONS[name],
            f"Configuration mismatch: {name}",
        )

    print("Compact feature definitions: VERIFIED")
    print("Random Forest configurations: VERIFIED")
    print(f"Selected model features: {len(compact)}")

    return compact


# ============================================================
# STATISTICAL BENCHMARK FITTING
# ============================================================

def fit_benchmark_parameters(train):

    target_values = train[
        RETURN_TARGETS
    ].to_numpy(dtype=float)

    require(
        np.isfinite(target_values).all(),
        "Invalid training return targets.",
    )

    market_medians = (
        train[RETURN_TARGETS]
        .median()
        .to_dict()
    )

    stock_medians = (
        train.groupby("ticker")[
            RETURN_TARGETS
        ]
        .median()
    )

    stock_medians = {
        str(ticker): {
            column: float(value)
            for column, value
            in row.items()
        }

        for ticker, row
        in stock_medians.to_dict(
            orient="index"
        ).items()
    }

    atr = (
        pd.to_numeric(
            train["atr_pct_14"],
            errors="raise",
        )
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    atr = atr.where(atr > 0)

    valid_atr = atr.notna()

    require(
        valid_atr.any(),
        "No valid training ATR observations.",
    )

    high_factor = float(
        (
            train.loc[
                valid_atr,
                "target_high_return",
            ]
            / atr.loc[valid_atr]
        ).median()
    )

    low_factor = float(
        (
            train.loc[
                valid_atr,
                "target_low_return",
            ]
            / atr.loc[valid_atr]
        ).median()
    )

    atr_median = float(
        atr.median()
    )

    labels = train[
        "target_direction"
    ].to_numpy(dtype=int)

    require(
        np.isin(
            labels,
            [0, 1, 2],
        ).all(),
        "Invalid training direction labels.",
    )

    counts = np.bincount(
        labels,
        minlength=3,
    )

    require(
        (counts > 0).all(),
        "Missing training direction class.",
    )

    probabilities = (
        counts / counts.sum()
    ).tolist()

    return {
        "market_medians": {
            name: float(value)
            for name, value
            in market_medians.items()
        },

        "stock_medians":
            stock_medians,

        "high_factor":
            high_factor,

        "low_factor":
            low_factor,

        "training_atr_median":
            atr_median,

        "class_prior":
            probabilities,
    }


# ============================================================
# STATISTICAL BENCHMARK PREDICTION
# ============================================================

def predict_stock_median(
    frame,
    parameters,
):

    predictions = []

    for ticker in frame["ticker"]:

        medians = parameters[
            "stock_medians"
        ].get(
            str(ticker),
            parameters["market_medians"],
        )

        predictions.append([
            medians[target]
            for target in RETURN_TARGETS
        ])

    raw = np.asarray(
        predictions,
        dtype=float,
    )

    repaired, _, _ = repair_ohlc(
        raw,
        frame["close"],
    )

    return repaired


def predict_volatility_range(
    frame,
    parameters,
):

    atr = (
        pd.to_numeric(
            frame["atr_pct_14"],
            errors="raise",
        )
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    atr = (
        atr.where(atr > 0)
        .fillna(
            parameters[
                "training_atr_median"
            ]
        )
        .to_numpy(dtype=float)
    )

    predictions = np.zeros(
        (len(frame), 4),
        dtype=float,
    )

    predictions[:, 1] = np.maximum(
        parameters["high_factor"] * atr,
        0.0,
    )

    predictions[:, 2] = np.minimum(
        parameters["low_factor"] * atr,
        0.0,
    )

    return predictions


def predict_class_prior(
    frame,
    parameters,
):

    prior = np.asarray(
        parameters["class_prior"],
        dtype=float,
    )

    return np.tile(
        prior,
        (len(frame), 1),
    )


# ============================================================
# BENCHMARK REPRODUCIBILITY AUDIT
# ============================================================

def verify_benchmark_reproduction(
    development,
    source_hashes,
):

    datasets, _ = load_fold(
        development,
        1,
        source_hashes,
    )

    train = datasets[
        "train"
    ]["raw"]

    validation = (
        datasets["validation"]["raw"]
        .copy()
    )

    validation["fold"] = 1

    validation = (
        validation
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    parameters = (
        fit_benchmark_parameters(train)
    )

    regression_reference = pd.read_parquet(
        REGRESSION_REFERENCE_PATH
    )

    direction_reference = pd.read_parquet(
        DIRECTION_REFERENCE_PATH
    )

    stock_reference = get_model(
        regression_reference,
        "stock_median",
    )

    stock_reference = stock_reference.loc[
        stock_reference["fold"] == 1
    ].reset_index(drop=True)

    validate_alignment(
        validation,
        stock_reference,
        KEY_COLUMNS,
    )

    stock_predictions = predict_stock_median(
        validation,
        parameters,
    )

    np.testing.assert_allclose(
        stock_predictions,
        stock_reference[
            RETURN_COLUMNS
        ].to_numpy(dtype=float),
        atol=1e-12,
        rtol=1e-10,
    )

    print(
        "Stock median benchmark reproduction: "
        "PASSED"
    )

    range_reference = get_model(
        regression_reference,
        "volatility_scaled_range",
    )

    range_reference = range_reference.loc[
        range_reference["fold"] == 1
    ].reset_index(drop=True)

    validate_alignment(
        validation,
        range_reference,
        KEY_COLUMNS,
    )

    range_predictions = (
        predict_volatility_range(
            validation,
            parameters,
        )
    )

    original_range, _ = (
        volatility_range_benchmark(
            train,
            validation,
        )
    )

    np.testing.assert_allclose(
        range_predictions,
        original_range,
        atol=1e-12,
        rtol=1e-10,
    )

    repaired_range, _, _ = repair_ohlc(
        range_predictions,
        validation["close"],
    )

    np.testing.assert_allclose(
        repaired_range,
        range_reference[
            RETURN_COLUMNS
        ].to_numpy(dtype=float),
        atol=1e-12,
        rtol=1e-10,
    )

    print(
        "Volatility benchmark reproduction: "
        "PASSED"
    )

    prior_reference = get_model(
        direction_reference,
        "training_class_prior",
    )

    prior_reference = prior_reference.loc[
        prior_reference["fold"] == 1
    ].reset_index(drop=True)

    validate_alignment(
        validation,
        prior_reference,
        KEY_COLUMNS,
    )

    prior_predictions = predict_class_prior(
        validation,
        parameters,
    )

    np.testing.assert_allclose(
        prior_predictions,
        prior_reference[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float),
        atol=1e-12,
        rtol=1e-10,
    )

    print(
        "Class prior reproduction: "
        "PASSED"
    )


# ============================================================
# CALIBRATION PARAMETERS
# ============================================================

def load_calibration_parameters(
    development,
):

    parameters = load_json(
        CALIBRATION_PATH
    )

    require(
        parameters[
            "held_out_test_accessed"
        ] is False,
        "Invalid calibration provenance.",
    )

    latest_target_date = pd.Timestamp(
        parameters[
            "latest_calibration_target_date"
        ]
    )

    require(
        latest_target_date
        <= development["target_date"].max(),
        "Calibration extends beyond development.",
    )

    temperature = float(
        parameters["temperatures"][
            SELECTED_PROBABILITY_MODEL
        ]
    )

    require(
        np.isfinite(temperature)
        and temperature > 0,
        "Invalid calibration temperature.",
    )

    quantiles = [
        item
        for item in parameters[
            "interval_quantiles"
        ]
        if item["method"]
        == SELECTED_INTERVAL_METHOD
        and item["nominal_coverage"]
        in COVERAGE_LEVELS
    ]

    require(
        len(quantiles) == 8,
        "Incorrect interval parameter count.",
    )

    require(
        {
            (
                item["target"],
                item["nominal_coverage"],
            )

            for item in quantiles
        }
        == {
            (target, coverage)

            for target in PRICE_NAMES
            for coverage in COVERAGE_LEVELS
        },
        "Invalid interval parameter coverage.",
    )

    for item in quantiles:

        require(
            np.isfinite(item["quantile"])
            and item["quantile"] >= 0,
            "Invalid interval quantile.",
        )

    range_scale_floor = float(
        parameters["range_scale_floor"]
    )

    require(
        range_scale_floor > 0,
        "Invalid range scale floor.",
    )

    return {
        "probability_model":
            SELECTED_PROBABILITY_MODEL,

        "temperature":
            temperature,

        "interval_method":
            SELECTED_INTERVAL_METHOD,

        "interval_quantiles":
            quantiles,

        "range_scale_floor":
            range_scale_floor,

        "latest_calibration_target_date":
            str(latest_target_date.date()),
    }


# ============================================================
# FINAL RANDOM FOREST TRAINING
# ============================================================

def train_final_models(
    processed,
    features,
):

    X_train = processed[
        features
    ]

    regression_targets = processed[
        RETURN_TARGETS
    ]

    direction_target = processed[
        "target_direction"
    ].to_numpy(dtype=int)

    require(
        np.isfinite(
            X_train.to_numpy(dtype=float)
        ).all(),
        "Non-finite training features.",
    )

    require(
        np.isfinite(
            regression_targets.to_numpy(
                dtype=float
            )
        ).all(),
        "Invalid regression targets.",
    )

    models = {}

    configurations = {}

    for configuration_name, parameters in (
        SELECTED_CONFIGURATIONS.items()
    ):

        for base_name in [
            "random_forest_regressor",
            "random_forest_classifier",
        ]:

            name = (
                f"{base_name}"
                f"__compact"
                f"__{configuration_name}"
            )

            heading(
                f"FINAL TRAINING: {name}"
            )

            model = build_models()[
                base_name
            ]

            model.set_params(
                **parameters
            )

            if base_name.endswith(
                "_regressor"
            ):

                model.fit(
                    X_train,
                    regression_targets,
                )

                sample = model.predict(
                    X_train.iloc[:100]
                )

                require(
                    sample.shape == (100, 4),
                    "Incorrect regression shape.",
                )

            else:

                model.fit(
                    X_train,
                    direction_target,
                )

                np.testing.assert_array_equal(
                    model.classes_,
                    np.array([0, 1, 2]),
                )

                sample = model.predict_proba(
                    X_train.iloc[:100]
                )

                require(
                    sample.shape == (100, 3),
                    "Incorrect probability shape.",
                )

                require(
                    np.allclose(
                        sample.sum(axis=1),
                        1.0,
                        atol=1e-6,
                        rtol=0,
                    ),
                    "Invalid classifier probabilities.",
                )

            require(
                np.isfinite(sample).all(),
                "Invalid sample predictions.",
            )

            models[name] = model

            configurations[name] = {
                "base_model": base_name,
                "feature_set": "compact",
                "parameters": parameters,
            }

            print(
                f"Training observations: "
                f"{len(X_train):,}"
            )

            print(
                f"Model features: "
                f"{len(features)}"
            )

            print("Model training: COMPLETE")

    require(
        len(models) == 4,
        "Unexpected final model count.",
    )

    return models, configurations


# ============================================================
# SERIALIZATION VALIDATION
# ============================================================

def save_model_bundle(
    bundle,
    processed,
):

    temporary_path = (
        MODEL_DIR
        / "final_model_bundle.tmp.joblib"
    )

    joblib.dump(
        bundle,
        temporary_path,
        compress=3,
    )

    restored = joblib.load(
        temporary_path
    )

    require(
        restored["features"]
        == bundle["features"],
        "Saved feature definitions changed.",
    )

    require(
        set(restored["models"])
        == set(bundle["models"]),
        "Saved model names changed.",
    )

    sample = processed[
        bundle["features"]
    ].iloc[:100]

    for name, model in (
        bundle["models"].items()
    ):

        restored_model = restored[
            "models"
        ][name]

        if name.startswith(
            "random_forest_regressor"
        ):

            original_predictions = (
                model.predict(sample)
            )

            restored_predictions = (
                restored_model.predict(sample)
            )

        else:

            original_predictions = (
                model.predict_proba(sample)
            )

            restored_predictions = (
                restored_model.predict_proba(
                    sample
                )
            )

        np.testing.assert_allclose(
            original_predictions,
            restored_predictions,
            atol=1e-12,
            rtol=1e-10,
        )

    temporary_path.replace(
        BUNDLE_PATH
    )

    print(
        "Saved-model prediction consistency: PASSED"
    )

    print(
        f"{BUNDLE_PATH.name}: saved and verified"
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    heading("FINAL MODEL TRAINING")

    require(
        not LOCK_PATH.exists(),
        "Final configuration lock already exists. "
        "Do not overwrite a frozen evaluation.",
    )

    original_hashes = get_source_hashes()

    (
        development,
        candidates,
        development_hashes,
        split_manifest,
    ) = load_development_data()

    require(
        split_manifest["test_evaluated"]
        is False,
        "Test dataset was previously evaluated.",
    )

    require(
        len(development) == 10470,
        "Unexpected development record count.",
    )

    selected_features = (
        load_compact_features()
    )

    heading(
        "BENCHMARK REPRODUCIBILITY AUDIT"
    )

    verify_benchmark_reproduction(
        development,
        development_hashes,
    )

    heading(
        "FINAL DEVELOPMENT PREPROCESSING"
    )

    preprocessor = fit_preprocessor(
        development,
        candidates,
    )

    require(
        set(selected_features).issubset(
            preprocessor["selected_features"]
        ),
        "Required compact features are missing.",
    )

    processed = prepare_labelled_dataset(
        development,
        preprocessor,
    )

    require(
        len(processed)
        == len(development),
        "Preprocessing record count changed.",
    )

    require(
        np.isfinite(
            processed[selected_features]
            .to_numpy(dtype=float)
        ).all(),
        "Final preprocessing failed.",
    )

    print(
        f"Development records: "
        f"{len(development):,}"
    )

    print(
        f"Preprocessor feature count: "
        f"{len(preprocessor['selected_features'])}"
    )

    print(
        f"Selected model feature count: "
        f"{len(selected_features)}"
    )

    print(
        "Development-only preprocessing: PASSED"
    )

    heading(
        "FINAL STATISTICAL BENCHMARK FITTING"
    )

    benchmark_parameters = (
        fit_benchmark_parameters(
            development
        )
    )

    print(
        "Stock median universe:",
        len(
            benchmark_parameters[
                "stock_medians"
            ]
        ),
    )

    print(
        "Training class prior:",
        benchmark_parameters[
            "class_prior"
        ],
    )

    print(
        "Benchmark parameter fitting: PASSED"
    )

    heading(
        "FROZEN CALIBRATION PARAMETERS"
    )

    calibration = (
        load_calibration_parameters(
            development
        )
    )

    print(
        "Selected probability model:",
        calibration["probability_model"],
    )

    print(
        "Calibration temperature:",
        calibration["temperature"],
    )

    print(
        "Interval method:",
        calibration["interval_method"],
    )

    print(
        "Interval parameter count:",
        len(
            calibration[
                "interval_quantiles"
            ]
        ),
    )

    models, model_configurations = (
        train_final_models(
            processed,
            selected_features,
        )
    )

    require(
        original_hashes
        == get_source_hashes(),
        "Original development files changed.",
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    training_start = str(
        development["trading_date"]
        .min()
        .date()
    )

    training_end = str(
        development["trading_date"]
        .max()
        .date()
    )

    latest_target_date = str(
        development["target_date"]
        .max()
        .date()
    )

    bundle = {
        "version": 1,

        "status":
            "frozen_for_held_out_evaluation",

        "features":
            selected_features,

        "preprocessor":
            preprocessor,

        "models":
            models,

        "model_configurations":
            model_configurations,

        "benchmark_parameters":
            benchmark_parameters,

        "calibration":
            calibration,

        "sideways_threshold":
            float(
                split_manifest[
                    "sideways_threshold"
                ]
            ),

        "training_records":
            len(development),

        "training_start":
            training_start,

        "training_end":
            training_end,

        "latest_training_target_date":
            latest_target_date,

        "training_universe":
            sorted(
                development["ticker"]
                .unique()
                .tolist()
            ),

        "point_forecast_strategy": {
            "open":
                "hybrid_regression_50",

            "high":
                "volatility_scaled_range",

            "low":
                "stock_median",

            "close":
                "price_persistence",
        },

        "regression_ensemble_weights": {
            "shallow": 0.5,
            "moderate": 0.5,
        },

        "opening_ai_weight":
            0.50,

        "probability_ai_weight":
            0.25,

        "probability_ensemble_weights": {
            "shallow": 0.5,
            "moderate": 0.5,
        },

        "held_out_test_accessed":
            False,
    }

    heading(
        "SAVING FINAL MODEL BUNDLE"
    )

    save_model_bundle(
        bundle,
        processed,
    )

    lock = {
        "version": 1,

        "status":
            "frozen_before_test_evaluation",

        "model_bundle":
            str(
                BUNDLE_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),

        "model_bundle_sha256":
            file_sha256(BUNDLE_PATH),

        "development_source_hashes":
            development_hashes,

        "evaluation_source_hashes":
            original_hashes,

        "training_records":
            len(development),

        "training_start":
            training_start,

        "training_end":
            training_end,

        "latest_training_target_date":
            latest_target_date,

        "selected_features":
            selected_features,

        "model_configurations":
            model_configurations,

        "point_forecast_strategy":
            bundle[
                "point_forecast_strategy"
            ],

        "opening_ai_weight":
            bundle["opening_ai_weight"],

        "probability_ai_weight":
            bundle["probability_ai_weight"],

        "probability_model":
            SELECTED_PROBABILITY_MODEL,

        "calibration_temperature":
            calibration["temperature"],

        "interval_method":
            SELECTED_INTERVAL_METHOD,

        "coverage_levels":
            COVERAGE_LEVELS,

        "held_out_test_accessed":
            False,

        "production_model_approved":
            False,
    }

    save_json(
        lock,
        LOCK_PATH,
    )

    print(
        "final_evaluation_lock.json: saved"
    )

    heading("FINAL SUMMARY")

    print(
        "Development observations: 10,470"
    )

    print("Final trained estimators: 4")
    print("Compact model features: 32")

    print(
        f"Training start: {training_start}"
    )

    print(
        f"Training end: {training_end}"
    )

    print(
        "Latest training target date:",
        latest_target_date,
    )

    print(
        "Benchmark reproduction: PASSED"
    )

    print(
        "Development-only fitting: PASSED"
    )

    print(
        "Saved-model consistency: PASSED"
    )

    print(
        "Calibration parameters: FROZEN"
    )

    print(
        "Final model configuration: LOCKED"
    )

    print(
        "Held-out test dataset: NOT ACCESSED"
    )

    print(
        "Production model approval: DEFERRED"
    )

    print(
        f"Model bundle: {BUNDLE_PATH}"
    )

    print(
        f"Configuration lock: {LOCK_PATH}"
    )

    print(
        "\nFINAL MODEL TRAINING: PASSED"
    )


if __name__ == "__main__":
    main()