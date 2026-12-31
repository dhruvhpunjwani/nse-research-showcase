import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "model_data"
    / "splits"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "model_data"
    / "preprocessed"
)

SPLIT_MANIFEST = SPLIT_DIR / "split_manifest.json"

MAX_MISSING_FRACTION = 0.40


# ============================================================
# FEATURE SELECTION
# ============================================================

EXCLUDED_FEATURES = {
    # Redundant return representation
    "log_return_1d",

    # Absolute historical prices
    "close_lag_1",
    "close_lag_2",
    "close_lag_3",
    "close_lag_5",
    "close_lag_10",

    # Absolute simple moving averages
    "sma_5",
    "sma_10",
    "sma_20",
    "sma_50",
    "sma_100",
    "sma_200",

    # Absolute exponential moving averages
    "ema_5",
    "ema_10",
    "ema_12",
    "ema_20",
    "ema_26",
    "ema_50",

    # Absolute volatility measurements
    "true_range",
    "atr_7",
    "atr_14",
    "atr_21",

    # Absolute MACD measurements
    "macd",
    "macd_signal",
    "macd_histogram",

    # Absolute Bollinger Band prices
    "bb_middle_20",
    "bb_upper_20",
    "bb_lower_20",

    # Absolute volume measurements
    "volume_ma_5",
    "volume_ma_10",
    "volume_ma_20",
    "volume_ma_50",

    # Cumulative / scale-dependent volume
    "obv",
    "obv_change_5d",

    # Absolute traded value
    "estimated_traded_value",
    "estimated_traded_value_ma_20",

    # Absolute illiquidity
    "amihud_illiquidity",
    "amihud_illiquidity_ma_20",
}


DERIVED_FEATURES = [
    "true_range_to_close",
    "macd_to_close",
    "macd_signal_to_close",
    "macd_histogram_to_close",
    "relative_traded_value_20",
    "relative_amihud_20",
]


METADATA_COLUMNS = [
    "ticker",
    "trading_date",
    "close",
]


TARGET_COLUMNS = [
    "target_date",
    "target_open",
    "target_high",
    "target_low",
    "target_close",
    "target_open_return",
    "target_high_return",
    "target_low_return",
    "target_close_return",
    "target_direction",
]


# ============================================================
# UTILITIES
# ============================================================

def file_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    temporary = path.with_suffix(".tmp.json")

    with open(
        temporary,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(path)


def numeric(series):
    return pd.to_numeric(
        series,
        errors="raise",
    ).astype("float64")


def safe_ratio(numerator, denominator):
    numerator = numeric(numerator)
    denominator = numeric(denominator)

    denominator = denominator.where(
        denominator > 0
    )

    return (
        numerator / denominator
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_candidates(features):

    if len(features) != len(set(features)):
        raise ValueError(
            "Duplicate candidate feature names."
        )

    forbidden = (
        set(METADATA_COLUMNS)
        | set(TARGET_COLUMNS)
    )

    invalid = [
        column
        for column in features
        if (
            column in forbidden
            or column.startswith("target_")
        )
    ]

    if invalid:
        raise ValueError(
            f"Potential target leakage: {invalid}"
        )

    missing = EXCLUDED_FEATURES - set(features)

    if missing:
        raise ValueError(
            "Expected candidate features missing: "
            f"{sorted(missing)}"
        )

    collisions = (
        set(DERIVED_FEATURES) & set(features)
    )

    if collisions:
        raise ValueError(
            f"Derived feature collisions: {collisions}"
        )


def validate_dataset(
    frame,
    candidates,
    name,
):

    required = (
        METADATA_COLUMNS
        + candidates
        + TARGET_COLUMNS
    )

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: missing columns: {missing}"
        )

    if frame.empty:
        raise ValueError(
            f"{name}: dataset is empty."
        )

    if not frame.columns.is_unique:
        raise ValueError(
            f"{name}: duplicate columns."
        )

    if frame.duplicated(
        ["ticker", "trading_date"]
    ).any():
        raise ValueError(
            f"{name}: duplicate ticker-date records."
        )

    if frame[
        METADATA_COLUMNS + TARGET_COLUMNS
    ].isna().any().any():
        raise ValueError(
            f"{name}: missing metadata or targets."
        )

    dates = pd.to_datetime(
        frame["trading_date"]
    )

    target_dates = pd.to_datetime(
        frame["target_date"]
    )

    if not (target_dates > dates).all():
        raise ValueError(
            f"{name}: invalid forecast dates."
        )

    close = numeric(frame["close"])

    if (
        not np.isfinite(close).all()
        or (close <= 0).any()
    ):
        raise ValueError(
            f"{name}: invalid closing prices."
        )

    if not frame["target_direction"].isin(
        [0, 1, 2]
    ).all():
        raise ValueError(
            f"{name}: invalid direction labels."
        )

    target_values = frame[
        [
            column
            for column in TARGET_COLUMNS
            if column != "target_date"
        ]
    ].to_numpy(dtype=float)

    if not np.isfinite(target_values).all():
        raise ValueError(
            f"{name}: invalid numeric targets."
        )

    print(f"{name} dataset validation: PASSED")


# ============================================================
# BUILD SCALE-INDEPENDENT FEATURES
# ============================================================

def build_model_features(
    frame,
    candidates,
):

    validate_candidates(candidates)

    required = candidates + ["close"]

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing raw inputs: {missing}"
        )

    retained = [
        column
        for column in candidates
        if column not in EXCLUDED_FEATURES
    ]

    features = pd.DataFrame(
        {
            column: numeric(frame[column])
            for column in retained
        },
        index=frame.index,
    )

    # Normalised price indicators

    features["true_range_to_close"] = safe_ratio(
        frame["true_range"],
        frame["close"],
    )

    features["macd_to_close"] = safe_ratio(
        frame["macd"],
        frame["close"],
    )

    features["macd_signal_to_close"] = safe_ratio(
        frame["macd_signal"],
        frame["close"],
    )

    features["macd_histogram_to_close"] = safe_ratio(
        frame["macd_histogram"],
        frame["close"],
    )

    # Relative traded value

    features["relative_traded_value_20"] = safe_ratio(
        frame["estimated_traded_value"],
        frame["estimated_traded_value_ma_20"],
    )

    # Relative illiquidity

    features["relative_amihud_20"] = safe_ratio(
        frame["amihud_illiquidity"],
        frame["amihud_illiquidity_ma_20"],
    )

    return features.replace(
        [np.inf, -np.inf],
        np.nan,
    )


# ============================================================
# FIT PREPROCESSOR -- TRAINING DATA ONLY
# ============================================================

def fit_preprocessor(
    train,
    candidates,
):

    features = build_model_features(
        train,
        candidates,
    )

    selected = []
    dropped = {}
    statistics = {}
    missingness = {}

    for column in features.columns:

        series = features[column]

        missing_fraction = float(
            series.isna().mean()
        )

        missingness[column] = missing_fraction

        # Remove features with excessive missingness

        if missing_fraction > MAX_MISSING_FRACTION:
            dropped[column] = (
                "excessive_training_missingness"
            )
            continue

        # Remove entirely missing or constant features

        if series.nunique(dropna=True) <= 1:
            dropped[column] = (
                "constant_or_empty_training_feature"
            )
            continue

        # All parameters are calculated on training only

        median = float(series.median())

        imputed = series.fillna(median)

        mean = float(imputed.mean())

        std = float(
            imputed.std(ddof=0)
        )

        if (
            not np.isfinite(median)
            or not np.isfinite(mean)
            or not np.isfinite(std)
            or std <= 1e-12
        ):
            dropped[column] = (
                "invalid_or_near_zero_training_variance"
            )
            continue

        selected.append(column)

        statistics[column] = {
            "median": median,
            "mean": mean,
            "std": std,
        }

    if not selected:
        raise ValueError(
            "No usable features remain."
        )

    return {
        "version": 1,
        "candidate_features": candidates,
        "candidate_feature_count": len(candidates),
        "excluded_raw_features": sorted(
            EXCLUDED_FEATURES
        ),
        "derived_features": DERIVED_FEATURES,
        "selected_features": selected,
        "selected_feature_count": len(selected),
        "dropped_features": dropped,
        "training_missingness": missingness,
        "statistics": statistics,
        "missing_threshold": MAX_MISSING_FRACTION,
        "imputation_method": "training_median",
        "scaling_method": "training_standardisation",
        "fitted_on": "training_only",
        "training_rows": len(train),
        "training_start": str(
            pd.to_datetime(
                train["trading_date"]
            ).min().date()
        ),
        "training_end": str(
            pd.to_datetime(
                train["trading_date"]
            ).max().date()
        ),
        "test_evaluated": False,
    }


# ============================================================
# APPLY SAVED PREPROCESSOR
# ============================================================

def apply_preprocessor(
    frame,
    preprocessor,
):

    features = build_model_features(
        frame,
        preprocessor["candidate_features"],
    )

    transformed = {}

    for column in preprocessor["selected_features"]:

        stats = preprocessor["statistics"][column]

        series = features[column].fillna(
            stats["median"]
        )

        transformed[column] = (
            series - stats["mean"]
        ) / stats["std"]

    result = pd.DataFrame(
        transformed,
        index=frame.index,
    )

    if not np.isfinite(
        result.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite preprocessed values detected."
        )

    return result


# ============================================================
# PREPARE LABELLED MODEL DATASET
# ============================================================

def prepare_labelled_dataset(
    frame,
    preprocessor,
):

    preserved = frame[
        METADATA_COLUMNS + TARGET_COLUMNS
    ].copy()

    # Consistent precision for Parquet round-trip

    for column in [
        "trading_date",
        "target_date",
    ]:
        preserved[column] = pd.to_datetime(
            preserved[column]
        ).astype("datetime64[ms]")

    features = apply_preprocessor(
        frame,
        preprocessor,
    )

    output = pd.concat(
        [
            preserved[METADATA_COLUMNS],
            features,
            preserved[TARGET_COLUMNS],
        ],
        axis=1,
    )

    return output.reset_index(drop=True)


# ============================================================
# PREPROCESSING VALIDATION
# ============================================================

def validate_preprocessed(
    original,
    processed,
    preprocessor,
    name,
):

    selected = preprocessor[
        "selected_features"
    ]

    expected_columns = (
        METADATA_COLUMNS
        + selected
        + TARGET_COLUMNS
    )

    if list(processed.columns) != expected_columns:
        raise ValueError(
            f"{name}: incorrect output columns."
        )

    if len(processed) != len(original):
        raise ValueError(
            f"{name}: record count changed."
        )

    print(f"{name} record count: PASSED")

    if processed.duplicated(
        ["ticker", "trading_date"]
    ).any():
        raise ValueError(
            f"{name}: duplicate records."
        )

    print(f"{name} duplicate validation: PASSED")

    if processed[selected].isna().any().any():
        raise ValueError(
            f"{name}: missing model features."
        )

    if not np.isfinite(
        processed[selected].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{name}: non-finite model features."
        )

    print(f"{name} finite-value validation: PASSED")

    # Verify metadata and labels remain unchanged

    columns = METADATA_COLUMNS + TARGET_COLUMNS

    expected = original[
        columns
    ].copy().reset_index(drop=True)

    for column in [
        "trading_date",
        "target_date",
    ]:
        expected[column] = pd.to_datetime(
            expected[column]
        ).astype("datetime64[ms]")

    actual = processed[
        columns
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_exact=True,
    )

    print(f"{name} target integrity: PASSED")

    # Targets must never be part of model inputs

    assert not (
        set(selected) & set(TARGET_COLUMNS)
    )

    assert not (
        set(selected) & set(METADATA_COLUMNS)
    )

    assert not any(
        column.startswith("target_")
        for column in selected
    )

    print(f"{name} feature isolation: PASSED")

    # Confirm transformed training features
    # have approximately zero mean and unit variance

    if name == "TRAIN":

        means = processed[selected].mean()

        stds = processed[selected].std(ddof=0)

        np.testing.assert_allclose(
            means.to_numpy(),
            0,
            atol=1e-7,
        )

        np.testing.assert_allclose(
            stds.to_numpy(),
            1,
            atol=1e-7,
        )

        print("Training standardisation: PASSED")


# ============================================================
# TRANSFORMATION CONSISTENCY
# ============================================================

def validate_transform_consistency(
    validation,
    preprocessor,
):

    full = apply_preprocessor(
        validation,
        preprocessor,
    )

    subset = validation.iloc[:10].copy()

    partial = apply_preprocessor(
        subset,
        preprocessor,
    )

    pd.testing.assert_frame_equal(
        full.iloc[:10],
        partial,
        check_exact=True,
    )

    print(
        "Batch-independent transformation: PASSED"
    )

    # Removing labels must not affect features

    unlabelled = validation.drop(
        columns=TARGET_COLUMNS
    )

    without_targets = apply_preprocessor(
        unlabelled,
        preprocessor,
    )

    pd.testing.assert_frame_equal(
        full,
        without_targets,
        check_exact=True,
    )

    print(
        "Unlabelled inference compatibility: PASSED"
    )


# ============================================================
# SAVE AND VERIFY
# ============================================================

def save_parquet(
    frame,
    path,
):

    temporary = path.with_suffix(
        ".tmp.parquet"
    )

    frame.to_parquet(
        temporary,
        index=False,
    )

    restored = pd.read_parquet(
        temporary
    )

    pd.testing.assert_frame_equal(
        frame,
        restored,
        check_exact=True,
    )

    temporary.replace(path)

    print(f"{path.name}: saved and verified")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FEATURE SELECTION AND PREPROCESSING")
    print("=" * 70)

    split_manifest = load_json(
        SPLIT_MANIFEST
    )

    candidates = list(
        split_manifest["candidate_features"]
    )

    validate_candidates(candidates)

    train_path = SPLIT_DIR / "train.parquet"

    validation_path = (
        SPLIT_DIR / "validation.parquet"
    )

    train_hash = file_sha256(train_path)
    validation_hash = file_sha256(validation_path)

    # --------------------------------------------------------
    # Load training data and fit preprocessing
    # --------------------------------------------------------

    train = pd.read_parquet(train_path)

    validate_dataset(
        train,
        candidates,
        "TRAIN",
    )

    print("\nFITTING PREPROCESSOR")
    print("=" * 70)

    preprocessor = fit_preprocessor(
        train,
        candidates,
    )

    print(
        f"Original candidate features: "
        f"{len(candidates)}"
    )

    print(
        f"Excluded raw features: "
        f"{len(EXCLUDED_FEATURES)}"
    )

    print(
        f"Derived features: "
        f"{len(DERIVED_FEATURES)}"
    )

    print(
        f"Data-quality exclusions: "
        f"{len(preprocessor['dropped_features'])}"
    )

    print(
        f"Final selected features: "
        f"{preprocessor['selected_feature_count']}"
    )

    print(
        f"Training records: {len(train):,}"
    )

    print(
        "Preprocessor fitted exclusively on training."
    )

    # --------------------------------------------------------
    # Load validation AFTER preprocessing has been fitted
    # --------------------------------------------------------

    validation = pd.read_parquet(
        validation_path
    )

    validate_dataset(
        validation,
        candidates,
        "VALIDATION",
    )

    latest_training_target = pd.to_datetime(
        train["target_date"]
    ).max()

    earliest_validation_date = pd.to_datetime(
        validation["trading_date"]
    ).min()

    if (
        latest_training_target
        >= earliest_validation_date
    ):
        raise ValueError(
            "Training targets overlap validation dates."
        )

    print(
        "Chronological boundary validation: PASSED"
    )

    # --------------------------------------------------------
    # Transform datasets
    # --------------------------------------------------------

    train_processed = prepare_labelled_dataset(
        train,
        preprocessor,
    )

    validation_processed = prepare_labelled_dataset(
        validation,
        preprocessor,
    )

    # --------------------------------------------------------
    # Validate outputs
    # --------------------------------------------------------

    print("\nVALIDATION")
    print("=" * 70)

    validate_preprocessed(
        train,
        train_processed,
        preprocessor,
        "TRAIN",
    )

    validate_preprocessed(
        validation,
        validation_processed,
        preprocessor,
        "VALIDATION",
    )

    validate_transform_consistency(
        validation,
        preprocessor,
    )

    # --------------------------------------------------------
    # Verify source datasets were not modified
    # --------------------------------------------------------

    assert file_sha256(
        train_path
    ) == train_hash

    assert file_sha256(
        validation_path
    ) == validation_hash

    print("Source dataset integrity: PASSED")

    # --------------------------------------------------------
    # Record provenance
    # --------------------------------------------------------

    preprocessor["source_files"] = {
        "train.parquet": train_hash,
        "validation.parquet": validation_hash,
        "split_manifest.json": file_sha256(
            SPLIT_MANIFEST
        ),
    }

    preprocessor["validation_rows"] = len(
        validation
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nSAVING PREPROCESSED DATASETS")
    print("=" * 70)

    save_parquet(
        train_processed,
        OUTPUT_DIR / "train.parquet",
    )

    save_parquet(
        validation_processed,
        OUTPUT_DIR / "validation.parquet",
    )

    manifest_path = (
        OUTPUT_DIR
        / "preprocessing_manifest.json"
    )

    save_json(
        preprocessor,
        manifest_path,
    )

    # Verify saved parameters reproduce results

    restored = load_json(
        manifest_path
    )

    pd.testing.assert_frame_equal(
        apply_preprocessor(
            validation,
            preprocessor,
        ),
        apply_preprocessor(
            validation,
            restored,
        ),
        check_exact=True,
    )

    print(
        "preprocessing_manifest.json: "
        "saved and verified"
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nSELECTED MODEL FEATURES")
    print("=" * 70)

    for index, column in enumerate(
        preprocessor["selected_features"],
        start=1,
    ):
        print(f"{index:3}. {column}")

    print("\nDATA-QUALITY EXCLUSIONS")
    print("=" * 70)

    if preprocessor["dropped_features"]:
        for column, reason in (
            preprocessor["dropped_features"].items()
        ):
            print(f"{column}: {reason}")
    else:
        print("None")

    print("\nFINAL SUMMARY")
    print("=" * 70)

    print(
        f"Training records: "
        f"{len(train_processed):,}"
    )

    print(
        f"Validation records: "
        f"{len(validation_processed):,}"
    )

    print(
        f"Selected features: "
        f"{preprocessor['selected_feature_count']}"
    )

    print("Missing feature values: 0")
    print("Preprocessing fitted on: TRAINING ONLY")
    print("Held-out test dataset: NOT ACCESSED")
    print("Original datasets: UNCHANGED")
    print(f"Output directory: {OUTPUT_DIR}")

    print(
        "\nFEATURE SELECTION AND PREPROCESSING: PASSED"
    )


if __name__ == "__main__":
    main()