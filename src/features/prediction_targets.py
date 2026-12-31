
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.trading_calendar import get_trading_sessions


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT / "data/processed/features"
)

INPUT_PATH = (
    FEATURE_DIR / "daily_features_full.parquet"
)

FEATURE_MANIFEST = (
    FEATURE_DIR / "feature_manifest.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data/processed/model_data"
)

TRAINING_PATH = (
    OUTPUT_DIR / "training_dataset.parquet"
)

INFERENCE_PATH = (
    OUTPUT_DIR / "latest_features.parquet"
)

TARGET_MANIFEST = (
    OUTPUT_DIR / "target_manifest.json"
)

KEY_COLUMNS = [
    "ticker",
    "trading_date",
]

PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
]

RETURN_TARGETS = [
    "target_open_return",
    "target_high_return",
    "target_low_return",
    "target_close_return",
]

PRICE_TARGETS = [
    "target_open",
    "target_high",
    "target_low",
    "target_close",
]

TARGET_COLUMNS = [
    "target_date",
    *PRICE_TARGETS,
    *RETURN_TARGETS,
    "target_direction",
]

SIDEWAYS_THRESHOLD = 0.0025

DIRECTION_MAPPING = {
    0: "Bearish",
    1: "Sideways",
    2: "Bullish",
}


# ============================================================
# LOAD FEATURE DATASET
# ============================================================

def load_features():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    if not FEATURE_MANIFEST.exists():
        raise FileNotFoundError(FEATURE_MANIFEST)

    df = pd.read_parquet(INPUT_PATH)

    with open(
        FEATURE_MANIFEST,
        encoding="utf-8",
    ) as file:

        manifest = json.load(file)

    feature_columns = manifest["feature_columns"]

    assert len(feature_columns) == (
        manifest["feature_count"]
    )

    assert len(feature_columns) == len(
        set(feature_columns)
    )

    missing_columns = (
        set(feature_columns) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    if set(feature_columns) & set(TARGET_COLUMNS):
        raise ValueError(
            "Target columns found in feature manifest."
        )

    df["trading_date"] = pd.to_datetime(
        df["trading_date"]
    ).astype("datetime64[ms]")

    df = df.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    assert not df.empty

    assert not df.duplicated(
        KEY_COLUMNS
    ).any()

    prices = df[PRICE_COLUMNS]

    assert np.isfinite(
        prices.to_numpy(dtype=float)
    ).all()

    assert (prices > 0).all().all()

    print(
        f"Historical records loaded: {len(df):,}"
    )

    print(
        f"Candidate features: {len(feature_columns)}"
    )

    return df, feature_columns


# ============================================================
# TRADING SESSION VALIDATION
# ============================================================

def validate_trading_sessions(df):

    start = df["trading_date"].min()
    end = df["trading_date"].max()

    sessions = get_trading_sessions(
        start.date(),
        end.date(),
    )

    expected = pd.DatetimeIndex(
        pd.to_datetime(sessions)
    ).astype("datetime64[ms]")

    for ticker, group in df.groupby("ticker"):

        observed = pd.DatetimeIndex(
            group["trading_date"]
        )

        missing = expected.difference(
            observed
        )

        unexpected = observed.difference(
            expected
        )

        if len(missing) or len(unexpected):

            raise ValueError(
                f"Session mismatch for {ticker}: "
                f"missing={list(missing)}, "
                f"unexpected={list(unexpected)}"
            )

    print("Trading session alignment: PASSED")

    return expected


# ============================================================
# DIRECTION CLASSIFICATION
# ============================================================

def classify_direction(returns):

    direction = pd.Series(
        pd.NA,
        index=returns.index,
        dtype="Int8",
    )

    direction.loc[
        returns < -SIDEWAYS_THRESHOLD
    ] = 0

    direction.loc[
        returns.between(
            -SIDEWAYS_THRESHOLD,
            SIDEWAYS_THRESHOLD,
            inclusive="both",
        )
    ] = 1

    direction.loc[
        returns > SIDEWAYS_THRESHOLD
    ] = 2

    return direction.rename("target_direction")


# ============================================================
# GENERATE PREDICTION TARGETS
# ============================================================

def add_prediction_targets(df):

    equities = df.loc[
        df["instrument_group"] == "security"
    ].copy()

    equities = equities.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    grouped = equities.groupby(
        "ticker",
        sort=False,
    )

    # Actual next trading session.

    equities["target_date"] = (
        grouped["trading_date"].shift(-1)
    )

    # Actual next-session OHLC prices.

    for column in PRICE_COLUMNS:

        equities[f"target_{column}"] = (
            grouped[column].shift(-1)
        )

    # Express each next-session price
    # relative to the present closing price.

    for column in PRICE_COLUMNS:

        equities[
            f"target_{column}_return"
        ] = (
            equities[f"target_{column}"]
            / equities["close"]
            - 1
        )

    # Classification target.

    equities["target_direction"] = (
        classify_direction(
            equities["target_close_return"]
        )
    )

    return equities


# ============================================================
# VALIDATE PREDICTION TARGETS
# ============================================================

def validate_targets(
    original,
    targets,
    sessions,
    feature_columns,
):

    print("\nTARGET VALIDATION")
    print("=" * 65)

    expected_equities = original.loc[
        original["instrument_group"]
        == "security"
    ].reset_index(drop=True)

    assert len(targets) == len(expected_equities)

    print("Equity record count: PASSED")

    assert not targets.duplicated(
        KEY_COLUMNS
    ).any()

    print("Duplicate validation: PASSED")

    # Every original feature must remain unchanged.

    pd.testing.assert_frame_equal(
        expected_equities[original.columns],
        targets[original.columns],
    )

    print("Existing feature integrity: PASSED")

    assert set(feature_columns).isdisjoint(
        TARGET_COLUMNS
    )

    print("Feature-target separation: PASSED")

    # Validate next-session date mapping.

    next_session_map = pd.Series(
        sessions[1:],
        index=sessions[:-1],
    )

    expected_target_dates = targets[
        "trading_date"
    ].map(next_session_map)

    pd.testing.assert_series_equal(
        targets["target_date"],
        expected_target_dates,
        check_names=False,
    )

    print("Next trading session alignment: PASSED")

    labeled = targets.loc[
        targets["target_date"].notna()
    ].copy()

    unlabeled = targets.loc[
        targets["target_date"].isna()
    ].copy()

    # The latest row of each ticker must be unlabeled.

    assert len(unlabeled) == (
        targets["ticker"].nunique()
    )

    expected_latest = targets.groupby(
        "ticker"
    ).tail(1)

    assert set(unlabeled.index) == set(
        expected_latest.index
    )

    assert unlabeled[
        TARGET_COLUMNS
    ].isna().all().all()

    print("Latest-session target isolation: PASSED")

    assert labeled[
        TARGET_COLUMNS
    ].notna().all().all()

    assert (
        labeled["target_date"]
        > labeled["trading_date"]
    ).all()

    print("Future target date validation: PASSED")

    # ---------------------------------
    # Independent source-price validation
    # ---------------------------------
    # Match each target against the original
    # ticker and next-session date.

    lookup = expected_equities.set_index(
        KEY_COLUMNS
    )

    target_keys = pd.MultiIndex.from_arrays(
        [
            labeled["ticker"],
            labeled["target_date"],
        ],
        names=KEY_COLUMNS,
    )

    for column in PRICE_COLUMNS:

        expected_prices = (
            lookup[column]
            .reindex(target_keys)
            .to_numpy(dtype=float)
        )

        np.testing.assert_allclose(
            labeled[f"target_{column}"],
            expected_prices,
            rtol=0,
            atol=0,
        )

        expected_returns = (
            expected_prices
            / labeled["close"].to_numpy()
            - 1
        )

        np.testing.assert_allclose(
            labeled[
                f"target_{column}_return"
            ],
            expected_returns,
        )

    print("Cross-ticker isolation: PASSED")
    print("Target price validation: PASSED")
    print("Target return validation: PASSED")

    # ---------------------------------
    # OHLC consistency
    # ---------------------------------

    assert (
        labeled["target_high"]
        >= labeled[
            [
                "target_open",
                "target_close",
                "target_low",
            ]
        ].max(axis=1)
    ).all()

    assert (
        labeled["target_low"]
        <= labeled[
            [
                "target_open",
                "target_close",
                "target_high",
            ]
        ].min(axis=1)
    ).all()

    print("Target OHLC integrity: PASSED")

    values = labeled[
        RETURN_TARGETS
    ].to_numpy(dtype=float)

    assert np.isfinite(values).all()

    assert (values > -1).all()

    print("Numerical target validation: PASSED")

    # ---------------------------------
    # Direction validation
    # ---------------------------------

    expected_direction = classify_direction(
        labeled["target_close_return"]
    )

    pd.testing.assert_series_equal(
        labeled["target_direction"],
        expected_direction,
    )

    assert labeled[
        "target_direction"
    ].isin([0, 1, 2]).all()

    print("Direction target validation: PASSED")

    # Verify classification boundary behavior.

    synthetic_returns = pd.Series([
        -0.01,
        -SIDEWAYS_THRESHOLD,
        0.0,
        SIDEWAYS_THRESHOLD,
        0.01,
        np.nan,
    ])

    synthetic_directions = classify_direction(
        synthetic_returns
    )

    assert synthetic_directions.iloc[
        :5
    ].tolist() == [
        0, 1, 1, 1, 2
    ]

    assert pd.isna(
        synthetic_directions.iloc[5]
    )

    print("Classification boundary tests: PASSED")

    return labeled, unlabeled


# ============================================================
# PREPARE MODEL DATASETS
# ============================================================

def prepare_model_datasets(
    labeled,
    unlabeled,
    feature_columns,
):

    # Use the manifest as an explicit feature
    # inventory. Do not automatically include
    # arbitrary numerical columns.

    input_columns = [
        "ticker",
        "trading_date",
        "close",
        *feature_columns,
    ]

    training = labeled[
        input_columns + TARGET_COLUMNS
    ].copy()

    inference = unlabeled[
        input_columns
    ].copy()

    training = training.sort_values(
        ["trading_date", "ticker"]
    ).reset_index(drop=True)

    inference = inference.sort_values(
        ["ticker"]
    ).reset_index(drop=True)

    training["target_direction"] = (
        training["target_direction"]
        .astype("int8")
    )

    assert set(TARGET_COLUMNS).isdisjoint(
        inference.columns
    )

    # Preserve historical indicator warm-up rows.
    # The model training stage will decide how
    # to handle unavailable feature values.

    complete_training_rows = (
        training[feature_columns]
        .notna()
        .all(axis=1)
        .sum()
    )

    assert inference[
        feature_columns
    ].notna().all().all()

    print("\nMODEL DATASET PREPARATION")
    print("=" * 65)

    print(
        f"Labeled historical rows: "
        f"{len(training):,}"
    )

    print(
        f"Fully populated historical rows: "
        f"{complete_training_rows:,}"
    )

    print(
        f"Latest inference rows: "
        f"{len(inference):,}"
    )

    print(
        f"Candidate model features: "
        f"{len(feature_columns)}"
    )

    print(
        f"Training dataset columns: "
        f"{len(training.columns)}"
    )

    print(
        f"Inference dataset columns: "
        f"{len(inference.columns)}"
    )

    print("Inference target isolation: PASSED")

    return training, inference


# ============================================================
# TARGET DISTRIBUTION
# ============================================================

def print_target_summary(training):

    print("\nTARGET RETURN DISTRIBUTION")
    print("=" * 65)

    summary = (
        training[RETURN_TARGETS]
        .describe()
        * 100
    )

    # The count statistic is a record count,
    # not a percentage.

    summary.loc["count"] = (
        training[RETURN_TARGETS].count()
    )

    print(
        summary.round(4).to_string()
    )

    print("\nDIRECTION CLASS DISTRIBUTION")
    print("=" * 65)

    counts = (
        training["target_direction"]
        .value_counts()
        .sort_index()
    )

    for direction, count in counts.items():

        label = DIRECTION_MAPPING[
            int(direction)
        ]

        percentage = (
            count / len(training) * 100
        )

        print(
            f"{label}: {count:,} "
            f"({percentage:.2f}%)"
        )

    print("\nLATEST LABELED OBSERVATIONS")
    print("=" * 65)

    latest = training.groupby(
        "ticker"
    ).tail(1)

    columns = [
        "ticker",
        "trading_date",
        "target_date",
        "close",
        "target_open",
        "target_high",
        "target_low",
        "target_close",
        "target_direction",
    ]

    print(
        latest[columns]
        .round({
            column: 4
            for column in columns
            if pd.api.types.is_numeric_dtype(
                latest[column]
            )
        })
        .to_string(index=False)
    )


# ============================================================
# STORAGE VALIDATION
# ============================================================

def normalize_storage_dates(df):

    df = df.copy()

    for column in [
        "trading_date",
        "target_date",
    ]:

        if column not in df.columns:
            continue

        before = pd.to_datetime(
            df[column]
        )

        after = before.astype(
            "datetime64[ms]"
        )

        np.testing.assert_array_equal(
            before.to_numpy(
                dtype="datetime64[ns]"
            ),
            after.to_numpy(
                dtype="datetime64[ns]"
            ),
        )

        df[column] = after

    return df


def save_parquet(df, path):

    storage = normalize_storage_dates(
        df
    )

    temporary_path = path.with_suffix(
        ".tmp.parquet"
    )

    storage.to_parquet(
        temporary_path,
        compression="zstd",
        engine="pyarrow",
        index=False,
    )

    reloaded = normalize_storage_dates(
        pd.read_parquet(temporary_path)
    )

    pd.testing.assert_frame_equal(
        storage,
        reloaded,
        check_exact=True,
        check_dtype=True,
    )

    temporary_path.replace(path)

    print(
        f"{path.name}: "
        f"saved and verified"
    )


# ============================================================
# SAVE OUTPUT DATASETS AND MANIFEST
# ============================================================

def save_model_data(
    training,
    inference,
    feature_columns,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_parquet(
        training,
        TRAINING_PATH,
    )

    save_parquet(
        inference,
        INFERENCE_PATH,
    )

    manifest = {
        "candidate_feature_count": len(
            feature_columns
        ),
        "candidate_features": feature_columns,
        "regression_targets": RETURN_TARGETS,
        "classification_target": "target_direction",
        "actual_price_columns": PRICE_TARGETS,
        "direction_mapping": DIRECTION_MAPPING,
        "sideways_threshold": SIDEWAYS_THRESHOLD,
        "forecast_horizon_sessions": 1,
        "prediction_cutoff": "after_session_close",
        "training_rows": len(training),
        "inference_rows": len(inference),
        "equity_count": int(
            training["ticker"].nunique()
        ),
        "latest_feature_date": str(
            inference["trading_date"]
            .max().date()
        ),
        "latest_target_date": str(
            training["target_date"]
            .max().date()
        ),
        "feature_selection_completed": False,
        "model_training_completed": False,
    }

    temporary_manifest = TARGET_MANIFEST.with_suffix(
        ".tmp"
    )

    temporary_manifest.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    temporary_manifest.replace(
        TARGET_MANIFEST
    )

    print(
        f"{TARGET_MANIFEST.name}: saved"
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nPREDICTION TARGET ENGINEERING")
    print("=" * 65)

    original, feature_columns = load_features()

    sessions = validate_trading_sessions(
        original
    )

    targets = add_prediction_targets(
        original
    )

    labeled, unlabeled = validate_targets(
        original,
        targets,
        sessions,
        feature_columns,
    )

    training, inference = prepare_model_datasets(
        labeled,
        unlabeled,
        feature_columns,
    )

    print_target_summary(
        training
    )

    print("\nSAVING MODEL DATASETS")
    print("=" * 65)

    save_model_data(
        training,
        inference,
        feature_columns,
    )

    print("\nOriginal feature dataset: UNCHANGED")
    print("PREDICTION TARGET ENGINEERING: PASSED")


if __name__ == "__main__":
    main()
