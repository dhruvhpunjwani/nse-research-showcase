
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.features.daily_features import (
    load_market_data,
    build_features,
)

from src.features.volatility_features import (
    add_volatility_features,
)

from src.features.technical_indicators import (
    add_technical_indicators,
)

from src.features.volume_features import (
    add_volume_features,
)

from src.features.market_context import (
    add_market_context,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "daily_features_full.parquet"
)

MANIFEST_PATH = (
    OUTPUT_DIR / "feature_manifest.json"
)

KEY_COLUMNS = [
    "ticker",
    "trading_date",
]

CALENDAR_COLUMNS = [
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "days_since_previous_session",
    "is_calendar_month_end",
]

EXPECTED_FEATURE_COUNT = 139


# ============================================================
# CALENDAR FEATURES
# ============================================================

def add_calendar_features(df):
    """Generate calendar features known at session close."""

    df = df.copy()

    df = df.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    dates = pd.to_datetime(
        df["trading_date"]
    )

    weekday = dates.dt.dayofweek
    month = dates.dt.month - 1

    df["day_of_week_sin"] = np.sin(
        2 * np.pi * weekday / 7
    )

    df["day_of_week_cos"] = np.cos(
        2 * np.pi * weekday / 7
    )

    df["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    previous_session = dates.groupby(
        df["ticker"],
        sort=False,
    ).shift(1)

    df["days_since_previous_session"] = (
        dates - previous_session
    ).dt.days.astype(float)

    df["is_calendar_month_end"] = (
        dates.dt.is_month_end.astype(int)
    )

    return df


# ============================================================
# COMPLETE FEATURE PIPELINE
# ============================================================

def build_complete_features(raw):
    """Execute every feature engineering module."""

    df = raw.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    df = build_features(df)

    df = add_volatility_features(df)

    df = add_technical_indicators(df)

    df = add_volume_features(df)

    df = add_market_context(df)

    df = add_calendar_features(df)

    return df


# ============================================================
# FEATURE VALIDATION
# ============================================================

def validate_complete_features(raw, features):

    print("\nFINAL FEATURE VALIDATION")
    print("=" * 65)

    feature_columns = [
        column
        for column in features.columns
        if column not in raw.columns
    ]

    assert len(raw) == len(features), (
        "Record count changed."
    )

    print("Record count: PASSED")

    assert len(feature_columns) == (
        EXPECTED_FEATURE_COUNT
    ), (
        f"Expected {EXPECTED_FEATURE_COUNT} features, "
        f"found {len(feature_columns)}."
    )

    print("Feature count: PASSED")

    assert features.columns.is_unique

    assert not features.duplicated(
        KEY_COLUMNS
    ).any()

    print("Duplicate validation: PASSED")

    # Verify original market data integrity.

    expected_raw = raw.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected_raw,
        features[raw.columns],
    )

    print("Original data integrity: PASSED")

    # Verify that all engineered features
    # are numerical.

    for column in feature_columns:

        assert pd.api.types.is_numeric_dtype(
            features[column]
        ), column

    print("Numerical feature validation: PASSED")

    values = features[
        feature_columns
    ].to_numpy(dtype=float)

    assert not np.isinf(values).any()

    print("Infinite value validation: PASSED")

    # ---------------------------------
    # Calendar feature validation
    # ---------------------------------

    cyclical_columns = [
        "day_of_week_sin",
        "day_of_week_cos",
        "month_sin",
        "month_cos",
    ]

    for column in cyclical_columns:

        assert features[column].between(
            -1 - 1e-8,
            1 + 1e-8,
        ).all()

    np.testing.assert_allclose(
        features["day_of_week_sin"] ** 2
        + features["day_of_week_cos"] ** 2,
        1.0,
    )

    np.testing.assert_allclose(
        features["month_sin"] ** 2
        + features["month_cos"] ** 2,
        1.0,
    )

    assert features[
        "is_calendar_month_end"
    ].isin([0, 1]).all()

    expected_month_end = (
        features["trading_date"]
        .dt.is_month_end.astype(int)
    )

    np.testing.assert_array_equal(
        features["is_calendar_month_end"],
        expected_month_end,
    )

    for ticker, group in features.groupby(
        "ticker"
    ):

        expected_gap = (
            group["trading_date"]
            .diff()
            .dt.days
            .astype(float)
        )

        np.testing.assert_allclose(
            group["days_since_previous_session"],
            expected_gap,
            equal_nan=True,
        )

        assert (
            group["days_since_previous_session"]
            .dropna() > 0
        ).all()

    print("Calendar feature validation: PASSED")

    # ---------------------------------
    # Equity and index isolation
    # ---------------------------------

    equities = features.loc[
        features["instrument_group"]
        == "security"
    ]

    indices = features.loc[
        features["instrument_group"]
        == "index"
    ]

    assert not equities.empty
    assert not indices.empty

    from src.features.volume_features import (
        FEATURE_COLUMNS as VOLUME_COLUMNS,
    )

    assert indices[
        VOLUME_COLUMNS
    ].isna().all().all()

    print("Index volume isolation: PASSED")

    # ---------------------------------
    # Feature completeness
    # ---------------------------------

    for column in feature_columns:

        assert equities[column].notna().any(), (
            f"Entire equity feature is missing: {column}"
        )

    print("Equity feature availability: PASSED")

    latest_equities = (
        equities.groupby("ticker").tail(1)
    )

    missing_latest = latest_equities[
        feature_columns
    ].isna().sum()

    missing_latest = missing_latest.loc[
        missing_latest > 0
    ]

    assert missing_latest.empty, (
        f"Missing latest equity features:\n"
        f"{missing_latest}"
    )

    print("Latest equity completeness: PASSED")

    # ---------------------------------
    # Full pipeline future truncation
    # ---------------------------------

    dates = sorted(
        raw["trading_date"].unique()
    )

    for fraction in [0.25, 0.50, 0.75]:

        cutoff = dates[
            int(len(dates) * fraction)
        ]

        historical = raw.loc[
            raw["trading_date"] <= cutoff
        ].copy()

        recalculated = build_complete_features(
            historical
        )

        expected = features.loc[
            features["trading_date"] <= cutoff
        ].reset_index(drop=True)

        pd.testing.assert_frame_equal(
            recalculated.reset_index(drop=True),
            expected,
        )

        print(
            f"Full pipeline truncation "
            f"({fraction:.0%}): PASSED"
        )

    return feature_columns


# ============================================================
# FEATURE COMPLETENESS REPORT
# ============================================================

def print_feature_summary(
    raw,
    features,
    feature_columns,
):

    equities = features.loc[
        features["instrument_group"]
        == "security"
    ]

    indices = features.loc[
        features["instrument_group"]
        == "index"
    ]

    print("\nCOMPLETE FEATURE DATASET")
    print("=" * 65)

    print(f"Input records: {len(raw):,}")
    print(f"Output records: {len(features):,}")

    print(
        f"Instruments: "
        f"{features['ticker'].nunique()}"
    )

    print(f"Equity records: {len(equities):,}")
    print(f"Index records: {len(indices):,}")

    print(
        f"Original columns: {len(raw.columns)}"
    )

    print(
        f"Engineered features: "
        f"{len(feature_columns)}"
    )

    print(
        f"Total columns: {len(features.columns)}"
    )

    print(
        f"Earliest date: "
        f"{features['trading_date'].min().date()}"
    )

    print(
        f"Latest date: "
        f"{features['trading_date'].max().date()}"
    )

    summary = pd.DataFrame({
        "feature": feature_columns,
        "equity_missing": [
            equities[column].isna().sum()
            for column in feature_columns
        ],
        "equity_available": [
            equities[column].notna().sum()
            for column in feature_columns
        ],
    })

    print("\nFEATURE COMPLETENESS")
    print("=" * 65)

    print(summary.to_string(index=False))

    complete_equity_rows = (
        equities[feature_columns]
        .notna()
        .all(axis=1)
        .sum()
    )

    print(
        f"\nEquity rows with all features available: "
        f"{complete_equity_rows:,}"
    )


# ============================================================
# PARQUET DATETIME STANDARDIZATION
# ============================================================

def standardize_storage_types(df):
    """Normalize trading dates for Parquet compatibility."""

    df = df.copy()

    original_dates = pd.to_datetime(
        df["trading_date"]
    )

    normalized_dates = original_dates.astype(
        "datetime64[ms]"
    )

    # Ensure conversion does not change any
    # actual date or timestamp values.

    np.testing.assert_array_equal(
        original_dates.to_numpy(
            dtype="datetime64[ns]"
        ),
        normalized_dates.to_numpy(
            dtype="datetime64[ns]"
        ),
    )

    df["trading_date"] = normalized_dates

    return df


# ============================================================
# PERSIST DATASET AND FEATURE MANIFEST
# ============================================================

def save_features(
    features,
    feature_columns,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Normalize datetime precision before
    # writing the Parquet file.

    storage_features = standardize_storage_types(
        features
    )

    print("\nSTORAGE TYPE STANDARDIZATION")
    print("=" * 65)

    print(
        "Original trading_date type:",
        features["trading_date"].dtype,
    )

    print(
        "Storage trading_date type:",
        storage_features["trading_date"].dtype,
    )

    print("Trading date values: UNCHANGED")

    temporary_path = OUTPUT_PATH.with_suffix(
        ".tmp.parquet"
    )

    storage_features.to_parquet(
        temporary_path,
        engine="pyarrow",
        compression="zstd",
        index=False,
    )

    # Reload the saved file and normalize
    # datetime precision consistently.

    saved = pd.read_parquet(
        temporary_path
    )

    saved = standardize_storage_types(
        saved
    )

    # Retain strict validation rather than
    # disabling data type or value checks.

    pd.testing.assert_frame_equal(
        storage_features,
        saved,
        check_dtype=True,
        check_exact=True,
    )

    temporary_path.replace(
        OUTPUT_PATH
    )

    manifest = {
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "key_columns": KEY_COLUMNS,
        "prediction_cutoff": "after_session_close",
        "target_horizon": "next_trading_session",
        "records": len(features),
        "instruments": int(
            features["ticker"].nunique()
        ),
        "latest_trading_date": str(
            features["trading_date"].max().date()
        ),
        "trading_date_dtype": "datetime64[ms]",
        "targets_generated": False,
    }

    temporary_manifest = (
        MANIFEST_PATH.with_suffix(".tmp")
    )

    temporary_manifest.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    temporary_manifest.replace(
        MANIFEST_PATH
    )

    print("\nOUTPUT FILES")
    print("=" * 65)

    print(f"Feature dataset: {OUTPUT_PATH}")
    print(f"Feature manifest: {MANIFEST_PATH}")

    print(
        f"Dataset size: "
        f"{OUTPUT_PATH.stat().st_size / 1024**2:.2f} MB"
    )

    print("Datetime precision validation: PASSED")
    print("Parquet round-trip validation: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nCOMPLETE FEATURE ENGINEERING PIPELINE")
    print("=" * 65)

    raw = load_market_data()

    print("Market data loaded.")

    features = build_complete_features(raw)

    print("All feature modules executed.")

    feature_columns = validate_complete_features(
        raw,
        features,
    )

    print_feature_summary(
        raw,
        features,
        feature_columns,
    )

    save_features(
        features,
        feature_columns,
    )

    print("\nOriginal datasets: UNCHANGED")
    print("COMPLETE FEATURE PIPELINE: PASSED")


if __name__ == "__main__":
    main()
