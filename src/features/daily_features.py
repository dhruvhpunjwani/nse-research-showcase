
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consolidated"
    / "daily_market_data.parquet"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
    / "daily_features.parquet"
)

RETURN_PERIODS = [1, 2, 3, 5, 10, 20]
LAG_PERIODS = [1, 2, 3, 5, 10]

SMA_PERIODS = [5, 10, 20, 50, 100, 200]
EMA_PERIODS = [5, 10, 12, 20, 26, 50]

CROSSOVER_PAIRS = [
    (5, 20),
    (10, 50),
    (20, 50),
    (50, 200),
]

MOMENTUM_PERIODS = [5, 10, 20]


# ============================================================
# DATA LOADING
# ============================================================

def load_market_data():
    """Load consolidated historical market data."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_parquet(INPUT_PATH)

    df["trading_date"] = pd.to_datetime(
        df["trading_date"]
    )

    df = df.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    if df.duplicated(
        ["ticker", "trading_date"]
    ).any():
        raise ValueError(
            "Duplicate market records detected."
        )

    prices = df[["open", "high", "low", "close"]]

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError(
            "Missing or non-finite prices detected."
        )

    if (prices <= 0).any().any():
        raise ValueError(
            "Invalid prices detected."
        )

    return df


# ============================================================
# HISTORICAL RETURN FEATURES
# ============================================================

def add_return_features(df):
    """Calculate historical price returns."""

    df = df.copy()

    grouped = df.groupby("ticker", sort=False)

    for period in RETURN_PERIODS:

        previous_close = grouped["close"].shift(period)

        df[f"return_{period}d"] = (
            df["close"] / previous_close - 1
        )

    df["log_return_1d"] = np.log(
        df["close"] / grouped["close"].shift(1)
    )

    return df


# ============================================================
# HISTORICAL LAG FEATURES
# ============================================================

def add_lag_features(df):
    """Create historical price and return lag features."""

    df = df.copy()

    grouped = df.groupby("ticker", sort=False)

    for lag in LAG_PERIODS:

        df[f"close_lag_{lag}"] = (
            grouped["close"].shift(lag)
        )

        df[f"return_lag_{lag}"] = (
            grouped["return_1d"].shift(lag)
        )

    return df


# ============================================================
# PRICE STRUCTURE FEATURES
# ============================================================

def add_price_structure_features(df):
    """Describe the current session's price movement."""

    df = df.copy()

    previous_close = (
        df.groupby("ticker")["close"].shift(1)
    )

    df["overnight_gap"] = (
        df["open"] / previous_close - 1
    )

    df["intraday_return"] = (
        df["close"] / df["open"] - 1
    )

    df["daily_range_pct"] = (
        (df["high"] - df["low"]) / df["close"]
    )

    df["candle_body_pct"] = (
        (df["close"] - df["open"]) / df["open"]
    )

    price_range = df["high"] - df["low"]

    df["close_position"] = (
        (df["close"] - df["low"])
        / price_range.replace(0, np.nan)
    )

    return df


# ============================================================
# MOVING AVERAGES AND MOMENTUM FEATURES
# ============================================================

def add_momentum_features(df):
    """Calculate moving averages and momentum features."""

    df = df.copy()

    grouped = df.groupby("ticker", sort=False)

    # --------------------------------------------------------
    # Simple moving averages
    # --------------------------------------------------------

    for period in SMA_PERIODS:

        df[f"sma_{period}"] = (
            grouped["close"].transform(
                lambda x: x.rolling(
                    window=period,
                    min_periods=period,
                ).mean()
            )
        )

        df[f"price_to_sma_{period}"] = (
            df["close"] / df[f"sma_{period}"] - 1
        )

    # --------------------------------------------------------
    # Exponential moving averages
    # --------------------------------------------------------

    for period in EMA_PERIODS:

        df[f"ema_{period}"] = (
            grouped["close"].transform(
                lambda x: x.ewm(
                    span=period,
                    adjust=False,
                    min_periods=period,
                ).mean()
            )
        )

        df[f"price_to_ema_{period}"] = (
            df["close"] / df[f"ema_{period}"] - 1
        )

    # --------------------------------------------------------
    # Moving average crossover ratios
    # --------------------------------------------------------

    for short, long in CROSSOVER_PAIRS:

        df[f"sma_ratio_{short}_{long}"] = (
            df[f"sma_{short}"]
            / df[f"sma_{long}"]
            - 1
        )

    # --------------------------------------------------------
    # Momentum acceleration
    # --------------------------------------------------------

    for period in MOMENTUM_PERIODS:

        previous_return = (
            df.groupby("ticker", sort=False)[
                f"return_{period}d"
            ].shift(period)
        )

        df[f"momentum_acceleration_{period}d"] = (
            df[f"return_{period}d"]
            - previous_return
        )

    return df


# ============================================================
# FEATURE ENGINEERING PIPELINE
# ============================================================

def build_features(df):
    """Run the complete feature engineering pipeline."""

    df = df.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    df = add_return_features(df)
    df = add_lag_features(df)
    df = add_price_structure_features(df)
    df = add_momentum_features(df)

    return df


# ============================================================
# FEATURE VALIDATION
# ============================================================

def validate_features(original, features):
    """Validate feature integrity and temporal consistency."""

    # --------------------------------------------------------
    # Record count and duplicate validation
    # --------------------------------------------------------

    assert len(original) == len(features), (
        "Record count changed."
    )

    assert not features.duplicated(
        ["ticker", "trading_date"]
    ).any(), "Duplicate feature records."

    feature_columns = [
        column
        for column in features.columns
        if column not in original.columns
    ]

    assert len(feature_columns) == 53, (
        f"Expected 53 features, found {len(feature_columns)}."
    )

    # --------------------------------------------------------
    # Infinite value validation
    # --------------------------------------------------------

    values = features[feature_columns].to_numpy(
        dtype=float
    )

    assert not np.isinf(values).any(), (
        "Infinite feature values detected."
    )

    # --------------------------------------------------------
    # Instrument-level mathematical validation
    # --------------------------------------------------------

    for ticker, group in features.groupby("ticker"):

        group = group.sort_values("trading_date")

        # Historical returns

        for period in RETURN_PERIODS:

            expected = (
                group["close"]
                / group["close"].shift(period)
                - 1
            )

            np.testing.assert_allclose(
                group[f"return_{period}d"],
                expected,
                equal_nan=True,
            )

            assert group[
                f"return_{period}d"
            ].iloc[:period].isna().all()

        # Historical lag features

        for lag in LAG_PERIODS:

            np.testing.assert_allclose(
                group[f"close_lag_{lag}"],
                group["close"].shift(lag),
                equal_nan=True,
            )

            np.testing.assert_allclose(
                group[f"return_lag_{lag}"],
                group["return_1d"].shift(lag),
                equal_nan=True,
            )

        # Simple moving averages

        for period in SMA_PERIODS:

            expected_sma = (
                group["close"]
                .rolling(
                    window=period,
                    min_periods=period,
                )
                .mean()
            )

            np.testing.assert_allclose(
                group[f"sma_{period}"],
                expected_sma,
                equal_nan=True,
            )

            assert group[
                f"sma_{period}"
            ].iloc[:period - 1].isna().all()

            expected_ratio = (
                group["close"] / expected_sma - 1
            )

            np.testing.assert_allclose(
                group[f"price_to_sma_{period}"],
                expected_ratio,
                equal_nan=True,
            )

        # Exponential moving averages

        for period in EMA_PERIODS:

            expected_ema = (
                group["close"]
                .ewm(
                    span=period,
                    adjust=False,
                    min_periods=period,
                )
                .mean()
            )

            np.testing.assert_allclose(
                group[f"ema_{period}"],
                expected_ema,
                equal_nan=True,
            )

            assert group[
                f"ema_{period}"
            ].iloc[:period - 1].isna().all()

            expected_ratio = (
                group["close"] / expected_ema - 1
            )

            np.testing.assert_allclose(
                group[f"price_to_ema_{period}"],
                expected_ratio,
                equal_nan=True,
            )

        # Moving average crossover ratios

        for short, long in CROSSOVER_PAIRS:

            expected_ratio = (
                group[f"sma_{short}"]
                / group[f"sma_{long}"]
                - 1
            )

            np.testing.assert_allclose(
                group[f"sma_ratio_{short}_{long}"],
                expected_ratio,
                equal_nan=True,
            )

        # Momentum acceleration

        for period in MOMENTUM_PERIODS:

            expected_momentum = (
                group[f"return_{period}d"]
                - group[f"return_{period}d"].shift(period)
            )

            np.testing.assert_allclose(
                group[f"momentum_acceleration_{period}d"],
                expected_momentum,
                equal_nan=True,
            )

    # --------------------------------------------------------
    # Future truncation test
    # --------------------------------------------------------
    # Removing future observations must not change
    # previously calculated historical features.

    dates = sorted(original["trading_date"].unique())

    cutoff = dates[len(dates) // 2]

    historical = original.loc[
        original["trading_date"] <= cutoff
    ].copy()

    historical_features = build_features(historical)

    full_history = features.loc[
        features["trading_date"] <= cutoff
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        historical_features.reset_index(drop=True),
        full_history,
    )

    return feature_columns


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nDAILY FEATURE ENGINEERING")
    print("=" * 65)

    original = load_market_data()

    features = build_features(original)

    feature_columns = validate_features(
        original,
        features,
    )

    print(f"Input records: {len(original):,}")
    print(f"Output records: {len(features):,}")
    print(f"Instruments: {features['ticker'].nunique()}")
    print(f"Generated features: {len(feature_columns)}")

    # --------------------------------------------------------
    # Feature completeness summary
    # --------------------------------------------------------

    print("\nFEATURE COMPLETENESS")
    print("=" * 65)

    summary = pd.DataFrame({
        "feature": feature_columns,
        "missing": [
            features[column].isna().sum()
            for column in feature_columns
        ],
        "available": [
            features[column].notna().sum()
            for column in feature_columns
        ],
    })

    print(summary.to_string(index=False))

    # --------------------------------------------------------
    # Latest price and return features
    # --------------------------------------------------------

    print("\nLATEST PRICE AND RETURN FEATURES")
    print("=" * 65)

    latest = (
        features.groupby("ticker")
        .tail(1)
    )

    display_columns = [
        "ticker",
        "trading_date",
        "close",
        "return_1d",
        "return_5d",
        "return_20d",
        "overnight_gap",
        "intraday_return",
        "daily_range_pct",
    ]

    print(
        latest[display_columns]
        .round({
            column: 6
            for column in display_columns
            if pd.api.types.is_numeric_dtype(
                latest[column]
            )
        })
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # Latest moving average and momentum features
    # --------------------------------------------------------

    print("\nLATEST MOVING AVERAGE AND MOMENTUM FEATURES")
    print("=" * 65)

    momentum_columns = [
        "ticker",
        "trading_date",
        "close",
        "sma_20",
        "sma_50",
        "sma_200",
        "ema_12",
        "ema_26",
        "price_to_sma_20",
        "sma_ratio_50_200",
        "momentum_acceleration_5d",
    ]

    print(
        latest[momentum_columns]
        .round({
            column: 6
            for column in momentum_columns
            if pd.api.types.is_numeric_dtype(
                latest[column]
            )
        })
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # Save feature dataset
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Validation summary
    # --------------------------------------------------------

    print("\nVALIDATION")
    print("=" * 65)

    print("Record count: PASSED")
    print("Feature count: PASSED")
    print("Duplicate validation: PASSED")
    print("Infinite value validation: PASSED")
    print("Historical return validation: PASSED")
    print("Lag feature validation: PASSED")
    print("Simple moving average validation: PASSED")
    print("Exponential moving average validation: PASSED")
    print("Moving average ratio validation: PASSED")
    print("Momentum acceleration validation: PASSED")
    print("Future truncation test: PASSED")

    print(f"\nSaved to: {OUTPUT_PATH}")
    print("Original dataset: UNCHANGED")
    print("Feature engineering validation: PASSED")


if __name__ == "__main__":
    main()
