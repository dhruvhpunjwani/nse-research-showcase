
import numpy as np
import pandas as pd


VOLATILITY_PERIODS = [5, 10, 20, 50, 100]
ATR_PERIODS = [7, 14, 21]
DOWNSIDE_PERIODS = [10, 20]

TRADING_SESSIONS_PER_YEAR = 252


def add_volatility_features(df):
    """Generate historical volatility and risk features."""

    df = df.copy()

    df = df.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    grouped = df.groupby("ticker", sort=False)

    # Annualized historical volatility

    for period in VOLATILITY_PERIODS:

        df[f"volatility_{period}d"] = (
            grouped["log_return_1d"].transform(
                lambda x: x.rolling(
                    window=period,
                    min_periods=period,
                ).std(ddof=1)
            )
            * np.sqrt(TRADING_SESSIONS_PER_YEAR)
        )

    # True range

    previous_close = grouped["close"].shift(1)

    ranges = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    )

    df["true_range"] = ranges.max(axis=1)

    # Average True Range
    # Simple rolling average convention

    for period in ATR_PERIODS:

        df[f"atr_{period}"] = (
            df.groupby("ticker", sort=False)[
                "true_range"
            ].transform(
                lambda x: x.rolling(
                    window=period,
                    min_periods=period,
                ).mean()
            )
        )

        df[f"atr_pct_{period}"] = (
            df[f"atr_{period}"] / df["close"]
        )

    # Downside volatility
    # Annualized downside deviation relative to zero

    negative_returns_squared = (
        df["log_return_1d"]
        .clip(upper=0)
        .pow(2)
    )

    for period in DOWNSIDE_PERIODS:

        downside_variance = (
            negative_returns_squared
            .groupby(df["ticker"], sort=False)
            .transform(
                lambda x: x.rolling(
                    window=period,
                    min_periods=period,
                ).mean()
            )
        )

        df[f"downside_volatility_{period}d"] = (
            np.sqrt(
                downside_variance
                * TRADING_SESSIONS_PER_YEAR
            )
        )

    return df


def validate_volatility_features(original, features):
    """Validate volatility calculations and temporal integrity."""

    feature_columns = [
        column
        for column in features.columns
        if column not in original.columns
    ]

    assert len(feature_columns) == 14
    assert len(original) == len(features)

    assert not features.duplicated(
        ["ticker", "trading_date"]
    ).any()

    values = features[feature_columns].to_numpy(
        dtype=float
    )

    assert not np.isinf(values).any()
    assert not (values < 0).any()

    for ticker, group in features.groupby("ticker"):

        group = group.sort_values("trading_date")

        returns = group["log_return_1d"]

        # Historical volatility validation

        for period in VOLATILITY_PERIODS:

            expected = (
                returns.rolling(period).std(ddof=1)
                * np.sqrt(TRADING_SESSIONS_PER_YEAR)
            )

            np.testing.assert_allclose(
                group[f"volatility_{period}d"],
                expected,
                equal_nan=True,
            )

        # True range validation

        previous_close = group["close"].shift(1)

        expected_range = np.maximum(
            group["high"] - group["low"],
            np.maximum(
                (group["high"] - previous_close).abs(),
                (group["low"] - previous_close).abs(),
            ),
        )

        expected_range = expected_range.fillna(
            group["high"] - group["low"]
        )

        np.testing.assert_allclose(
            group["true_range"],
            expected_range,
        )

        # ATR validation

        for period in ATR_PERIODS:

            expected_atr = (
                expected_range.rolling(period).mean()
            )

            np.testing.assert_allclose(
                group[f"atr_{period}"],
                expected_atr,
                equal_nan=True,
            )

            np.testing.assert_allclose(
                group[f"atr_pct_{period}"],
                expected_atr / group["close"],
                equal_nan=True,
            )

        # Downside volatility validation

        for period in DOWNSIDE_PERIODS:

            expected = np.sqrt(
                returns.clip(upper=0)
                .pow(2)
                .rolling(period)
                .mean()
                * TRADING_SESSIONS_PER_YEAR
            )

            np.testing.assert_allclose(
                group[f"downside_volatility_{period}d"],
                expected,
                equal_nan=True,
            )

    # Future truncation test

    dates = sorted(original["trading_date"].unique())
    cutoff = dates[len(dates) // 2]

    historical = original.loc[
        original["trading_date"] <= cutoff
    ].copy()

    recalculated = add_volatility_features(historical)

    expected = features.loc[
        features["trading_date"] <= cutoff
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        recalculated.reset_index(drop=True),
        expected,
    )

    return feature_columns


def main():

    from src.features.daily_features import (
        load_market_data,
        build_features,
    )

    original = build_features(load_market_data())

    features = add_volatility_features(original)

    feature_columns = validate_volatility_features(
        original,
        features,
    )

    print("\nVOLATILITY FEATURE ENGINEERING")
    print("=" * 65)

    print(f"Input records: {len(original):,}")
    print(f"Output records: {len(features):,}")
    print(f"Instruments: {features['ticker'].nunique()}")
    print(f"New features: {len(feature_columns)}")

    print("\nFEATURE COMPLETENESS")
    print("=" * 65)

    summary = pd.DataFrame({
        "feature": feature_columns,
        "missing": [
            features[c].isna().sum()
            for c in feature_columns
        ],
        "available": [
            features[c].notna().sum()
            for c in feature_columns
        ],
    })

    print(summary.to_string(index=False))

    print("\nLATEST VOLATILITY FEATURES")
    print("=" * 65)

    columns = [
        "ticker",
        "trading_date",
        "close",
        "volatility_5d",
        "volatility_20d",
        "volatility_100d",
        "atr_14",
        "atr_pct_14",
        "downside_volatility_20d",
    ]

    latest = features.groupby("ticker").tail(1)

    print(
        latest[columns]
        .round({
            c: 6
            for c in columns
            if pd.api.types.is_numeric_dtype(latest[c])
        })
        .to_string(index=False)
    )

    print("\nVALIDATION")
    print("=" * 65)

    print("Record count: PASSED")
    print("Feature count: PASSED")
    print("Duplicate validation: PASSED")
    print("Infinite value validation: PASSED")
    print("Non-negative values: PASSED")
    print("Historical volatility validation: PASSED")
    print("True range validation: PASSED")
    print("ATR validation: PASSED")
    print("Downside volatility validation: PASSED")
    print("Future truncation test: PASSED")

    print("\nExisting datasets: UNCHANGED")
    print("Volatility feature validation: PASSED")


if __name__ == "__main__":
    main()
