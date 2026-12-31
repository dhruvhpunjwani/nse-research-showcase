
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


# ============================================================
# CONFIGURATION
# ============================================================

MARKET_INDICES = {
    "NIFTY50": "nifty50",
    "BANKNIFTY": "banknifty",
}

RETURN_PERIODS = [1, 5, 10, 20]

ROLLING_PERIODS = [20, 60]

MARKET_FEATURES = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "volatility_20d",
    "price_to_sma_20",
    "rsi_14",
]


# ============================================================
# FEATURE COLUMN DEFINITIONS
# ============================================================

FEATURE_COLUMNS = []

for prefix in MARKET_INDICES.values():

    FEATURE_COLUMNS.extend([
        f"{prefix}_{column}"
        for column in MARKET_FEATURES
    ])

    FEATURE_COLUMNS.extend([
        f"excess_return_{prefix}_{period}d"
        for period in RETURN_PERIODS
    ])

    for period in ROLLING_PERIODS:

        FEATURE_COLUMNS.extend([
            f"correlation_{prefix}_{period}d",
            f"beta_{prefix}_{period}d",
        ])


# ============================================================
# MARKET CONTEXT FEATURES
# ============================================================

def add_market_context(df):
    """Add market context using same-session index data."""

    df = df.copy()

    df = df.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("Input feature dataset is empty.")

    if df.duplicated(
        ["ticker", "trading_date"]
    ).any():
        raise ValueError("Duplicate feature records.")

    existing = set(FEATURE_COLUMNS) & set(df.columns)

    if existing:
        raise ValueError(
            f"Market features already exist: {existing}"
        )

    for index_ticker, prefix in MARKET_INDICES.items():

        market = df.loc[
            (df["ticker"] == index_ticker)
            & (df["instrument_group"] == "index")
        ].copy()

        if market.empty:
            raise ValueError(
                f"Market index missing: {index_ticker}"
            )

        market = market[
            ["trading_date", *MARKET_FEATURES]
        ].copy()

        if market["trading_date"].duplicated().any():
            raise ValueError(
                f"Duplicate index dates: {index_ticker}"
            )

        market = market.set_index("trading_date")

        missing_dates = (
            set(df["trading_date"])
            - set(market.index)
        )

        if missing_dates:
            raise ValueError(
                f"Missing {index_ticker} sessions: "
                f"{sorted(missing_dates)}"
            )

        # Match market features using exact trading dates.
        # No forward filling or future observations.

        for column in MARKET_FEATURES:

            df[f"{prefix}_{column}"] = (
                df["trading_date"].map(
                    market[column]
                )
            )

        equity_mask = df[
            "instrument_group"
        ].eq("security")

        # ---------------------------------
        # Excess returns relative to market
        # ---------------------------------

        for period in RETURN_PERIODS:

            column = (
                f"excess_return_{prefix}_{period}d"
            )

            df[column] = (
                df[f"return_{period}d"]
                - df[f"{prefix}_return_{period}d"]
            ).where(equity_mask)

        # ---------------------------------
        # Rolling correlation and beta
        # ---------------------------------

        for period in ROLLING_PERIODS:

            correlation_column = (
                f"correlation_{prefix}_{period}d"
            )

            beta_column = (
                f"beta_{prefix}_{period}d"
            )

            df[correlation_column] = np.nan
            df[beta_column] = np.nan

            for ticker, group in df.loc[
                equity_mask
            ].groupby("ticker", sort=False):

                stock_returns = group["return_1d"]

                market_returns = group[
                    f"{prefix}_return_1d"
                ]

                correlation = (
                    stock_returns.rolling(
                        window=period,
                        min_periods=period,
                    ).corr(market_returns)
                )

                covariance = (
                    stock_returns.rolling(
                        window=period,
                        min_periods=period,
                    ).cov(market_returns)
                )

                market_variance = (
                    market_returns.rolling(
                        window=period,
                        min_periods=period,
                    ).var(ddof=1)
                )

                beta = (
                    covariance
                    / market_variance.replace(
                        0, np.nan
                    )
                )

                df.loc[
                    group.index,
                    correlation_column
                ] = correlation

                df.loc[
                    group.index,
                    beta_column
                ] = beta

    return df


# ============================================================
# VALIDATION
# ============================================================

def validate_market_context(original, features):

    new_columns = [
        column
        for column in features.columns
        if column not in original.columns
    ]

    assert len(FEATURE_COLUMNS) == 30
    assert len(new_columns) == 30

    assert set(new_columns) == set(
        FEATURE_COLUMNS
    )

    assert len(original) == len(features)

    print("Record count: PASSED")
    print("Feature count: PASSED")

    assert not features.duplicated(
        ["ticker", "trading_date"]
    ).any()

    print("Duplicate validation: PASSED")

    # Preserve all existing features.

    expected_original = original.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected_original,
        features[original.columns],
    )

    print("Existing feature integrity: PASSED")

    values = features[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    assert not np.isinf(values).any()

    print("Infinite value validation: PASSED")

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

    for index_ticker, prefix in MARKET_INDICES.items():

        market = original.loc[
            original["ticker"] == index_ticker
        ].set_index("trading_date")

        # Validate exact-date market alignment.

        for column in MARKET_FEATURES:

            expected = features[
                "trading_date"
            ].map(market[column])

            np.testing.assert_allclose(
                features[f"{prefix}_{column}"],
                expected,
                equal_nan=True,
            )

        # Validate relative returns.

        for period in RETURN_PERIODS:

            column = (
                f"excess_return_{prefix}_{period}d"
            )

            expected_excess = (
                equities[f"return_{period}d"]
                - equities[f"{prefix}_return_{period}d"]
            )

            np.testing.assert_allclose(
                equities[column],
                expected_excess,
                equal_nan=True,
            )

            assert indices[column].isna().all()

        # Validate rolling correlation and beta.

        for period in ROLLING_PERIODS:

            correlation_column = (
                f"correlation_{prefix}_{period}d"
            )

            beta_column = (
                f"beta_{prefix}_{period}d"
            )

            correlations = equities[
                correlation_column
            ].dropna()

            assert not correlations.empty

            assert correlations.between(
                -1 - 1e-8,
                1 + 1e-8,
            ).all()

            assert indices[
                correlation_column
            ].isna().all()

            assert indices[
                beta_column
            ].isna().all()

            for ticker, group in equities.groupby(
                "ticker"
            ):

                group = group.sort_values(
                    "trading_date"
                )

                stock = group["return_1d"]

                benchmark = group[
                    f"{prefix}_return_1d"
                ]

                expected_correlation = (
                    stock.rolling(period)
                    .corr(benchmark)
                )

                expected_beta = (
                    stock.rolling(period)
                    .cov(benchmark)
                    / benchmark.rolling(period)
                    .var(ddof=1)
                    .replace(0, np.nan)
                )

                np.testing.assert_allclose(
                    group[correlation_column],
                    expected_correlation,
                    equal_nan=True,
                )

                np.testing.assert_allclose(
                    group[beta_column],
                    expected_beta,
                    equal_nan=True,
                )

    print("Market date alignment: PASSED")
    print("Excess return validation: PASSED")
    print("Correlation range validation: PASSED")
    print("Rolling correlation validation: PASSED")
    print("Rolling beta validation: PASSED")
    print("Index-relative feature isolation: PASSED")

    # Validate latest equity observations.

    latest = equities.groupby("ticker").tail(1)

    assert latest[
        FEATURE_COLUMNS
    ].notna().all().all()

    print("Latest equity completeness: PASSED")

    # ---------------------------------
    # Future truncation tests
    # ---------------------------------

    dates = sorted(
        original["trading_date"].unique()
    )

    for fraction in [0.25, 0.50, 0.75]:

        cutoff = dates[
            int(len(dates) * fraction)
        ]

        historical = original.loc[
            original["trading_date"] <= cutoff
        ].copy()

        recalculated = add_market_context(
            historical
        )

        expected = features.loc[
            features["trading_date"] <= cutoff
        ].reset_index(drop=True)

        pd.testing.assert_frame_equal(
            recalculated,
            expected,
        )

    print("Future truncation test: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    raw = load_market_data()

    daily_features = build_features(raw)

    volatility_features = add_volatility_features(
        daily_features
    )

    technical_features = add_technical_indicators(
        volatility_features
    )

    original = add_volume_features(
        technical_features
    )

    features = add_market_context(
        original
    )

    equities = features.loc[
        features["instrument_group"]
        == "security"
    ]

    print("\nMARKET CONTEXT ENGINEERING")
    print("=" * 65)

    print(f"Input records: {len(original):,}")
    print(f"Output records: {len(features):,}")

    print(
        f"Instruments: "
        f"{features['ticker'].nunique()}"
    )

    print(
        f"Previous features: "
        f"{len(original.columns) - len(raw.columns)}"
    )

    print(
        f"New market features: "
        f"{len(FEATURE_COLUMNS)}"
    )

    print(
        f"Total engineered features: "
        f"{len(features.columns) - len(raw.columns)}"
    )

    # ---------------------------------
    # Feature completeness
    # ---------------------------------

    print("\nEQUITY FEATURE COMPLETENESS")
    print("=" * 65)

    summary = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "missing": [
            equities[column].isna().sum()
            for column in FEATURE_COLUMNS
        ],
        "available": [
            equities[column].notna().sum()
            for column in FEATURE_COLUMNS
        ],
    })

    print(summary.to_string(index=False))

    # ---------------------------------
    # Latest market context features
    # ---------------------------------

    print("\nLATEST MARKET CONTEXT FEATURES")
    print("=" * 65)

    columns = [
        "ticker",
        "trading_date",
        "return_1d",
        "nifty50_return_1d",
        "banknifty_return_1d",
        "excess_return_nifty50_5d",
        "correlation_nifty50_20d",
        "beta_nifty50_20d",
        "beta_banknifty_20d",
    ]

    latest = equities.groupby("ticker").tail(1)

    print(
        latest[columns]
        .round({
            column: 6
            for column in columns
            if pd.api.types.is_numeric_dtype(
                latest[column]
            )
        })
        .to_string(index=False)
    )

    # ---------------------------------
    # Validation
    # ---------------------------------

    print("\nVALIDATION")
    print("=" * 65)

    validate_market_context(
        original,
        features,
    )

    print("\nExisting datasets: UNCHANGED")
    print("Market context validation: PASSED")


if __name__ == "__main__":
    main()
