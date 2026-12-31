
import numpy as np
import pandas as pd

from src.features.daily_features import (
    load_market_data,
    build_features,
)

from src.features.volatility_features import (
    add_volatility_features,
)


RSI_PERIODS = [7, 14, 21]

FEATURE_COLUMNS = [
    "rsi_7",
    "rsi_14",
    "rsi_21",
    "macd",
    "macd_signal",
    "macd_histogram",
    "bb_middle_20",
    "bb_upper_20",
    "bb_lower_20",
    "bb_width_20",
    "bb_position_20",
    "stochastic_k_14",
    "stochastic_d_3",
    "plus_di_14",
    "minus_di_14",
    "adx_14",
]


def safe_divide(numerator, denominator):
    return numerator / denominator.replace(0, np.nan)


def wilder_smoothing(series, period):
    """Wilder smoothing seeded with a simple average."""

    values = series.to_numpy(dtype=float)

    result = np.full(len(values), np.nan)

    count = 0
    total = 0.0
    previous = np.nan

    for i, value in enumerate(values):

        if not np.isfinite(value):
            count = 0
            total = 0.0
            previous = np.nan
            continue

        if count < period:

            total += value
            count += 1

            if count == period:
                previous = total / period
                result[i] = previous

        else:

            previous = (
                previous * (period - 1) + value
            ) / period

            result[i] = previous

    return pd.Series(result, index=series.index)


def calculate_rsi(close, period):

    change = close.diff()

    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)

    average_gain = wilder_smoothing(gains, period)
    average_loss = wilder_smoothing(losses, period)

    relative_strength = safe_divide(
        average_gain,
        average_loss,
    )

    rsi = 100 - (
        100 / (1 + relative_strength)
    )

    rsi = rsi.mask(
        (average_loss == 0)
        & (average_gain > 0),
        100.0,
    )

    rsi = rsi.mask(
        (average_gain == 0)
        & (average_loss > 0),
        0.0,
    )

    rsi = rsi.mask(
        (average_gain == 0)
        & (average_loss == 0),
        50.0,
    )

    return rsi


def calculate_indicators(group):

    group = group.copy()

    close = group["close"]
    high = group["high"]
    low = group["low"]

    # ---------------------------------
    # 1. Relative Strength Index
    # ---------------------------------

    for period in RSI_PERIODS:

        group[f"rsi_{period}"] = calculate_rsi(
            close,
            period,
        )

    # ---------------------------------
    # 2. MACD
    # ---------------------------------

    ema_12 = close.ewm(
        span=12,
        adjust=False,
        min_periods=12,
    ).mean()

    ema_26 = close.ewm(
        span=26,
        adjust=False,
        min_periods=26,
    ).mean()

    group["macd"] = ema_12 - ema_26

    group["macd_signal"] = (
        group["macd"]
        .ewm(
            span=9,
            adjust=False,
            min_periods=9,
        )
        .mean()
    )

    group["macd_histogram"] = (
        group["macd"]
        - group["macd_signal"]
    )

    # ---------------------------------
    # 3. Bollinger Bands
    # ---------------------------------

    middle = close.rolling(
        window=20,
        min_periods=20,
    ).mean()

    standard_deviation = close.rolling(
        window=20,
        min_periods=20,
    ).std(ddof=0)

    upper = middle + 2 * standard_deviation
    lower = middle - 2 * standard_deviation

    group["bb_middle_20"] = middle
    group["bb_upper_20"] = upper
    group["bb_lower_20"] = lower

    group["bb_width_20"] = safe_divide(
        upper - lower,
        middle,
    )

    group["bb_position_20"] = safe_divide(
        close - lower,
        upper - lower,
    )

    # ---------------------------------
    # 4. Stochastic oscillator
    # ---------------------------------

    highest_high = high.rolling(
        window=14,
        min_periods=14,
    ).max()

    lowest_low = low.rolling(
        window=14,
        min_periods=14,
    ).min()

    group["stochastic_k_14"] = (
        100 * safe_divide(
            close - lowest_low,
            highest_high - lowest_low,
        )
    )

    group["stochastic_d_3"] = (
        group["stochastic_k_14"]
        .rolling(
            window=3,
            min_periods=3,
        )
        .mean()
    )

    # ---------------------------------
    # 5. ADX and directional indicators
    # ---------------------------------

    upward_move = high.diff()
    downward_move = -low.diff()

    plus_dm = upward_move.where(
        (upward_move > downward_move)
        & (upward_move > 0),
        0.0,
    )

    minus_dm = downward_move.where(
        (downward_move > upward_move)
        & (downward_move > 0),
        0.0,
    )

    plus_dm = plus_dm.where(
        upward_move.notna()
    )

    minus_dm = minus_dm.where(
        downward_move.notna()
    )

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    true_range = true_range.where(
        previous_close.notna()
    )

    smoothed_range = wilder_smoothing(
        true_range,
        14,
    )

    smoothed_plus = wilder_smoothing(
        plus_dm,
        14,
    )

    smoothed_minus = wilder_smoothing(
        minus_dm,
        14,
    )

    plus_di = 100 * safe_divide(
        smoothed_plus,
        smoothed_range,
    )

    minus_di = 100 * safe_divide(
        smoothed_minus,
        smoothed_range,
    )

    plus_di = plus_di.mask(
        smoothed_range == 0,
        0.0,
    )

    minus_di = minus_di.mask(
        smoothed_range == 0,
        0.0,
    )

    group["plus_di_14"] = plus_di
    group["minus_di_14"] = minus_di

    dx = 100 * safe_divide(
        (plus_di - minus_di).abs(),
        plus_di + minus_di,
    )

    dx = dx.mask(
        (plus_di + minus_di) == 0,
        0.0,
    )

    group["adx_14"] = wilder_smoothing(
        dx,
        14,
    )

    return group


def add_technical_indicators(df):

    df = df.copy()

    df = df.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    groups = []

    for _, group in df.groupby(
        "ticker",
        sort=False,
    ):

        groups.append(
            calculate_indicators(group)
        )

    return pd.concat(
        groups,
        ignore_index=True,
    )


def validate_technical_indicators(
    original,
    features,
):

    new_columns = [
        column
        for column in features.columns
        if column not in original.columns
    ]

    assert len(new_columns) == 16

    assert set(new_columns) == set(
        FEATURE_COLUMNS
    )

    assert len(original) == len(features)

    assert not features.duplicated(
        ["ticker", "trading_date"]
    ).any()

    print("Record count: PASSED")
    print("Feature count: PASSED")
    print("Duplicate validation: PASSED")

    # Preserve all existing feature values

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

    # Bounded indicator validation

    bounded_columns = [
        "rsi_7",
        "rsi_14",
        "rsi_21",
        "stochastic_k_14",
        "stochastic_d_3",
        "plus_di_14",
        "minus_di_14",
        "adx_14",
    ]

    for column in bounded_columns:

        valid = features[column].dropna()

        assert not valid.empty, column

        assert valid.between(
            -1e-8,
            100 + 1e-8,
        ).all(), column

    print("Indicator range validation: PASSED")

    # RSI behavior on synthetic data

    increasing = pd.Series(
        np.arange(1, 101, dtype=float)
    )

    decreasing = pd.Series(
        np.arange(100, 0, -1, dtype=float)
    )

    constant = pd.Series(
        np.full(100, 50.0)
    )

    assert calculate_rsi(
        increasing, 14
    ).dropna().eq(100).all()

    assert calculate_rsi(
        decreasing, 14
    ).dropna().eq(0).all()

    assert calculate_rsi(
        constant, 14
    ).dropna().eq(50).all()

    print("RSI behavior validation: PASSED")

    # MACD histogram identity

    np.testing.assert_allclose(
        features["macd_histogram"],
        features["macd"]
        - features["macd_signal"],
        equal_nan=True,
    )

    print("MACD validation: PASSED")

    # Bollinger Band ordering

    valid_bands = features.dropna(
        subset=[
            "bb_upper_20",
            "bb_middle_20",
            "bb_lower_20",
        ]
    )

    assert (
        valid_bands["bb_upper_20"]
        >= valid_bands["bb_middle_20"]
    ).all()

    assert (
        valid_bands["bb_middle_20"]
        >= valid_bands["bb_lower_20"]
    ).all()

    assert (
        features["bb_width_20"].dropna() >= 0
    ).all()

    print("Bollinger Band validation: PASSED")

    # Validate rolling calculations per ticker

    for _, group in features.groupby("ticker"):

        expected_middle = (
            group["close"]
            .rolling(20)
            .mean()
        )

        np.testing.assert_allclose(
            group["bb_middle_20"],
            expected_middle,
            equal_nan=True,
        )

        expected_stochastic_d = (
            group["stochastic_k_14"]
            .rolling(3)
            .mean()
        )

        np.testing.assert_allclose(
            group["stochastic_d_3"],
            expected_stochastic_d,
            equal_nan=True,
        )

    print("Rolling indicator validation: PASSED")

    # ADX behavior on synthetic trending data

    synthetic = pd.DataFrame({
        "close": increasing,
        "high": increasing + 1,
        "low": increasing - 0.5,
    })

    synthetic_features = calculate_indicators(
        synthetic
    )

    np.testing.assert_allclose(
        synthetic_features["adx_14"].dropna(),
        100.0,
    )

    print("ADX behavior validation: PASSED")

    # Latest feature completeness

    latest = features.groupby("ticker").tail(1)

    assert latest[
        FEATURE_COLUMNS
    ].notna().all().all()

    print("Latest feature completeness: PASSED")

    # Future truncation test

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

        recalculated = add_technical_indicators(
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


def main():

    base_features = build_features(
        load_market_data()
    )

    original = add_volatility_features(
        base_features
    )

    features = add_technical_indicators(
        original
    )

    print("\nTECHNICAL INDICATOR ENGINEERING")
    print("=" * 65)

    print(f"Input records: {len(original):,}")
    print(f"Output records: {len(features):,}")

    print(
        f"Instruments: "
        f"{features['ticker'].nunique()}"
    )

    print(
        f"New features: {len(FEATURE_COLUMNS)}"
    )

    print("\nFEATURE COMPLETENESS")
    print("=" * 65)

    summary = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "missing": [
            features[c].isna().sum()
            for c in FEATURE_COLUMNS
        ],
        "available": [
            features[c].notna().sum()
            for c in FEATURE_COLUMNS
        ],
    })

    print(summary.to_string(index=False))

    print("\nLATEST TECHNICAL INDICATORS")
    print("=" * 65)

    columns = [
        "ticker",
        "trading_date",
        "close",
        "rsi_14",
        "macd",
        "macd_histogram",
        "bb_position_20",
        "stochastic_k_14",
        "adx_14",
    ]

    latest = features.groupby("ticker").tail(1)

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

    print("\nVALIDATION")
    print("=" * 65)

    validate_technical_indicators(
        original,
        features,
    )

    print("\nExisting datasets: UNCHANGED")
    print("Technical indicator validation: PASSED")


if __name__ == "__main__":
    main()
