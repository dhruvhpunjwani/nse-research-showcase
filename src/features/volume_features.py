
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


VOLUME_PERIODS = [5, 10, 20, 50]
CHANGE_PERIODS = [1, 5, 20]
ZSCORE_PERIODS = [20, 50]

FEATURE_COLUMNS = (
    [f"volume_ma_{p}" for p in VOLUME_PERIODS]
    + [f"relative_volume_{p}" for p in VOLUME_PERIODS]
    + [f"volume_change_{p}d" for p in CHANGE_PERIODS]
    + [f"volume_zscore_{p}" for p in ZSCORE_PERIODS]
    + [
        "obv",
        "obv_change_5d",
        "estimated_traded_value",
        "estimated_traded_value_ma_20",
        "amihud_illiquidity",
        "amihud_illiquidity_ma_20",
        "mfi_14",
    ]
)


def safe_divide(numerator, denominator):

    return numerator / denominator.replace(
        0, np.nan
    )


def calculate_volume_features(group):

    group = group.copy()

    volume = group["volume"].astype(float)
    close = group["close"].astype(float)
    high = group["high"].astype(float)
    low = group["low"].astype(float)

    # ---------------------------------
    # 1. Average and relative volume
    # ---------------------------------

    for period in VOLUME_PERIODS:

        average_volume = volume.rolling(
            window=period,
            min_periods=period,
        ).mean()

        group[f"volume_ma_{period}"] = (
            average_volume
        )

        # Compare today's volume against
        # previous completed sessions.

        previous_average = average_volume.shift(1)

        group[f"relative_volume_{period}"] = (
            safe_divide(
                volume,
                previous_average,
            )
        )

    # ---------------------------------
    # 2. Volume changes
    # ---------------------------------

    for period in CHANGE_PERIODS:

        group[f"volume_change_{period}d"] = (
            safe_divide(
                volume,
                volume.shift(period),
            ) - 1
        )

    # ---------------------------------
    # 3. Volume Z-scores
    # ---------------------------------

    for period in ZSCORE_PERIODS:

        historical_volume = volume.shift(1)

        rolling_mean = historical_volume.rolling(
            period,
            min_periods=period,
        ).mean()

        rolling_std = historical_volume.rolling(
            period,
            min_periods=period,
        ).std(ddof=0)

        group[f"volume_zscore_{period}"] = (
            safe_divide(
                volume - rolling_mean,
                rolling_std,
            )
        )

    # ---------------------------------
    # 4. On-balance volume
    # ---------------------------------

    direction = np.sign(
        close.diff()
    ).fillna(0)

    signed_volume = direction * volume

    group["obv"] = signed_volume.cumsum()

    group["obv_change_5d"] = (
        group["obv"].diff(5)
    )

    # ---------------------------------
    # 5. Estimated traded value
    # ---------------------------------

    traded_value = close * volume

    group["estimated_traded_value"] = (
        traded_value
    )

    group["estimated_traded_value_ma_20"] = (
        traded_value.rolling(
            20,
            min_periods=20,
        ).mean()
    )

    # ---------------------------------
    # 6. Amihud illiquidity proxy
    # ---------------------------------

    absolute_return = close.pct_change(
        fill_method=None
    ).abs()

    # Scale traded value to millions of INR.

    group["amihud_illiquidity"] = (
        safe_divide(
            absolute_return,
            traded_value / 1_000_000,
        )
    )

    group["amihud_illiquidity_ma_20"] = (
        group["amihud_illiquidity"]
        .rolling(
            20,
            min_periods=20,
        )
        .mean()
    )

    # ---------------------------------
    # 7. Money Flow Index
    # ---------------------------------

    typical_price = (
        high + low + close
    ) / 3

    raw_money_flow = typical_price * volume

    price_change = typical_price.diff()

    positive_flow = raw_money_flow.where(
        price_change > 0,
        0.0,
    )

    negative_flow = raw_money_flow.where(
        price_change < 0,
        0.0,
    )

    positive_flow = positive_flow.where(
        price_change.notna()
    )

    negative_flow = negative_flow.where(
        price_change.notna()
    )

    positive_sum = positive_flow.rolling(
        14,
        min_periods=14,
    ).sum()

    negative_sum = negative_flow.rolling(
        14,
        min_periods=14,
    ).sum()

    money_ratio = safe_divide(
        positive_sum,
        negative_sum,
    )

    mfi = 100 - (
        100 / (1 + money_ratio)
    )

    mfi = mfi.mask(
        (negative_sum == 0)
        & (positive_sum > 0),
        100.0,
    )

    mfi = mfi.mask(
        (positive_sum == 0)
        & (negative_sum > 0),
        0.0,
    )

    mfi = mfi.mask(
        (positive_sum == 0)
        & (negative_sum == 0),
        50.0,
    )

    group["mfi_14"] = mfi

    return group


def add_volume_features(df):

    df = df.copy()

    df = df.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    groups = []

    for _, group in df.groupby(
        "ticker",
        sort=False,
    ):

        group = group.copy()

        instrument_groups = (
            group["instrument_group"].unique()
        )

        assert len(instrument_groups) == 1

        if instrument_groups[0] == "security":

            assert group["volume"].notna().all()
            assert (group["volume"] > 0).all()

            group = calculate_volume_features(
                group
            )

        elif instrument_groups[0] == "index":

            # Index volume definitions differ
            # across providers.

            for column in FEATURE_COLUMNS:

                group[column] = np.nan

        else:

            raise ValueError(
                f"Unknown instrument group: "
                f"{instrument_groups[0]}"
            )

        groups.append(group)

    return pd.concat(
        groups,
        ignore_index=True,
    )


def validate_volume_features(
    original,
    features,
):

    new_columns = [
        column
        for column in features.columns
        if column not in original.columns
    ]

    assert len(new_columns) == 20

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

    # Preserve existing features.

    expected_original = original.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected_original,
        features[original.columns],
    )

    print("Existing feature integrity: PASSED")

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

    assert indices[
        FEATURE_COLUMNS
    ].isna().all().all()

    print("Index volume isolation: PASSED")

    values = features[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    assert not np.isinf(values).any()

    print("Infinite value validation: PASSED")

    # Validate non-negative features.

    non_negative_columns = (
        [f"volume_ma_{p}" for p in VOLUME_PERIODS]
        + [
            f"relative_volume_{p}"
            for p in VOLUME_PERIODS
        ]
        + [
            "estimated_traded_value",
            "estimated_traded_value_ma_20",
            "amihud_illiquidity",
            "amihud_illiquidity_ma_20",
        ]
    )

    for column in non_negative_columns:

        valid = equities[column].dropna()

        assert not valid.empty, column
        assert (valid >= 0).all(), column

    print("Non-negative feature validation: PASSED")

    # Validate MFI bounds.

    mfi = equities["mfi_14"].dropna()

    assert not mfi.empty

    assert mfi.between(
        -1e-8,
        100 + 1e-8,
    ).all()

    print("MFI range validation: PASSED")

    # Validate calculations independently
    # for each equity.

    for ticker, group in equities.groupby(
        "ticker"
    ):

        volume = group["volume"].astype(float)
        close = group["close"].astype(float)

        for period in VOLUME_PERIODS:

            expected_average = (
                volume.rolling(period).mean()
            )

            np.testing.assert_allclose(
                group[f"volume_ma_{period}"],
                expected_average,
                equal_nan=True,
            )

            expected_relative = (
                volume
                / expected_average.shift(1)
            )

            np.testing.assert_allclose(
                group[f"relative_volume_{period}"],
                expected_relative,
                equal_nan=True,
            )

        for period in CHANGE_PERIODS:

            expected_change = volume.pct_change(
                periods=period,
                fill_method=None,
            )

            np.testing.assert_allclose(
                group[f"volume_change_{period}d"],
                expected_change,
                equal_nan=True,
            )

        for period in ZSCORE_PERIODS:

            previous_volume = volume.shift(1)

            expected_mean = (
                previous_volume.rolling(period)
                .mean()
            )

            expected_std = (
                previous_volume.rolling(period)
                .std(ddof=0)
                .replace(0, np.nan)
            )

            expected_zscore = (
                volume - expected_mean
            ) / expected_std

            np.testing.assert_allclose(
                group[f"volume_zscore_{period}"],
                expected_zscore,
                equal_nan=True,
            )

        expected_obv_change = (
            np.sign(close.diff()) * volume
        )

        np.testing.assert_allclose(
            group["obv"].diff().iloc[1:],
            expected_obv_change.iloc[1:],
        )

        np.testing.assert_allclose(
            group["obv_change_5d"],
            group["obv"].diff(5),
            equal_nan=True,
        )

        expected_value = close * volume

        np.testing.assert_allclose(
            group["estimated_traded_value"],
            expected_value,
        )

        np.testing.assert_allclose(
            group["estimated_traded_value_ma_20"],
            expected_value.rolling(20).mean(),
            equal_nan=True,
        )

        expected_illiquidity = (
            close.pct_change(
                fill_method=None
            ).abs()
            / (expected_value / 1_000_000)
        )

        np.testing.assert_allclose(
            group["amihud_illiquidity"],
            expected_illiquidity,
            equal_nan=True,
        )

        np.testing.assert_allclose(
            group["amihud_illiquidity_ma_20"],
            expected_illiquidity.rolling(20).mean(),
            equal_nan=True,
        )

    print("Moving volume validation: PASSED")
    print("Relative volume validation: PASSED")
    print("Volume change validation: PASSED")
    print("Volume Z-score validation: PASSED")
    print("OBV validation: PASSED")
    print("Traded value validation: PASSED")
    print("Illiquidity validation: PASSED")

    # Synthetic behavior tests.

    for direction, expected_mfi in [
        (1, 100.0),
        (-1, 0.0),
        (0, 50.0),
    ]:

        prices = (
            200.0
            + direction * np.arange(100)
        )

        synthetic = pd.DataFrame({
            "close": prices,
            "high": prices + 1,
            "low": prices - 1,
            "volume": np.full(100, 1000.0),
        })

        calculated = calculate_volume_features(
            synthetic
        )

        np.testing.assert_allclose(
            calculated["mfi_14"].dropna(),
            expected_mfi,
        )

        np.testing.assert_allclose(
            calculated["obv"].diff().dropna(),
            direction * 1000.0,
        )

        np.testing.assert_allclose(
            calculated[
                "relative_volume_20"
            ].dropna(),
            1.0,
        )

    print("Synthetic behavior validation: PASSED")

    # Latest equity feature completeness.

    latest = equities.groupby(
        "ticker"
    ).tail(1)

    assert latest[
        FEATURE_COLUMNS
    ].notna().all().all()

    print("Latest equity completeness: PASSED")

    # Future truncation tests.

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

        recalculated = add_volume_features(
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

    volatility_features = add_volatility_features(
        base_features
    )

    original = add_technical_indicators(
        volatility_features
    )

    features = add_volume_features(
        original
    )

    equities = features.loc[
        features["instrument_group"]
        == "security"
    ]

    indices = features.loc[
        features["instrument_group"]
        == "index"
    ]

    print("\nVOLUME AND LIQUIDITY ENGINEERING")
    print("=" * 65)

    print(f"Input records: {len(original):,}")
    print(f"Output records: {len(features):,}")

    print(
        f"Equity records: {len(equities):,}"
    )

    print(
        f"Index records: {len(indices):,}"
    )

    print(
        f"New features: {len(FEATURE_COLUMNS)}"
    )

    print("\nEQUITY FEATURE COMPLETENESS")
    print("=" * 65)

    summary = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "missing": [
            equities[c].isna().sum()
            for c in FEATURE_COLUMNS
        ],
        "available": [
            equities[c].notna().sum()
            for c in FEATURE_COLUMNS
        ],
    })

    print(summary.to_string(index=False))

    print("\nLATEST EQUITY VOLUME FEATURES")
    print("=" * 65)

    columns = [
        "ticker",
        "trading_date",
        "volume",
        "relative_volume_20",
        "volume_zscore_20",
        "obv_change_5d",
        "amihud_illiquidity",
        "mfi_14",
    ]

    latest = equities.groupby(
        "ticker"
    ).tail(1)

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

    validate_volume_features(
        original,
        features,
    )

    print("\nExisting datasets: UNCHANGED")
    print("Volume feature validation: PASSED")


if __name__ == "__main__":
    main()
