
from pathlib import Path

import numpy as np
import pandas as pd

from src.trading_calendar import get_trading_sessions


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DAILY_DIR = PROJECT_ROOT / "data" / "processed" / "daily"

CORRECTIONS_DIR = (
    PROJECT_ROOT / "data" / "processed" / "corrections"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "consolidated"
)

OUTPUT_FILE = OUTPUT_DIR / "daily_market_data.parquet"

KEY_COLUMNS = ["ticker", "trading_date"]

PRICE_COLUMNS = ["open", "high", "low", "close"]

CORRECTION_FILES = [
    "equity_corrections.parquet",
    "index_corrections.parquet",
    "session_corrections.parquet",
]


def normalize_dates(df):
    df = df.copy()

    df["trading_date"] = pd.to_datetime(
        df["trading_date"], errors="raise"
    ).dt.date

    return df


def validate_unique_keys(df, name):

    if df[KEY_COLUMNS].isna().any().any():
        raise ValueError(f"Missing keys in {name}")

    duplicates = df.duplicated(
        subset=KEY_COLUMNS, keep=False
    )

    if duplicates.any():
        raise ValueError(
            f"Duplicate records in {name}:\n"
            f"{df.loc[duplicates, KEY_COLUMNS]}"
        )


def load_original_data():

    files = sorted(DAILY_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            "No historical daily files found."
        )

    df = pd.concat(
        [pd.read_parquet(path) for path in files],
        ignore_index=True,
    )

    df = normalize_dates(df)

    validate_unique_keys(df, "original data")

    df["is_recovered"] = False

    df["price_basis"] = np.where(
        df["instrument_group"].eq("index"),
        "yahoo_index_value",
        "yahoo_historical_price_basis",
    )

    df["volume_source"] = "yahoo_finance"

    df["adj_close_source"] = "yahoo_finance"

    return df


def load_corrections():

    frames = []

    for filename in CORRECTION_FILES:

        path = CORRECTIONS_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        frames.append(pd.read_parquet(path))

    df = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    df = normalize_dates(df)

    validate_unique_keys(df, "NSE corrections")

    df["is_recovered"] = True

    df["volume_source"] = df["source"].where(
        df["volume"].notna(),
        "unavailable",
    )

    return df


def merge_datasets(original, corrections):

    metadata = original[
        ["ticker", "provider_ticker", "instrument_group"]
    ].drop_duplicates()

    if metadata["ticker"].duplicated().any():
        raise ValueError("Inconsistent ticker metadata.")

    provider_map = metadata.set_index(
        "ticker"
    )["provider_ticker"]

    group_map = metadata.set_index(
        "ticker"
    )["instrument_group"]

    corrections = corrections.copy()

    corrections["provider_ticker"] = (
        corrections["ticker"].map(provider_map)
    )

    if corrections["provider_ticker"].isna().any():
        raise ValueError("Unknown correction ticker.")

    if not corrections["instrument_group"].eq(
        corrections["ticker"].map(group_map)
    ).all():
        raise ValueError("Instrument group mismatch.")

    original_keys = pd.MultiIndex.from_frame(
        original[KEY_COLUMNS]
    )

    correction_keys = pd.MultiIndex.from_frame(
        corrections[KEY_COLUMNS]
    )

    replacement_mask = original_keys.isin(
        correction_keys
    )

    replaced_count = int(replacement_mask.sum())

    added_count = len(corrections) - replaced_count

    # Preserve original metadata for existing dates.
    original_metadata = original.set_index(KEY_COLUMNS)

    for column in ["dividends", "stock_splits"]:

        corrections[column] = (
            original_metadata[column]
            .reindex(correction_keys)
            .to_numpy()
        )

    # Do not invent adjusted equity closing prices.
    corrections["adj_close"] = np.nan

    corrections["adj_close_source"] = "unavailable"

    # Index closing values require no dividend adjustment.
    index_mask = corrections["instrument_group"].eq(
        "index"
    )

    corrections.loc[index_mask, "adj_close"] = (
        corrections.loc[index_mask, "close"]
    )

    corrections.loc[
        index_mask, "adj_close_source"
    ] = corrections.loc[index_mask, "source"]

    remaining = original.loc[
        ~replacement_mask
    ].copy()

    combined = pd.concat(
        [remaining, corrections],
        ignore_index=True,
        sort=False,
    )

    print(f"Replaced records: {replaced_count:,}")
    print(f"Added records: {added_count:,}")

    return combined


def apply_trading_calendar(df):

    start_date = min(df["trading_date"])

    end_date = max(df["trading_date"])

    sessions = get_trading_sessions(
        start_date.isoformat(),
        end_date.isoformat(),
    )

    expected_dates = set(
        pd.to_datetime(list(sessions)).date
    )

    valid_mask = df["trading_date"].isin(
        expected_dates
    )

    removed = df.loc[~valid_mask].copy()

    print("\nNON-TRADING RECORDS")
    print("=" * 65)

    if removed.empty:

        print("None")

    else:

        print(
            removed[
                ["ticker", "trading_date", "close", "volume"]
            ].to_string(index=False)
        )

    print(f"\nRemoved records: {len(removed):,}")

    cleaned = df.loc[valid_mask].copy()

    return cleaned, expected_dates


def validate_dataset(df, expected_dates, expected_tickers):

    validate_unique_keys(df, "consolidated data")

    if df[PRICE_COLUMNS].isna().any().any():
        raise ValueError("Missing OHLC prices.")

    if not np.isfinite(
        df[PRICE_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite OHLC prices.")

    if (df[PRICE_COLUMNS] <= 0).any().any():
        raise ValueError("Non-positive OHLC prices.")

    invalid_high = df["high"] < df[
        ["open", "low", "close"]
    ].max(axis=1)

    invalid_low = df["low"] > df[
        ["open", "high", "close"]
    ].min(axis=1)

    if (invalid_high | invalid_low).any():
        raise ValueError("Invalid OHLC relationships.")

    if df["volume"].dropna().lt(0).any():
        raise ValueError("Negative volume detected.")

    equity_mask = df["instrument_group"].eq(
        "security"
    )

    invalid_equity_volume = (
        df.loc[equity_mask, "volume"].isna()
        | df.loc[equity_mask, "volume"].le(0)
    )

    if invalid_equity_volume.any():
        raise ValueError(
            "Missing or zero equity volume detected."
        )

    if set(df["ticker"]) != expected_tickers:
        raise ValueError("Unexpected instrument universe.")

    problems = []

    for ticker, group in df.groupby("ticker"):

        actual_dates = set(group["trading_date"])

        missing = expected_dates - actual_dates

        unexpected = actual_dates - expected_dates

        if missing or unexpected:

            problems.append(
                {
                    "ticker": ticker,
                    "missing": sorted(missing),
                    "unexpected": sorted(unexpected),
                }
            )

    if problems:
        raise ValueError(
            f"Trading session inconsistencies:\n{problems}"
        )

    expected_count = (
        len(expected_dates) * len(expected_tickers)
    )

    if len(df) != expected_count:
        raise ValueError(
            f"Expected {expected_count:,} records, "
            f"found {len(df):,}."
        )

    print("\nDATASET VALIDATION")
    print("=" * 65)

    print("Duplicate records: 0")
    print("Missing trading sessions: 0")
    print("Unexpected trading sessions: 0")
    print("OHLC validation: PASSED")
    print("Equity volume validation: PASSED")
    print(f"Expected records: {expected_count:,}")
    print(f"Actual records: {len(df):,}")


def main():

    print("\nHISTORICAL DATA CONSOLIDATION")
    print("=" * 65)

    original = load_original_data()

    corrections = load_corrections()

    print(f"Original records: {len(original):,}")
    print(f"Correction records: {len(corrections):,}")

    expected_tickers = set(original["ticker"])

    combined = merge_datasets(
        original,
        corrections,
    )

    cleaned, expected_dates = apply_trading_calendar(
        combined
    )

    cleaned["volume"] = cleaned["volume"].astype(
        "Int64"
    )

    cleaned["official_volume"] = cleaned[
        "official_volume"
    ].astype("Int64")

    cleaned = cleaned.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    validate_dataset(
        cleaned,
        expected_dates,
        expected_tickers,
    )

    summary = (
        cleaned.groupby("ticker")
        .agg(
            records=("trading_date", "size"),
            earliest=("trading_date", "min"),
            latest=("trading_date", "max"),
            recovered=("is_recovered", "sum"),
        )
        .reset_index()
    )

    print("\nCONSOLIDATED DATA SUMMARY")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nMISSING OPTIONAL FIELDS")
    print("=" * 65)

    for column in [
        "adj_close",
        "volume",
        "dividends",
        "stock_splits",
    ]:

        count = cleaned[column].isna().sum()

        print(f"{column}: {count:,}")

    print("\nRECORDS BY SOURCE")
    print("=" * 65)

    print(
        cleaned["source"]
        .value_counts()
        .to_string()
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = OUTPUT_FILE.with_suffix(
        ".tmp.parquet"
    )

    cleaned.to_parquet(
        temporary_file,
        index=False,
    )

    temporary_file.replace(OUTPUT_FILE)

    print(f"\nSaved to: {OUTPUT_FILE}")

    print("Original datasets: UNCHANGED")

    print("Consolidation validation: PASSED")


if __name__ == "__main__":
    main()
