
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

yf.config.debug.hide_exceptions = False


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "config" / "universe.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "daily"

IST = ZoneInfo("Asia/Kolkata")

HISTORY_YEARS = 5
OVERLAP_DAYS = 10
MAX_RETRIES = 3

PRICE_COLUMNS = [
    "open", "high", "low", "close", "adj_close"
]


def load_universe():
    """Load configured equities and market indices."""

    with open(CONFIG_PATH, encoding="utf-8-sig") as file:
        config = json.load(file)

    instruments = []

    for symbol in config["equities"]:
        instruments.append({
            "ticker": symbol,
            "provider_ticker": f"{symbol}.NS",
            "instrument_group": "security"
        })

    for symbol, provider_symbol in config["indices"].items():
        instruments.append({
            "ticker": symbol,
            "provider_ticker": provider_symbol,
            "instrument_group": "index"
        })

    return instruments


def get_cutoff_date():
    """Exclude today's candle before the evening cutoff."""

    now = datetime.now(IST)

    if now.hour < 18:
        return now.date() - timedelta(days=1)

    return now.date()


def download_history(provider_ticker, start_date, end_date):
    """Download historical prices with retry handling."""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.Ticker(provider_ticker).history(
                start=start_date.isoformat(),
                end=end_date.isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=True
            )

            return df

        except Exception as error:
            print(
                f"  Attempt {attempt}/{MAX_RETRIES} "
                f"failed: {error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 ** attempt)


def standardize_data(df, instrument):
    """Convert provider data into our internal schema."""

    df = df.copy()

    dates = pd.DatetimeIndex(df.index)

    if dates.tz is not None:
        dates = dates.tz_convert(IST)

    df["trading_date"] = dates.date

    df = df.reset_index(drop=True)

    df.columns = (
        df.columns.str.lower().str.replace(" ", "_")
    )

    df["ticker"] = instrument["ticker"]
    df["provider_ticker"] = instrument["provider_ticker"]
    df["instrument_group"] = instrument["instrument_group"]
    df["source"] = "yahoo_finance"

    columns = [
        "ticker",
        "provider_ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "dividends",
        "stock_splits",
        "instrument_group",
        "source"
    ]

    return df[columns]


def validate_data(df):
    """Validate daily market records."""

    if df.empty:
        raise ValueError("Empty historical dataset.")

    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    if df.duplicated(["ticker", "trading_date"]).any():
        raise ValueError("Duplicate daily records detected.")

    if not np.isfinite(df[PRICE_COLUMNS]).all().all():
        raise ValueError("Non-finite prices detected.")

    if (df[PRICE_COLUMNS] <= 0).any().any():
        raise ValueError("Non-positive prices detected.")

    invalid_high = (
        df["high"]
        < df[["open", "close", "low"]].max(axis=1) - 0.0001
    )

    invalid_low = (
        df["low"]
        > df[["open", "close", "high"]].min(axis=1) + 0.0001
    )

    if invalid_high.any() or invalid_low.any():
        raise ValueError("Invalid OHLC relationships.")

    if (df["volume"] < 0).any():
        raise ValueError("Negative volume detected.")


def update_instrument(instrument):
    """Download or incrementally update one instrument."""

    ticker = instrument["ticker"]

    output_path = OUTPUT_DIR / f"{ticker}.parquet"

    cutoff_date = get_cutoff_date()
    end_date = cutoff_date + timedelta(days=1)

    existing = None

    if output_path.exists():
        existing = pd.read_parquet(output_path)

        latest_date = pd.Timestamp(
            existing["trading_date"].max()
        ).date()

        start_date = latest_date - timedelta(
            days=OVERLAP_DAYS
        )

        print(f"\nUpdating: {ticker}")
        print(f"  Existing latest date: {latest_date}")

    else:
        start_date = (
            pd.Timestamp(cutoff_date)
            - pd.DateOffset(years=HISTORY_YEARS)
        ).date()

        print(f"\nInitial download: {ticker}")

    print(f"  Requested: {start_date} to {cutoff_date}")

    raw = download_history(
        instrument["provider_ticker"],
        start_date,
        end_date
    )

    if raw.empty:
        raise ValueError("Provider returned no data.")

    new_data = standardize_data(raw, instrument)

    new_data = new_data[
        new_data["trading_date"] <= cutoff_date
    ].copy()

    validate_data(new_data)

    # Refresh stored history when corporate actions are detected.
    if existing is not None:
        actions = new_data[
            (new_data["dividends"] != 0)
            | (new_data["stock_splits"] != 0)
        ]

        if not actions.empty:
            print("  Corporate action: refreshing history.")

            full_start = pd.Timestamp(
                existing["trading_date"].min()
            ).date()

            raw = download_history(
                instrument["provider_ticker"],
                full_start,
                end_date
            )

            new_data = standardize_data(raw, instrument)
            new_data = new_data[
                new_data["trading_date"] <= cutoff_date
            ].copy()

            validate_data(new_data)

            if not set(existing["trading_date"]).issubset(
                set(new_data["trading_date"])
            ):
                raise ValueError(
                    "Full refresh lost existing dates."
                )

            existing = None

    if existing is not None:
        combined = pd.concat(
            [existing, new_data],
            ignore_index=True
        )
    else:
        combined = new_data

    combined = (
        combined
        .drop_duplicates(
            subset=["ticker", "trading_date"],
            keep="last"
        )
        .sort_values("trading_date")
        .reset_index(drop=True)
    )

    validate_data(combined)

    # Write safely before replacing stored data.
    temp_path = output_path.with_suffix(".parquet.tmp")

    combined.to_parquet(
        temp_path,
        engine="pyarrow",
        compression="zstd",
        index=False
    )

    temp_path.replace(output_path)

    print(f"  Total records: {len(combined):,}")
    print(f"  Earliest: {combined['trading_date'].min()}")
    print(f"  Latest: {combined['trading_date'].max()}")
    print(f"  Saved: {output_path.name}")
    print("  Validation: PASSED")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    instruments = load_universe()

    successful = []
    failed = []

    print("=" * 55)
    print("NSE HISTORICAL DATA DOWNLOADER")
    print("=" * 55)
    print(f"Instruments: {len(instruments)}")
    print(f"History: {HISTORY_YEARS} years")
    print(f"Data cutoff: {get_cutoff_date()}")

    for instrument in instruments:
        try:
            update_instrument(instrument)
            successful.append(instrument["ticker"])

        except Exception as error:
            failed.append(instrument["ticker"])
            print(f"  FAILED: {error}")

        time.sleep(1)

    print("\n" + "=" * 55)
    print("DOWNLOAD SUMMARY")
    print("=" * 55)
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")

    if failed:
        print(f"Failed instruments: {', '.join(failed)}")
        raise SystemExit(1)

    print("All instruments updated successfully.")


if __name__ == "__main__":
    main()
