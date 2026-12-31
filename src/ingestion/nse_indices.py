
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "nse_indices"

DAILY_DIR = PROJECT_ROOT / "data" / "processed" / "daily"

RECOVERY_DIR = (
    PROJECT_ROOT / "data" / "processed" / "corrections"
)

BASE_URL = (
    "https://nsearchives.nseindia.com/content/indices"
)

INDEX_MAPPING = {
    "NIFTY 50": "NIFTY50",
    "NIFTY BANK": "BANKNIFTY",
}

REQUIRED_COLUMNS = {
    "Index Name",
    "Index Date",
    "Open Index Value",
    "High Index Value",
    "Low Index Value",
    "Closing Index Value",
    "Volume",
}


def download_index_report(
    trading_date: date,
    force: bool = False
) -> pd.DataFrame:

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    filename = (
        f"ind_close_all_"
        f"{trading_date.strftime('%d%m%Y')}.csv"
    )

    cache_path = CACHE_DIR / filename

    if cache_path.exists() and not force:

        print(f"Using cached NSE index report: {filename}")
        content = cache_path.read_bytes()

    else:

        print(f"Downloading NSE index report: {filename}")

        response = requests.get(
            f"{BASE_URL}/{filename}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30
        )

        response.raise_for_status()
        content = response.content

    df = pd.read_csv(BytesIO(content))

    df.columns = df.columns.str.strip()

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    dates = pd.to_datetime(
        df["Index Date"],
        format="%d-%m-%Y",
        errors="raise"
    ).dt.date

    if df.empty or not dates.eq(trading_date).all():
        raise ValueError("Unexpected index report dates.")

    if not cache_path.exists() or force:

        temporary_path = cache_path.with_suffix(".tmp")

        temporary_path.write_bytes(content)
        temporary_path.replace(cache_path)

    return df


def get_index_prices(
    trading_date: date
) -> pd.DataFrame:

    df = download_index_report(trading_date)

    df["Index Name"] = (
        df["Index Name"].str.strip().str.upper()
    )

    df = df.loc[
        df["Index Name"].isin(INDEX_MAPPING)
    ].copy()

    df["ticker"] = df["Index Name"].map(INDEX_MAPPING)

    df = df.rename(columns={
        "Open Index Value": "open",
        "High Index Value": "high",
        "Low Index Value": "low",
        "Closing Index Value": "close",
        "Volume": "official_volume",
    })

    df["trading_date"] = trading_date

    price_columns = ["open", "high", "low", "close"]

    for column in price_columns + ["official_volume"]:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    prices = df[price_columns].to_numpy(dtype=float)

    valid = (
        np.isfinite(prices).all(axis=1)
        & (prices > 0).all(axis=1)
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
        & (df["high"] >= df["low"])
    )

    if not valid.all():
        raise ValueError("Invalid index OHLC values.")

    if df.duplicated(["ticker", "trading_date"]).any():
        raise ValueError("Duplicate index records.")

    if set(df["ticker"]) != set(INDEX_MAPPING.values()):
        raise ValueError("Missing required indices.")

    # Official NSE volume is not directly comparable
    # with the Yahoo Finance index volume field.
    df["volume"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64"
    )

    df["instrument_group"] = "index"
    df["source"] = "nse_index_report"
    df["price_basis"] = "official_index_value"

    columns = [
        "ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "official_volume",
        "instrument_group",
        "source",
        "price_basis",
    ]

    return (
        df[columns]
        .sort_values("ticker")
        .reset_index(drop=True)
    )


def main():

    trading_date = date(2025, 2, 1)

    official = get_index_prices(trading_date)

    print("\nOFFICIAL NSE INDEX DATA")
    print("=" * 80)
    print(official.to_string(index=False))

    # Cross-check NIFTY50 against existing data.
    nifty = pd.read_parquet(
        DAILY_DIR / "NIFTY50.parquet"
    )

    dates = pd.to_datetime(
        nifty["trading_date"]
    ).dt.date

    existing = nifty.loc[dates == trading_date]

    if len(existing) != 1:
        raise ValueError("NIFTY50 reference unavailable.")

    reference = official.loc[
        official["ticker"] == "NIFTY50"
    ].iloc[0]

    for column in ["open", "high", "low", "close"]:

        if not np.isclose(
            existing.iloc[0][column],
            reference[column],
            atol=0.02,
            rtol=0
        ):
            raise ValueError(
                f"NIFTY50 cross-validation failed: {column}"
            )

    print("\nNIFTY50 cross-validation: PASSED")

    banknifty = pd.read_parquet(
        DAILY_DIR / "BANKNIFTY.parquet"
    )

    bank_dates = pd.to_datetime(
        banknifty["trading_date"]
    ).dt.date

    if bank_dates.eq(trading_date).any():
        raise ValueError(
            "BANKNIFTY record already exists. "
            "Review correction before proceeding."
        )

    correction = official.loc[
        official["ticker"] == "BANKNIFTY"
    ].copy()

    correction["recovery_reason"] = (
        "missing_special_trading_session"
    )

    RECOVERY_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        RECOVERY_DIR / "index_corrections.parquet"
    )

    temporary_path = output_path.with_suffix(".tmp")

    correction.to_parquet(
        temporary_path,
        index=False
    )

    temporary_path.replace(output_path)

    print("\nINDEX RECOVERY SUMMARY")
    print("=" * 80)
    print(correction.to_string(index=False))

    print(f"\nRecovered records: {len(correction)}")
    print(f"Saved to: {output_path}")
    print("Original datasets: UNCHANGED")
    print("Index recovery validation: PASSED")


if __name__ == "__main__":
    main()
