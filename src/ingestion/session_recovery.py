
from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from src.ingestion.nse_indices import get_index_prices


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = PROJECT_ROOT / "data/raw/nse_bhavcopy"
DAILY_DIR = PROJECT_ROOT / "data/processed/daily"
RECOVERY_DIR = PROJECT_ROOT / "data/processed/corrections"

PRICE_COLUMNS = ["open", "high", "low", "close"]

# Price and volume factors reconciled against
# January 19 and January 23, 2024.
ADJUSTMENT_FACTORS = {
    "BHARTIARTL": (1.0, 1.0),
    "HDFCBANK": (0.5, 2.0),
    "ICICIBANK": (1.0, 1.0),
    "INFY": (1.0, 1.0),
    "ITC": (0.962915, 1.038513),
    "LT": (1.0, 1.0),
    "POWERGRID": (1.0, 1.0),
    "RELIANCE": (0.5, 2.0),
    "SBIN": (1.0, 1.0),
    "TCS": (1.0, 1.0),
}


def download_legacy_bhavcopy(
    trading_date: date
) -> pd.DataFrame:

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    month = trading_date.strftime("%b").upper()
    year = trading_date.strftime("%Y")
    day = trading_date.strftime("%d")

    filename = f"cm{day}{month}{year}bhav.csv.zip"

    cache_path = CACHE_DIR / filename

    if cache_path.exists():

        print(f"Using cached legacy file: {filename}")
        content = cache_path.read_bytes()

    else:

        url = (
            "https://nsearchives.nseindia.com/"
            "content/historical/EQUITIES/"
            f"{year}/{month}/{filename}"
        )

        print(f"Downloading legacy Bhavcopy: {filename}")

        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30
        )

        response.raise_for_status()
        content = response.content

    with ZipFile(BytesIO(content)) as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError("Unexpected archive contents.")

        with archive.open(csv_files[0]) as file:
            df = pd.read_csv(file)

    df.columns = df.columns.str.strip()

    required = {
        "SYMBOL", "SERIES", "OPEN", "HIGH",
        "LOW", "CLOSE", "TOTTRDQTY", "TIMESTAMP"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    dates = pd.to_datetime(
        df["TIMESTAMP"],
        format="%d-%b-%Y",
        errors="raise"
    ).dt.date

    if df.empty or not dates.eq(trading_date).all():
        raise ValueError("Unexpected Bhavcopy dates.")

    if not cache_path.exists():

        temporary_path = cache_path.with_suffix(".tmp")
        temporary_path.write_bytes(content)
        temporary_path.replace(cache_path)

    return df


def recover_equities(
    trading_date: date
) -> pd.DataFrame:

    df = download_legacy_bhavcopy(trading_date)

    df = df.loc[
        df["SYMBOL"].isin(ADJUSTMENT_FACTORS)
        & df["SERIES"].eq("EQ")
    ].copy()

    df = df.rename(columns={
        "SYMBOL": "ticker",
        "OPEN": "open",
        "HIGH": "high",
        "LOW": "low",
        "CLOSE": "close",
        "TOTTRDQTY": "volume",
    })

    df = df[
        ["ticker", *PRICE_COLUMNS, "volume"]
    ].copy()

    if set(df["ticker"]) != set(ADJUSTMENT_FACTORS):
        raise ValueError("Missing required equities.")

    if df["ticker"].duplicated().any():
        raise ValueError("Duplicate equity records.")

    df["trading_date"] = trading_date

    df["price_factor"] = df["ticker"].map(
        lambda ticker: ADJUSTMENT_FACTORS[ticker][0]
    )

    df["volume_factor"] = df["ticker"].map(
        lambda ticker: ADJUSTMENT_FACTORS[ticker][1]
    )

    # Preserve original exchange values.
    for column in PRICE_COLUMNS:

        df[f"official_{column}"] = df[column]

        df[column] = (
            df[column].astype(float)
            * df["price_factor"]
        )

    df["official_volume"] = df["volume"]

    df["volume"] = (
        df["volume"] * df["volume_factor"]
    ).round().astype("Int64")

    df["instrument_group"] = "security"
    df["source"] = "nse_legacy_bhavcopy"

    df["price_basis"] = (
        "yahoo_compatible_corporate_action_adjusted"
    )

    return df


def recover_session(
    trading_date: date
) -> pd.DataFrame:

    equities = recover_equities(trading_date)

    indices = get_index_prices(trading_date)

    result = pd.concat(
        [equities, indices],
        ignore_index=True
    )

    result["recovery_reason"] = (
        "missing_special_trading_session"
    )

    expected = set(ADJUSTMENT_FACTORS) | {
        "NIFTY50", "BANKNIFTY"
    }

    if set(result["ticker"]) != expected:
        raise ValueError("Incomplete recovered session.")

    if result.duplicated(
        ["ticker", "trading_date"]
    ).any():
        raise ValueError("Duplicate recovered records.")

    prices = result[PRICE_COLUMNS].to_numpy(dtype=float)

    valid = (
        np.isfinite(prices).all(axis=1)
        & (prices > 0).all(axis=1)
        & (result["high"] >= result["open"])
        & (result["high"] >= result["close"])
        & (result["low"] <= result["open"])
        & (result["low"] <= result["close"])
        & (result["high"] >= result["low"])
    )

    if not valid.all():
        raise ValueError("Invalid recovered OHLC values.")

    equity_volume = result.loc[
        result["instrument_group"] == "security",
        "volume"
    ]

    if equity_volume.isna().any() or (equity_volume <= 0).any():
        raise ValueError("Invalid equity volume.")

    # Confirm the session is genuinely missing
    # from every original instrument file.
    for ticker in result["ticker"]:

        original = pd.read_parquet(
            DAILY_DIR / f"{ticker}.parquet"
        )

        dates = pd.to_datetime(
            original["trading_date"]
        ).dt.date

        if dates.eq(trading_date).any():
            raise ValueError(
                f"Session already exists for {ticker}."
            )

    return result.sort_values("ticker").reset_index(drop=True)


def main():

    trading_date = date(2024, 1, 20)

    recovered = recover_session(trading_date)

    RECOVERY_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        RECOVERY_DIR / "session_corrections.parquet"
    )

    temporary_path = output_path.with_suffix(".tmp")

    recovered.to_parquet(
        temporary_path,
        index=False
    )

    temporary_path.replace(output_path)

    columns = [
        "ticker", "trading_date",
        "open", "high", "low", "close",
        "volume", "source"
    ]

    print("\nSPECIAL SESSION RECOVERY")
    print("=" * 90)

    print(
        recovered[columns]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nRecovered records: {len(recovered)}")

    print("\nRecords by instrument group:")

    print(
        recovered["instrument_group"]
        .value_counts()
        .to_string()
    )

    print(f"\nSaved to: {output_path}")
    print("Original datasets: UNCHANGED")
    print("Session recovery validation: PASSED")


if __name__ == "__main__":
    main()
