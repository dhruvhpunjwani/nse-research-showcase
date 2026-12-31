
from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "nse_bhavcopy"

BASE_URL = "https://nsearchives.nseindia.com/content/cm"

REQUIRED_COLUMNS = {
    "TradDt",
    "TckrSymb",
    "SctySrs",
    "OpnPric",
    "HghPric",
    "LwPric",
    "ClsPric",
    "TtlTradgVol",
}


def download_bhavcopy(
    trading_date: date,
    force: bool = False
) -> pd.DataFrame:

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    date_string = trading_date.strftime("%Y%m%d")

    filename = (
        f"BhavCopy_NSE_CM_0_0_0_"
        f"{date_string}_F_0000.csv.zip"
    )

    cache_path = CACHE_DIR / filename

    if cache_path.exists() and not force:
        print(f"Using cached NSE file: {date_string}")
        content = cache_path.read_bytes()

    else:
        url = f"{BASE_URL}/{filename}"

        print(f"Downloading NSE Bhavcopy: {date_string}")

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
            raise ValueError(
                "Expected exactly one CSV in NSE archive."
            )

        with archive.open(csv_files[0]) as file:
            df = pd.read_csv(file)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing NSE columns: {missing_columns}"
        )

    dates = pd.to_datetime(
        df["TradDt"], errors="raise"
    ).dt.date

    if df.empty or not dates.eq(trading_date).all():
        raise ValueError(
            "NSE file contains unexpected trading dates."
        )

    if not cache_path.exists() or force:
        temporary_path = cache_path.with_suffix(".tmp")
        temporary_path.write_bytes(content)
        temporary_path.replace(cache_path)

    return df


def get_equity_prices(
    trading_date: date,
    tickers: list[str] | None = None
) -> pd.DataFrame:

    df = download_bhavcopy(trading_date)

    df = df.loc[df["SctySrs"] == "EQ"].copy()

    if tickers is not None:
        tickers = [ticker.upper() for ticker in tickers]

        df = df.loc[
            df["TckrSymb"].isin(tickers)
        ].copy()

    df = df.rename(columns={
        "TradDt": "trading_date",
        "TckrSymb": "ticker",
        "OpnPric": "open",
        "HghPric": "high",
        "LwPric": "low",
        "ClsPric": "close",
        "TtlTradgVol": "volume",
    })

    columns = [
        "ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    df = df[columns].copy()

    df["trading_date"] = pd.to_datetime(
        df["trading_date"]
    ).dt.date

    df["instrument_group"] = "security"
    df["source"] = "nse_bhavcopy"
    df["price_basis"] = "as_traded"

    if df.duplicated(["ticker", "trading_date"]).any():
        raise ValueError("Duplicate NSE equity records.")

    return df.sort_values("ticker").reset_index(drop=True)


def main():

    tickers = [
        "BHARTIARTL",
        "HDFCBANK",
        "ICICIBANK",
        "INFY",
        "ITC",
        "LT",
        "POWERGRID",
        "RELIANCE",
        "SBIN",
        "TCS",
    ]

    df = get_equity_prices(
        date(2025, 3, 18),
        tickers
    )

    print("\nOFFICIAL NSE EQUITY DATA")
    print("=" * 70)
    print(df.to_string(index=False))

    print(f"\nRecords retrieved: {len(df)}")

    missing = set(tickers) - set(df["ticker"])

    if missing:
        raise ValueError(f"Missing equities: {missing}")

    print("NSE retrieval test: PASSED")


if __name__ == "__main__":
    main()
