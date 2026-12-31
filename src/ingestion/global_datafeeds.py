
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "global_datafeeds"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "intraday"

EXPECTED_COLUMNS = [
    "Ticker", "Date", "Time", "Open", "High",
    "Low", "Close", "Volume", "Open Interest"
]


def load_market_data(file_path: Path) -> pd.DataFrame:
    """Load and standardize a Global Datafeeds CSV file."""

    df = pd.read_csv(file_path)

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns in {file_path.name}")

    df.columns = df.columns.str.lower().str.replace(" ", "_")

    df["timestamp"] = pd.to_datetime(
        df["date"] + " " + df["time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="raise"
    ).dt.tz_localize("Asia/Kolkata")

    df["trading_date"] = df["timestamp"].dt.date

    df["instrument_group"] = (
        "index" if "INDICES" in file_path.name else "security"
    )

    df["source"] = "global_datafeeds"

    df = df.drop(columns=["date", "time"])

    return df.sort_values(
        ["ticker", "timestamp"]
    ).reset_index(drop=True)


def validate_market_data(df: pd.DataFrame) -> None:
    """Reject structurally invalid market data."""

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    if df.duplicated(["ticker", "timestamp"]).any():
        raise ValueError("Duplicate market records detected.")

    invalid_prices = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
        | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )

    if invalid_prices.any():
        raise ValueError("Invalid OHLC prices detected.")

    if (df["volume"] < 0).any():
        raise ValueError("Negative trading volume detected.")


def ingest_file(file_path: Path) -> None:
    """Validate and convert a CSV file into Parquet."""

    print(f"\nProcessing: {file_path.name}")

    df = load_market_data(file_path)
    validate_market_data(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{file_path.stem}.parquet"

    df.to_parquet(
        output_path,
        engine="pyarrow",
        compression="zstd",
        index=False
    )

    original_mb = file_path.stat().st_size / (1024 ** 2)
    compressed_mb = output_path.stat().st_size / (1024 ** 2)

    print(f"Records: {len(df):,}")
    print(f"Unique tickers: {df['ticker'].nunique():,}")
    print(f"Trading dates: {df['trading_date'].unique()}")
    print(f"Original size: {original_mb:.2f} MB")
    print(f"Parquet size: {compressed_mb:.2f} MB")
    print(f"Saved to: {output_path.name}")
    print("Validation: PASSED")


def main() -> None:
    files = sorted(RAW_DIR.glob("GFDLCM_*.csv"))

    if not files:
        print(f"No CSV files found in {RAW_DIR}")
        return

    print("Global Datafeeds Ingestion Engine")
    print("=" * 45)

    for file_path in files:
        ingest_file(file_path)

    print("\nAll files processed successfully.")


if __name__ == "__main__":
    main()
