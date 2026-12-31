
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.nse_bhavcopy import get_equity_prices


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DAILY_DIR = PROJECT_ROOT / "data" / "processed" / "daily"

RECOVERY_DIR = (
    PROJECT_ROOT / "data" / "processed" / "corrections"
)

PRICE_COLUMNS = ["open", "high", "low", "close"]

# Reconciliation factors established from neighbouring
# NSE sessions and reported corporate actions.
RECOVERY_CASES = {
    date(2025, 3, 18): {
        "BHARTIARTL": 1.0,
        "HDFCBANK": 0.5,
        "ICICIBANK": 1.0,
        "INFY": 1.0,
        "LT": 1.0,
        "POWERGRID": 1.0,
        "RELIANCE": 1.0,
        "SBIN": 1.0,
        "TCS": 1.0,
    }
}


def recover_equity_candles(
    trading_date: date,
    price_factors: dict[str, float]
) -> pd.DataFrame:

    tickers = list(price_factors)

    official = get_equity_prices(
        trading_date,
        tickers
    )

    if set(official["ticker"]) != set(tickers):
        raise ValueError("Missing official NSE records.")

    recovered = []

    for _, row in official.iterrows():

        ticker = row["ticker"]
        factor = price_factors[ticker]

        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(
                f"Invalid adjustment factor: {ticker}"
            )

        original = pd.read_parquet(
            DAILY_DIR / f"{ticker}.parquet"
        )

        original_dates = pd.to_datetime(
            original["trading_date"]
        ).dt.date

        affected = original.loc[
            original_dates == trading_date
        ]

        if len(affected) != 1:
            raise ValueError(
                f"Expected one original record: {ticker}"
            )

        old = affected.iloc[0]

        if not (
            old["volume"] == 0
            and old["open"] == old["high"]
            and old["high"] == old["low"]
            and old["low"] == old["close"]
        ):
            raise ValueError(
                f"Original candle is not a placeholder: {ticker}"
            )

        corrected = row.to_dict()

        for column in PRICE_COLUMNS:
            corrected[column] = float(row[column]) * factor

        corrected["volume"] = int(
            round(row["volume"] / factor)
        )

        corrected["price_factor"] = factor
        corrected["volume_factor"] = 1 / factor

        corrected["original_close"] = float(old["close"])
        corrected["original_volume"] = int(old["volume"])

        corrected["price_basis"] = (
            "yahoo_compatible_split_adjusted"
        )

        corrected["recovery_reason"] = (
            "zero_volume_placeholder"
        )

        recovered.append(corrected)

    result = pd.DataFrame(recovered)

    prices = result[PRICE_COLUMNS].to_numpy(dtype=float)

    valid = (
        np.isfinite(prices).all(axis=1)
        & (prices > 0).all(axis=1)
        & (result["high"] >= result["open"])
        & (result["high"] >= result["close"])
        & (result["low"] <= result["open"])
        & (result["low"] <= result["close"])
        & (result["high"] >= result["low"])
        & (result["volume"] > 0)
    )

    if not valid.all():
        raise ValueError("Recovered candle validation failed.")

    if result.duplicated(["ticker", "trading_date"]).any():
        raise ValueError("Duplicate recovered candles.")

    return result.sort_values("ticker").reset_index(drop=True)


def main():

    RECOVERY_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for trading_date, factors in RECOVERY_CASES.items():

        df = recover_equity_candles(
            trading_date,
            factors
        )

        results.append(df)

    corrections = pd.concat(
        results,
        ignore_index=True
    )

    if corrections.duplicated(
        ["ticker", "trading_date"]
    ).any():
        raise ValueError("Duplicate corrections.")

    output_path = RECOVERY_DIR / "equity_corrections.parquet"

    temporary_path = output_path.with_suffix(".tmp")

    corrections.to_parquet(
        temporary_path,
        index=False
    )

    temporary_path.replace(output_path)

    print("\nHISTORICAL DATA RECOVERY")
    print("=" * 80)

    columns = [
        "ticker",
        "trading_date",
        "original_close",
        "close",
        "volume",
        "price_factor",
    ]

    print(
        corrections[columns]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nRecovered records: {len(corrections)}")
    print(f"Saved to: {output_path}")
    print("Original datasets: UNCHANGED")
    print("Recovery validation: PASSED")


if __name__ == "__main__":
    main()
