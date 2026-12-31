
from datetime import date, datetime
from typing import Optional

import duckdb
import pandas as pd

from src.daily_database import DATABASE_PATH
from src.trading_calendar import latest_prior_trading_session


def normalize_ticker(ticker: str) -> str:

    ticker = ticker.strip().upper()

    if ticker.endswith(".NS"):
        ticker = ticker[:-3]

    elif ticker.endswith(".NSE"):
        ticker = ticker[:-4]

    aliases = {
        "^NSEI": "NIFTY50",
        "NIFTY": "NIFTY50",
        "NIFTY 50": "NIFTY50",
        "^NSEBANK": "BANKNIFTY",
        "BANK NIFTY": "BANKNIFTY",
        "NIFTY BANK": "BANKNIFTY",
    }

    return aliases.get(ticker, ticker)


def normalize_date(value):

    if value is None:
        return None

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    return date.fromisoformat(value)


def get_available_instruments(
    instrument_group: Optional[str] = None,
) -> pd.DataFrame:

    query = """
        SELECT
            ticker,
            provider_ticker,
            instrument_group,
            COUNT(*) AS records,
            MIN(trading_date) AS earliest_date,
            MAX(trading_date) AS latest_date
        FROM daily_market_data
    """

    parameters = []

    if instrument_group is not None:

        if instrument_group not in ("security", "index"):
            raise ValueError("Invalid instrument group.")

        query += " WHERE instrument_group = ?"

        parameters.append(instrument_group)

    query += """
        GROUP BY
            ticker,
            provider_ticker,
            instrument_group
        ORDER BY instrument_group, ticker
    """

    with duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    ) as con:

        return con.execute(
            query, parameters
        ).df()


def get_daily_data(
    ticker=None,
    start_date=None,
    end_date=None,
    instrument_group=None,
) -> pd.DataFrame:

    conditions = []
    parameters = []

    start_date = normalize_date(start_date)
    end_date = normalize_date(end_date)

    if (
        start_date is not None
        and end_date is not None
        and start_date > end_date
    ):
        raise ValueError(
            "Start date cannot be after end date."
        )

    if ticker is not None:

        tickers = (
            [ticker]
            if isinstance(ticker, str)
            else list(ticker)
        )

        tickers = list(dict.fromkeys(
            normalize_ticker(item)
            for item in tickers
        ))

        if not tickers or not all(tickers):
            raise ValueError("Empty ticker selection.")

        placeholders = ", ".join(
            ["?"] * len(tickers)
        )

        conditions.append(
            f"ticker IN ({placeholders})"
        )

        parameters.extend(tickers)

    if start_date is not None:

        conditions.append("trading_date >= ?")
        parameters.append(start_date)

    if end_date is not None:

        conditions.append("trading_date <= ?")
        parameters.append(end_date)

    if instrument_group is not None:

        if instrument_group not in ("security", "index"):
            raise ValueError("Invalid instrument group.")

        conditions.append("instrument_group = ?")
        parameters.append(instrument_group)

    query = "SELECT * FROM daily_market_data"

    if conditions:

        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY ticker, trading_date"

    with duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    ) as con:

        df = con.execute(
            query, parameters
        ).df()

    df["trading_date"] = pd.to_datetime(
        df["trading_date"]
    )

    return df


def get_latest_daily_data(
    ticker=None,
) -> pd.DataFrame:

    df = get_daily_data(ticker=ticker)

    if df.empty:
        return df

    return (
        df.groupby("ticker", sort=False)
        .tail(1)
        .reset_index(drop=True)
    )


def get_data_freshness() -> pd.DataFrame:

    expected_date = pd.Timestamp(
        latest_prior_trading_session()
    ).date()

    summary = get_available_instruments()

    summary["latest_date"] = pd.to_datetime(
        summary["latest_date"]
    ).dt.date

    summary["expected_date"] = expected_date

    summary["is_up_to_date"] = (
        summary["latest_date"] >= expected_date
    )

    return summary[
        [
            "ticker",
            "instrument_group",
            "latest_date",
            "expected_date",
            "is_up_to_date",
        ]
    ]


def main():

    print("\nAVAILABLE INSTRUMENTS")
    print("=" * 70)

    instruments = get_available_instruments()

    print(instruments.to_string(index=False))

    print("\nSINGLE STOCK RETRIEVAL")
    print("=" * 70)

    powergrid = get_daily_data("POWERGRID")

    columns = [
        "ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    print(
        powergrid[columns]
        .tail(5)
        .to_string(index=False)
    )

    print(f"Records retrieved: {len(powergrid):,}")

    print("\nMULTIPLE STOCK RETRIEVAL")
    print("=" * 70)

    multiple = get_daily_data(
        ticker=["RELIANCE", "TCS", "HDFCBANK"],
        start_date="2026-12-01",
        end_date="2026-12-18",
    )

    print(
        multiple.groupby("ticker")
        .size()
        .to_string()
    )

    print("\nINDEX RETRIEVAL")
    print("=" * 70)

    indices = get_daily_data(
        ticker=["NIFTY", "BANK NIFTY"]
    )

    print(
        indices.groupby("ticker")
        .size()
        .to_string()
    )

    print("\nLATEST MARKET DATA")
    print("=" * 70)

    latest = get_latest_daily_data()

    print(
        latest[columns].to_string(index=False)
    )

    print("\nDATA FRESHNESS")
    print("=" * 70)

    freshness = get_data_freshness()

    print(freshness.to_string(index=False))

    print("\nRETRIEVAL VALIDATION")
    print("=" * 70)

    assert len(instruments) == 12

    assert len(powergrid) == 1236

    assert multiple["ticker"].nunique() == 3

    assert len(indices) == 2472

    assert len(latest) == 12

    assert get_daily_data("POWERGRID.NS").equals(
        powergrid
    )

    assert get_daily_data(
        "POWERGRID.NSE"
    ).equals(powergrid)

    assert get_daily_data(
        "INVALID_TEST_TICKER"
    ).empty

    assert not powergrid.duplicated(
        ["ticker", "trading_date"]
    ).any()

    print("Single stock retrieval: PASSED")
    print("Multiple stock retrieval: PASSED")
    print("Index retrieval: PASSED")
    print("Latest data retrieval: PASSED")
    print("Ticker normalization: PASSED")
    print("Unknown ticker handling: PASSED")
    print("Duplicate validation: PASSED")

    print("\nMarket data retrieval: PASSED")


if __name__ == "__main__":
    main()
