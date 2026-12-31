
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "database" / "market_data.duckdb"
)

INTRADAY_DIR = (
    PROJECT_ROOT / "data" / "processed" / "intraday"
)


def get_connection():
    """Connect to the local market database."""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = duckdb.connect(str(DATABASE_PATH))
    conn.execute("SET TimeZone = 'Asia/Kolkata'")

    return conn


def initialize_database():
    """Create views over the processed market data."""

    files = list(INTRADAY_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError("No intraday Parquet files found.")

    parquet_path = (
        INTRADAY_DIR / "*.parquet"
    ).as_posix().replace("'", "''")

    with get_connection() as conn:

        conn.execute(f"""
            CREATE OR REPLACE VIEW intraday_market_data AS
            SELECT *
            FROM read_parquet('{parquet_path}')
        """)

        conn.execute("""
            CREATE OR REPLACE VIEW intraday_securities AS
            SELECT *
            FROM intraday_market_data
            WHERE instrument_group = 'security'
        """)

        conn.execute("""
            CREATE OR REPLACE VIEW intraday_indices AS
            SELECT *
            FROM intraday_market_data
            WHERE instrument_group = 'index'
        """)

        print("Database initialized successfully.")
        print(f"Database location: {DATABASE_PATH}")

        summary = conn.execute("""
            SELECT
                instrument_group,
                COUNT(*) AS total_records,
                COUNT(DISTINCT ticker) AS unique_tickers,
                MIN(trading_date) AS earliest_date,
                MAX(trading_date) AS latest_date
            FROM intraday_market_data
            GROUP BY instrument_group
        """).df()

        print("\nMarket Data Summary:")
        print(summary.to_string(index=False))



def get_intraday_data(ticker: str):
    """Retrieve intraday data using a stock or provider ticker."""

    ticker = ticker.upper().strip()

    with get_connection() as conn:

        return conn.execute("""
            SELECT *
            FROM intraday_market_data
            WHERE UPPER(ticker) = ?
               OR UPPER(ticker) = ?
            ORDER BY timestamp
        """, [ticker, f"{ticker}.NSE"]).df()



if __name__ == "__main__":
    initialize_database()
