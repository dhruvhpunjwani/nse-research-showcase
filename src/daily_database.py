
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "database" / "market_data.duckdb"
)

DAILY_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consolidated"
    / "daily_market_data.parquet"
)


def initialize_daily_database():

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(DATABASE_PATH)

    if not DAILY_DATA_PATH.exists():
        raise FileNotFoundError(DAILY_DATA_PATH)

    parquet_path = DAILY_DATA_PATH.as_posix().replace(
        "'", "''"
    )

    con = duckdb.connect(str(DATABASE_PATH))

    try:

        con.execute("BEGIN TRANSACTION")

        con.execute(f"""
            CREATE OR REPLACE VIEW daily_market_data AS
            SELECT *
            FROM read_parquet('{parquet_path}')
        """)

        con.execute("""
            CREATE OR REPLACE VIEW daily_securities AS
            SELECT *
            FROM daily_market_data
            WHERE instrument_group = 'security'
        """)

        con.execute("""
            CREATE OR REPLACE VIEW daily_indices AS
            SELECT *
            FROM daily_market_data
            WHERE instrument_group = 'index'
        """)

        total_records = con.execute("""
            SELECT COUNT(*)
            FROM daily_market_data
        """).fetchone()[0]

        equity_records = con.execute("""
            SELECT COUNT(*)
            FROM daily_securities
        """).fetchone()[0]

        index_records = con.execute("""
            SELECT COUNT(*)
            FROM daily_indices
        """).fetchone()[0]

        duplicates = con.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT ticker, trading_date
                FROM daily_market_data
                GROUP BY ticker, trading_date
                HAVING COUNT(*) > 1
            )
        """).fetchone()[0]

        if total_records == 0:
            raise ValueError("Daily dataset is empty.")

        if equity_records == 0 or index_records == 0:
            raise ValueError("Missing instrument group.")

        if total_records != equity_records + index_records:
            raise ValueError("Record count mismatch.")

        if duplicates != 0:
            raise ValueError("Duplicate daily records.")

        existing_views = {
            row[0]
            for row in con.execute("""
                SELECT table_name
                FROM information_schema.views
                WHERE table_schema = 'main'
            """).fetchall()
        }

        required_views = {
            "intraday_market_data",
            "intraday_securities",
            "intraday_indices",
            "daily_market_data",
            "daily_securities",
            "daily_indices",
        }

        missing_views = required_views - existing_views

        if missing_views:
            raise ValueError(
                f"Missing database views: {missing_views}"
            )

        con.execute("COMMIT")

    except Exception:

        con.execute("ROLLBACK")
        raise

    finally:

        con.close()

    print("\nDAILY DATABASE INITIALIZATION")
    print("=" * 65)

    print(f"Database: {DATABASE_PATH}")
    print(f"Daily records: {total_records:,}")
    print(f"Equity records: {equity_records:,}")
    print(f"Index records: {index_records:,}")
    print(f"Duplicate records: {duplicates:,}")

    print("\nDaily database views created successfully.")
    print("Existing intraday views: PRESENT")
    print("Database initialization: PASSED")


def get_daily_summary():

    with duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    ) as con:

        return con.execute("""
            SELECT
                ticker,
                instrument_group,
                COUNT(*) AS records,
                MIN(trading_date) AS earliest_date,
                MAX(trading_date) AS latest_date,
                SUM(
                    CASE WHEN is_recovered
                    THEN 1 ELSE 0 END
                ) AS recovered_records
            FROM daily_market_data
            GROUP BY ticker, instrument_group
            ORDER BY instrument_group, ticker
        """).df()


def main():

    initialize_daily_database()

    print("\nDAILY MARKET DATA SUMMARY")
    print("=" * 65)

    print(
        get_daily_summary().to_string(index=False)
    )

    print("\nDaily database integration: PASSED")


if __name__ == "__main__":
    main()
