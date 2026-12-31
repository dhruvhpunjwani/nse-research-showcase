from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingestion import watchlist_catalogue as catalogue_module


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = catalogue_module.PROJECT_ROOT

DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "watchlists"
    / "watchlists.sqlite3"
)

CATALOGUE_DIR = catalogue_module.OUTPUT_DIR

SCHEMA_VERSION = 1


# ============================================================
# Utilities
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def heading(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def normalize_symbol(symbol):

    normalized = symbol.strip().upper()

    require(
        bool(normalized),
        "Stock symbol cannot be empty.",
    )

    return normalized


# ============================================================
# Current catalogue validation
# ============================================================

def load_current_catalogue():

    source_hashes = (
        catalogue_module.capture_source_hashes()
    )

    identity = {

        "schema_version": (
            catalogue_module.SCHEMA_VERSION
        ),

        "source_hashes": source_hashes,

    }

    identity_bytes = json.dumps(
        identity,
        sort_keys=True,
    ).encode("utf-8")

    version_id = hashlib.sha256(
        identity_bytes
    ).hexdigest()[:16]

    directory = (
        CATALOGUE_DIR
        / version_id
    )

    require(
        directory.is_dir(),
        "Current catalogue version is unavailable. "
        "Run python -m src.ingestion.watchlist_catalogue",
    )

    manifest = catalogue_module.load_json(
        directory
        / "catalogue_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Catalogue source identity mismatch.",
    )

    csv_path = (
        directory
        / "watchlist_catalogue.csv"
    )

    require(
        catalogue_module.file_sha256(csv_path)
        == manifest["catalogue_sha256"],
        "Catalogue checksum mismatch.",
    )

    frame = pd.read_csv(
        csv_path,
        dtype=str,
        keep_default_na=False,
    )

    require(
        len(frame) == manifest["candidate_count"],
        "Catalogue record count mismatch.",
    )

    require(
        frame["symbol"].is_unique,
        "Duplicate catalogue symbols.",
    )

    require(
        frame["provider_symbol"].is_unique,
        "Duplicate provider identifiers.",
    )

    require(
        frame["production_forecast_eligible"]
        .str.lower()
        .eq("false")
        .all(),
        "Unexpected production forecasting approval.",
    )

    catalogue_module.verify_source_hashes(
        source_hashes
    )

    print(
        f"Current catalogue version: {version_id}"
    )

    print(
        f"Searchable candidates: {len(frame):,}"
    )

    return frame, version_id


# ============================================================
# Database management
# ============================================================

def initialize_database(path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with closing(
        sqlite3.connect(path)
    ) as connection:

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        require(
            version in (0, SCHEMA_VERSION),
            "Unsupported watchlist database schema.",
        )

        with connection:

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    symbol TEXT PRIMARY KEY,
                    provider_symbol TEXT NOT NULL UNIQUE,
                    added_at_utc TEXT NOT NULL,
                    catalogue_version TEXT NOT NULL
                )
                """
            )

            connection.execute(
                f"PRAGMA user_version = {SCHEMA_VERSION}"
            )

    print("Watchlist database: AVAILABLE")


def open_database(path, read_only=False):

    require(
        path.is_file(),
        "Watchlist database not initialized. "
        "Run the init command first.",
    )

    mode = "ro" if read_only else "rw"

    connection = sqlite3.connect(
        path.resolve().as_uri()
        + f"?mode={mode}",
        uri=True,
        timeout=15,
    )

    connection.row_factory = sqlite3.Row

    version = connection.execute(
        "PRAGMA user_version"
    ).fetchone()[0]

    if version != SCHEMA_VERSION:

        connection.close()

        raise RuntimeError(
            "Watchlist database schema mismatch."
        )

    return connection


def read_watchlist(path):

    with closing(
        open_database(
            path,
            read_only=True,
        )
    ) as connection:

        records = connection.execute(
            """
            SELECT
                symbol,
                provider_symbol,
                added_at_utc,
                catalogue_version
            FROM watchlist
            ORDER BY symbol
            """
        ).fetchall()

    return pd.DataFrame(
        [dict(row) for row in records],
        columns=[
            "symbol",
            "provider_symbol",
            "added_at_utc",
            "catalogue_version",
        ],
    )


# ============================================================
# Catalogue search
# ============================================================

def search_catalogue(
    catalogue,
    query,
    limit=20,
):

    query = normalize_symbol(query)

    require(
        1 <= limit <= 200,
        "Search limit must be between 1 and 200.",
    )

    matches = catalogue[

        catalogue["symbol"]
        .str.upper()
        .str.contains(
            query,
            regex=False,
        )

        | catalogue["provider_symbol"]
        .str.upper()
        .str.contains(
            query,
            regex=False,
        )

    ].copy()

    matches["exact_match"] = (
        matches["symbol"].eq(query)
    )

    matches = matches.sort_values(
        [
            "exact_match",
            "symbol",
        ],
        ascending=[
            False,
            True,
        ],
    )

    columns = [

        "symbol",

        "provider_symbol",

        "observed_in_latest_session",

        "research_status",

        "official_identity_verified",

        "production_forecast_eligible",

    ]

    return matches[columns].head(limit)


# ============================================================
# Add watchlist stocks
# ============================================================

def add_stocks(
    database_path,
    catalogue,
    catalogue_version,
    symbols,
):

    symbols = list(
        dict.fromkeys(
            normalize_symbol(symbol)
            for symbol in symbols
        )
    )

    indexed = catalogue.set_index(
        "symbol"
    )

    candidates = []

    # Validate the entire batch before writing.
    for symbol in symbols:

        require(
            symbol in indexed.index,
            f"Unknown catalogue symbol: {symbol}",
        )

        record = indexed.loc[symbol]

        require(
            str(
                record["watchlist_selectable"]
            ).lower() == "true",
            f"Symbol not selectable: {symbol}",
        )

        candidates.append(
            (
                symbol,
                str(record["provider_symbol"]),
            )
        )

    added = []

    existing = []

    with closing(
        open_database(database_path)
    ) as connection:

        with connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            for symbol, provider_symbol in candidates:

                current = connection.execute(
                    """
                    SELECT provider_symbol
                    FROM watchlist
                    WHERE symbol = ?
                    """,
                    (symbol,),
                ).fetchone()

                if current is not None:

                    require(
                        current["provider_symbol"]
                        == provider_symbol,
                        f"Existing stock mapping changed: {symbol}",
                    )

                    existing.append(symbol)

                    continue

                connection.execute(
                    """
                    INSERT INTO watchlist (
                        symbol,
                        provider_symbol,
                        added_at_utc,
                        catalogue_version
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        symbol,
                        provider_symbol,
                        utc_now(),
                        catalogue_version,
                    ),
                )

                added.append(symbol)

    return added, existing


# ============================================================
# Remove watchlist stocks
# ============================================================

def remove_stocks(
    database_path,
    symbols,
):

    symbols = list(
        dict.fromkeys(
            normalize_symbol(symbol)
            for symbol in symbols
        )
    )

    removed = []

    missing = []

    with closing(
        open_database(database_path)
    ) as connection:

        with connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            for symbol in symbols:

                cursor = connection.execute(
                    """
                    DELETE FROM watchlist
                    WHERE symbol = ?
                    """,
                    (symbol,),
                )

                if cursor.rowcount == 1:

                    removed.append(symbol)

                else:

                    missing.append(symbol)

    return removed, missing


# ============================================================
# Enrich saved watchlist
# ============================================================

def describe_watchlist(
    saved,
    catalogue,
):

    current = catalogue[

        [

            "symbol",

            "provider_symbol",

            "observed_in_latest_session",

            "research_status",

            "official_identity_verified",

            "production_forecast_eligible",

        ]

    ].copy()

    current = current.rename(
        columns={
            "provider_symbol": (
                "current_provider_symbol"
            ),
        }
    )

    result = saved.merge(
        current,
        on="symbol",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    result["catalogue_status"] = (
        "current_candidate"
    )

    missing = result["_merge"].eq(
        "left_only"
    )

    changed = (

        ~missing

        & result["provider_symbol"].ne(
            result["current_provider_symbol"]
        )

    )

    result.loc[
        missing,
        "catalogue_status",
    ] = "not_in_current_catalogue"

    result.loc[
        changed,
        "catalogue_status",
    ] = "mapping_changed_review_required"

    result.loc[
        missing | changed,
        "research_status",
    ] = "review_required"

    result.loc[
        missing | changed,
        "observed_in_latest_session",
    ] = "unknown"

    result[
        "official_identity_verified"
    ] = False

    result[
        "production_forecast_eligible"
    ] = False

    require(
        len(result) == len(saved),
        "Saved watchlist membership changed.",
    )

    return result.drop(
        columns=["_merge"]
    )


# ============================================================
# Isolated self-tests
# ============================================================

def run_self_tests():

    heading("WATCHLIST MANAGEMENT SELF-TESTS")

    fixture = pd.DataFrame(
        [

            {
                "symbol": "TESTALPHA",
                "provider_symbol": "TESTALPHA.NSE",
                "watchlist_selectable": "True",
                "observed_in_latest_session": "True",
                "research_status": "not_model_validated",
                "official_identity_verified": "False",
                "production_forecast_eligible": "False",
            },

            {
                "symbol": "TESTBETA",
                "provider_symbol": "TESTBETA.NSE",
                "watchlist_selectable": "True",
                "observed_in_latest_session": "False",
                "research_status": "not_model_validated",
                "official_identity_verified": "False",
                "production_forecast_eligible": "False",
            },

        ]
    )

    with tempfile.TemporaryDirectory() as temporary:

        database = (
            Path(temporary)
            / "test_watchlist.sqlite3"
        )

        initialize_database(database)

        require(
            read_watchlist(database).empty,
            "New watchlist is not empty.",
        )

        print("Empty watchlist initialization: PASSED")

        added, existing = add_stocks(
            database,
            fixture,
            "synthetic_test",
            ["testalpha", "TESTBETA"],
        )

        require(
            len(added) == 2
            and not existing,
            "Batch insertion failed.",
        )

        print("Multiple stock insertion: PASSED")

        added, existing = add_stocks(
            database,
            fixture,
            "synthetic_test",
            ["TESTALPHA"],
        )

        require(
            not added
            and existing == ["TESTALPHA"],
            "Duplicate stock protection failed.",
        )

        print("Duplicate stock prevention: PASSED")

        removed, missing = remove_stocks(
            database,
            ["TESTBETA"],
        )

        require(
            removed == ["TESTBETA"]
            and not missing,
            "Stock removal failed.",
        )

        require(
            len(read_watchlist(database)) == 1,
            "Unexpected watchlist size.",
        )

        print("Stock removal and persistence: PASSED")

        try:

            add_stocks(
                database,
                fixture,
                "synthetic_test",
                ["TESTBETA", "UNKNOWN_TEST_SYMBOL"],
            )

        except RuntimeError:

            pass

        else:

            raise RuntimeError(
                "Unknown symbol was incorrectly accepted."
            )

        require(
            len(read_watchlist(database)) == 1,
            "Invalid batch changed the watchlist.",
        )

        print("Unknown symbol and batch protection: PASSED")

        saved = read_watchlist(database)

        reduced_catalogue = fixture[
            fixture["symbol"].eq("TESTBETA")
        ]

        enriched = describe_watchlist(
            saved,
            reduced_catalogue,
        )

        require(
            enriched["catalogue_status"].iloc[0]
            == "not_in_current_catalogue",
            "Missing provider candidate not detected.",
        )

        require(
            len(enriched) == 1,
            "Missing stock was incorrectly removed.",
        )

        print("Disappearing stock preservation: PASSED")

        changed_catalogue = fixture.copy()

        changed_catalogue.loc[
            changed_catalogue["symbol"].eq(
                "TESTALPHA"
            ),
            "provider_symbol",
        ] = "TESTALPHA.EQ.NSE"

        enriched = describe_watchlist(
            saved,
            changed_catalogue,
        )

        require(
            enriched["catalogue_status"].iloc[0]
            == "mapping_changed_review_required",
            "Changed identity not detected.",
        )

        print("Changed symbol mapping protection: PASSED")

        search = search_catalogue(
            fixture,
            "testalpha",
        )

        require(
            search["symbol"].tolist()
            == ["TESTALPHA"],
            "Catalogue search failed.",
        )

        print("Case-insensitive search: PASSED")

    print("Synthetic test isolation: PASSED")

    print("Actual user watchlist: NOT MODIFIED")


# ============================================================
# Command-line interface
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Manage a persistent, independent "
            "stock watchlist."
        )
    )

    commands = parser.add_subparsers(
        dest="action",
        required=True,
    )

    commands.add_parser("self-test")

    commands.add_parser("init")

    commands.add_parser("list")

    search = commands.add_parser("search")

    search.add_argument("query")

    search.add_argument(
        "--limit",
        type=int,
        default=20,
    )

    add = commands.add_parser("add")

    add.add_argument(
        "symbols",
        nargs="+",
    )

    remove = commands.add_parser("remove")

    remove.add_argument(
        "symbols",
        nargs="+",
    )

    args = parser.parse_args()

    heading("DYNAMIC WATCHLIST MANAGEMENT")

    if args.action == "self-test":

        run_self_tests()

    elif args.action == "init":

        initialize_database(
            DATABASE_PATH
        )

        saved = read_watchlist(
            DATABASE_PATH
        )

        print(
            f"Saved watchlist stocks: {len(saved)}"
        )

        print("Automatic stock selection: NOT PERFORMED")

    elif args.action == "search":

        catalogue, version = (
            load_current_catalogue()
        )

        matches = search_catalogue(
            catalogue,
            args.query,
            args.limit,
        )

        if matches.empty:

            print("No matching candidates found.")

        else:

            print(
                matches.to_string(index=False)
            )

        print(
            f"Displayed matches: {len(matches)}"
        )

    elif args.action == "add":

        catalogue, version = (
            load_current_catalogue()
        )

        added, existing = add_stocks(
            DATABASE_PATH,
            catalogue,
            version,
            args.symbols,
        )

        print(f"Added stocks: {added}")

        print(
            f"Existing stocks preserved: {existing}"
        )

    elif args.action == "remove":

        removed, missing = remove_stocks(
            DATABASE_PATH,
            args.symbols,
        )

        print(f"Removed stocks: {removed}")

        print(f"Stocks not present: {missing}")

    elif args.action == "list":

        saved = read_watchlist(
            DATABASE_PATH
        )

        if saved.empty:

            print("Watchlist is empty.")

        else:

            catalogue, version = (
                load_current_catalogue()
            )

            result = describe_watchlist(
                saved,
                catalogue,
            )

            print(
                result[
                    [

                        "symbol",

                        "provider_symbol",

                        "catalogue_status",

                        "observed_in_latest_session",

                        "research_status",

                        "production_forecast_eligible",

                    ]
                ].to_string(index=False)
            )

        print(
            f"Saved watchlist stocks: {len(saved)}"
        )

    print("Research universe: NOT MODIFIED")

    print("Model retraining: NOT PERFORMED")

    print("Production approval: NOT GRANTED")

    print(
        "\nDYNAMIC WATCHLIST MANAGEMENT: PASSED"
    )


if __name__ == "__main__":
    main()