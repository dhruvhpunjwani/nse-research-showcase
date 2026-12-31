from __future__ import annotations

import argparse
import hashlib
import json

from datetime import date, datetime

import pandas as pd

from src.ingestion import watchlist_catalogue

from src.ingestion import security_master

from src.ingestion import daily_update_preflight as preflight

from src.ingestion.watchlist_manager import (
    load_current_catalogue,
    read_watchlist,
    DATABASE_PATH,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = watchlist_catalogue.PROJECT_ROOT

ORIGINAL_MARKET_PATH = (
    watchlist_catalogue.ORIGINAL_MARKET_PATH
)

# Initial history-acquisition screening threshold.
# This does not establish model or production eligibility.

MINIMUM_HISTORY_SESSIONS = 252


# ============================================================
# Utilities
# ============================================================

def heading(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def as_bool(value):

    normalized = str(value).strip().lower()

    require(
        normalized in {"true", "false"},
        f"Unexpected boolean value: {value}",
    )

    return normalized == "true"


def normalize_symbol(value):

    return value.strip().upper()


# ============================================================
# Load current security master
# ============================================================

def load_current_security_master(snapshot_date):

    catalogue, catalogue_version = (
        load_current_catalogue()
    )

    source_hashes = (
        watchlist_catalogue.capture_source_hashes()
    )

    reference_directory = (
        security_master.RAW_DIR
        / snapshot_date.isoformat()
    )

    catalogue_directory = (
        watchlist_catalogue.OUTPUT_DIR
        / catalogue_version
    )

    catalogue_manifest = (
        watchlist_catalogue.load_json(
            catalogue_directory
            / "catalogue_manifest.json"
        )
    )

    require(
        catalogue_manifest[
            "version_identity"
        ]["source_hashes"] == source_hashes,
        "Current catalogue provenance changed.",
    )

    paths = [

        reference_directory / filename

        for filename in security_master.ALL_FILES

    ]

    paths.extend([

        catalogue_directory
        / "watchlist_catalogue.csv",

        catalogue_directory
        / "catalogue_manifest.json",

    ])

    for path in paths:

        require(
            path.is_file(),
            f"Required security reference missing: {path}",
        )

        source_hashes[
            path.relative_to(
                PROJECT_ROOT
            ).as_posix()
        ] = watchlist_catalogue.file_sha256(path)

    identity = {

        "schema_version": (
            security_master.SCHEMA_VERSION
        ),

        "snapshot_retrieval_date": (
            snapshot_date.isoformat()
        ),

        "catalogue_version": catalogue_version,

        "source_hashes": source_hashes,

    }

    version_id = hashlib.sha256(

        json.dumps(
            identity,
            sort_keys=True,
        ).encode("utf-8")

    ).hexdigest()[:16]

    directory = (
        security_master.OUTPUT_DIR
        / version_id
    )

    require(
        directory.is_dir(),
        "Current security master unavailable. "
        "Rebuild the security master before continuing.",
    )

    manifest = watchlist_catalogue.load_json(
        directory
        / "security_master_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Security master identity mismatch.",
    )

    for filename, expected_hash in (
        manifest["output_hashes"].items()
    ):

        require(
            watchlist_catalogue.file_sha256(
                directory / filename
            ) == expected_hash,
            f"Security master artifact changed: {filename}",
        )

    frame = pd.read_csv(
        directory / "candidate_identity.csv",
        dtype=str,
        keep_default_na=False,
    )

    require(
        len(frame) == len(catalogue),
        "Security master candidate coverage mismatch.",
    )

    require(
        frame["symbol"].is_unique,
        "Duplicate security master symbols.",
    )

    require(
        set(frame["symbol"])
        == set(catalogue["symbol"]),
        "Security master symbol alignment failed.",
    )

    require(
        not frame[
            "production_forecast_eligible"
        ].map(as_bool).any(),
        "Unexpected production forecast approval.",
    )

    require(
        not frame[
            "cross_provider_identity_verified"
        ].map(as_bool).any(),
        "Unexpected cross-provider identity approval.",
    )

    watchlist_catalogue.verify_source_hashes(
        source_hashes
    )

    print(
        f"Security master version: {version_id}"
    )

    print(
        "Security master provenance: VERIFIED"
    )

    return frame, version_id


# ============================================================
# Inspect historical market coverage
# ============================================================

def inspect_market_history():

    original = pd.read_parquet(
        ORIGINAL_MARKET_PATH,
        columns=[
            "ticker",
            "trading_date",
        ],
    )

    require(
        not original.empty,
        "Original historical market dataset is empty.",
    )

    original_dates = (
        original["trading_date"]
        .map(preflight.normalize_date)
    )

    research_start = original_dates.min()

    anchor = original_dates.max()

    expected = preflight.normalize_date(
        preflight.get_expected_completed_session(
            datetime.now(
                preflight.MARKET_TIMEZONE
            )
        )
    )

    versions, latest = (
        preflight.inspect_market_versions(
            anchor,
            expected,
        )
    )

    if latest == anchor:

        market = original.copy()

    else:

        market = pd.read_parquet(
            versions[latest]
            / "daily_market_data.parquet",
            columns=[
                "ticker",
                "trading_date",
            ],
        )

    require(
        not market.duplicated([
            "ticker",
            "trading_date",
        ]).any(),
        "Duplicate market history observations.",
    )

    market["trading_date"] = (
        market["trading_date"]
        .map(preflight.normalize_date)
    )

    require(
        market["trading_date"].max() == latest,
        "Latest market version date mismatch.",
    )

    coverage = (

        market.groupby("ticker")

        .agg(

            daily_sessions=(
                "trading_date",
                "nunique",
            ),

            history_start=(
                "trading_date",
                "min",
            ),

            history_end=(
                "trading_date",
                "max",
            ),

        )

        .to_dict(orient="index")

    )

    print(f"Research history start: {research_start}")

    print(f"Original research anchor: {anchor}")

    print(f"Latest market version: {latest}")

    print(f"Expected completed session: {expected}")

    print(
        f"Market version freshness: "
        f"{'CURRENT' if latest == expected else 'STALE'}"
    )

    return {

        "research_start": research_start,

        "latest_market_date": latest,

        "expected_market_date": expected,

        "coverage": coverage,

    }


# ============================================================
# Readiness status classification
# ============================================================

def classify_readiness(candidate, daily_sessions):

    if not as_bool(
        candidate["official_symbol_match"]
    ):

        return "security_identity_review_required"

    if candidate["security_classification"] != (
        "main_board_eq_candidate"
    ):

        return "unsupported_security_class"

    if not as_bool(
        candidate["readiness_assessment_candidate"]
    ):

        return "reference_readiness_review_required"

    if as_bool(
        candidate["research_pilot_member"]
    ):

        return "existing_research_pilot_experimental"

    if daily_sessions < MINIMUM_HISTORY_SESSIONS:

        return "historical_data_acquisition_required"

    return "historical_feature_and_model_review_required"


# ============================================================
# Build candidate readiness inventory
# ============================================================

def build_readiness_inventory(
    candidates,
    market_history,
):

    records = []

    coverage = market_history["coverage"]

    for candidate in candidates.to_dict(
        orient="records"
    ):

        symbol = candidate["symbol"]

        history = coverage.get(symbol, {})

        sessions = int(
            history.get("daily_sessions", 0)
        )

        status = classify_readiness(
            candidate,
            sessions,
        )

        records.append({

            "symbol": symbol,

            "provider_symbol": (
                candidate["provider_symbol"]
            ),

            "yahoo_candidate": (
                candidate["yahoo_candidate"]
            ),

            "official_isin": (
                candidate["official_isin"]
            ),

            "security_classification": (
                candidate["security_classification"]
            ),

            "listing_date": (
                candidate["official_listing_date"]
            ),

            "research_pilot_member": (
                as_bool(
                    candidate[
                        "research_pilot_member"
                    ]
                )
            ),

            "daily_sessions_in_current_market_version": (
                sessions
            ),

            "existing_history_start": str(
                history.get("history_start", "")
            ),

            "existing_history_end": str(
                history.get("history_end", "")
            ),

            "readiness_status": status,

            "production_forecast_eligible": False,

        })

    inventory = pd.DataFrame(records)

    require(
        len(inventory) == len(candidates),
        "Readiness inventory lost candidates.",
    )

    require(
        inventory["symbol"].is_unique,
        "Duplicate readiness inventory symbols.",
    )

    require(
        not inventory[
            "production_forecast_eligible"
        ].any(),
        "Unexpected forecasting approval.",
    )

    return inventory


# ============================================================
# Selected-stock acquisition planning
# ============================================================

def build_acquisition_plan(
    inventory,
    market_history,
    selected_symbols,
    saved_provider_symbols=None,
):

    indexed = inventory.set_index("symbol")

    records = []

    for symbol in selected_symbols:

        if symbol not in indexed.index:

            records.append({

                "symbol": symbol,

                "action": (
                    "not_in_current_catalogue"
                ),

                "history_start": "",

                "history_end": "",

                "yahoo_candidate": "",

            })

            continue

        candidate = indexed.loc[symbol]

        status = candidate["readiness_status"]

        if saved_provider_symbols is not None:

            saved_provider = (
                saved_provider_symbols.get(symbol)
            )

            if saved_provider != (
                candidate["provider_symbol"]
            ):

                records.append({

                    "symbol": symbol,

                    "action": (
                        "saved_provider_mapping_changed"
                    ),

                    "history_start": "",

                    "history_end": "",

                    "yahoo_candidate": (
                        candidate["yahoo_candidate"]
                    ),

                })

                continue

        history_start = ""

        history_end = ""

        if status == (
            "historical_data_acquisition_required"
        ):

            start = market_history[
                "research_start"
            ]

            end = market_history[
                "latest_market_date"
            ]

            listing_date_text = (
                candidate["listing_date"]
            )

            try:

                listing_date = (
                    date.fromisoformat(
                        listing_date_text
                    )
                )

            except ValueError:

                status = (
                    "listing_date_review_required"
                )

            else:

                start = max(
                    start,
                    listing_date,
                )

                if start > end:

                    status = (
                        "listing_after_market_version"
                    )

                else:

                    history_start = start.isoformat()

                    history_end = end.isoformat()

        records.append({

            "symbol": symbol,

            "action": status,

            "history_start": history_start,

            "history_end": history_end,

            "yahoo_candidate": (
                candidate["yahoo_candidate"]
            ),

        })

    return pd.DataFrame(
        records,
        columns=[

            "symbol",

            "action",

            "history_start",

            "history_end",

            "yahoo_candidate",

        ],
    )


# ============================================================
# Self-tests
# ============================================================

def run_self_tests():

    fixture = {

        "official_symbol_match": "True",

        "security_classification": (
            "main_board_eq_candidate"
        ),

        "readiness_assessment_candidate": "True",

        "research_pilot_member": "False",

    }

    require(
        classify_readiness(
            fixture,
            0,
        ) == "historical_data_acquisition_required",
        "Missing history classification failed.",
    )

    require(
        classify_readiness(
            fixture,
            300,
        ) == "historical_feature_and_model_review_required",
        "History screening classification failed.",
    )

    pilot = {
        **fixture,
        "research_pilot_member": "True",
    }

    require(
        classify_readiness(
            pilot,
            1236,
        ) == "existing_research_pilot_experimental",
        "Research pilot isolation failed.",
    )

    etf = {
        **fixture,
        "security_classification": "etf",
    }

    require(
        classify_readiness(
            etf,
            1000,
        ) == "unsupported_security_class",
        "Unsupported security isolation failed.",
    )

    unverified = {
        **fixture,
        "official_symbol_match": "False",
    }

    require(
        classify_readiness(
            unverified,
            1000,
        ) == "security_identity_review_required",
        "Unknown security protection failed.",
    )

    print("Missing history detection: PASSED")

    print("History coverage screening: PASSED")

    print("Research pilot isolation: PASSED")

    print("Unsupported security isolation: PASSED")

    print("Unverified security protection: PASSED")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Read-only expanded forecasting "
            "readiness and history acquisition planning."
        )
    )

    parser.add_argument(
        "--snapshot-date",
        type=date.fromisoformat,
        required=True,
    )

    selection = (
        parser.add_mutually_exclusive_group()
    )

    selection.add_argument(
        "--symbols",
        nargs="+",
    )

    selection.add_argument(
        "--watchlist",
        action="store_true",
    )

    args = parser.parse_args()

    heading("EXPANDED FORECASTING READINESS")

    print("Execution mode: READ ONLY")

    heading("READINESS SELF-TESTS")

    run_self_tests()

    source_hashes = (
        watchlist_catalogue.capture_source_hashes()
    )

    heading("SECURITY MASTER VALIDATION")

    candidates, version_id = (
        load_current_security_master(
            args.snapshot_date
        )
    )

    heading("HISTORICAL MARKET COVERAGE")

    history = inspect_market_history()

    heading("READINESS INVENTORY")

    inventory = build_readiness_inventory(
        candidates,
        history,
    )

    print(
        inventory["readiness_status"]
        .value_counts()
        .to_string()
    )

    saved_provider_symbols = None

    if args.watchlist:

        saved = read_watchlist(
            DATABASE_PATH
        )

        selected = saved[
            "symbol"
        ].tolist()

        saved_provider_symbols = dict(

            zip(
                saved["symbol"],
                saved["provider_symbol"],
            )

        )

        print(
            f"Saved watchlist selections: "
            f"{len(selected)}"
        )

    elif args.symbols:

        selected = list(
            dict.fromkeys(
                normalize_symbol(symbol)
                for symbol in args.symbols
            )
        )

    else:

        selected = []

    heading("SELECTED STOCK ACQUISITION PLAN")

    plan = build_acquisition_plan(
        inventory,
        history,
        selected,
        saved_provider_symbols,
    )

    if plan.empty:

        print(
            "No stocks selected for acquisition planning."
        )

    else:

        print(
            plan.to_string(index=False)
        )

    heading("SOURCE INTEGRITY")

    watchlist_catalogue.verify_source_hashes(
        source_hashes
    )

    heading("FINAL SUMMARY")

    print(
        f"Security candidates assessed: "
        f"{len(inventory):,}"
    )

    print(
        "Initial history screening threshold: "
        f"{MINIMUM_HISTORY_SESSIONS} sessions"
    )

    print(
        "Existing research pilot stocks: "
        f"{inventory['research_pilot_member'].sum()}"
    )

    print(
        "Candidates requiring historical acquisition: "
        f"{inventory['readiness_status'].eq('historical_data_acquisition_required').sum():,}"
    )

    print(
        f"Selected stocks: {len(selected)}"
    )

    print(
        "Selected stocks requiring historical acquisition: "
        f"{plan['action'].eq('historical_data_acquisition_required').sum()}"
    )

    print("Market datasets modified: NO")

    print("Historical downloads performed: NO")

    print("Feature generation performed: NO")

    print("Watchlist modified: NO")

    print("Model retraining: NOT PERFORMED")

    print("Production forecast approval: NOT GRANTED")

    print("Live forecasting: DISABLED")

    print(
        "\nEXPANDED FORECASTING READINESS: PASSED"
    )


if __name__ == "__main__":
    main()