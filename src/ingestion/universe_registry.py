from __future__ import annotations

import hashlib
import json
import re

from pathlib import Path

import pandas as pd

from src.ingestion.source_quality import load_quality_checked_market_data


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT
    / "config"
    / "universe.json"
)

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "global_datafeeds"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "universe"
)

ACTIVE_CONFIG_PATH = (
    PROJECT_ROOT
    / "config"
    / "active_universe.json"
)

STOCK_PATTERN = re.compile(
    r"^GFDLCM_STOCK_\d{8}\.csv$",
    re.IGNORECASE,
)

INDEX_PATTERN = re.compile(
    r"^GFDLCM_INDICES_\d{8}\.csv$",
    re.IGNORECASE,
)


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


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def load_json(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        return json.load(handle)


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(".tmp.json")

    temporary_path.write_text(
        json.dumps(
            data,
            indent=4,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def save_csv(frame, path):

    temporary_path = path.with_suffix(".tmp.csv")

    frame.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)


# ============================================================
# Research universe
# ============================================================

def load_research_universe():

    config = load_json(CONFIG_PATH)

    equities = config["equities"]

    indices = config["indices"]

    require(
        isinstance(equities, list),
        "Research equity universe must be a list.",
    )

    require(
        isinstance(indices, dict),
        "Research index universe must be a dictionary.",
    )

    require(
        bool(equities),
        "Research equity universe is empty.",
    )

    require(
        all(
            isinstance(symbol, str)
            and symbol.strip() == symbol
            and bool(symbol)
            for symbol in equities
        ),
        "Invalid research equity symbol.",
    )

    require(
        len(equities) == len(set(equities)),
        "Duplicate research equity symbols.",
    )

    require(
        not set(equities).intersection(indices),
        "Equity and index identifiers overlap.",
    )

    print(f"Research equities: {len(equities)}")
    print(f"Research indices: {len(indices)}")
    print("Research universe validation: PASSED")

    return config


# ============================================================
# Source discovery
# ============================================================

def discover_source_files():

    require(
        RAW_DIR.is_dir(),
        f"Raw data directory missing: {RAW_DIR}",
    )

    candidates = sorted(
        RAW_DIR.rglob("*.csv")
    )

    discovered = []

    seen_hashes = set()

    duplicate_files = 0

    for path in candidates:

        if STOCK_PATTERN.fullmatch(path.name):

            group = "security"

        elif INDEX_PATTERN.fullmatch(path.name):

            group = "index"

        else:

            continue

        source_hash = file_sha256(path)

        if source_hash in seen_hashes:

            duplicate_files += 1

            print(
                f"Duplicate source file skipped: {path.name}"
            )

            continue

        seen_hashes.add(source_hash)

        discovered.append(
            {
                "path": path,
                "instrument_group": group,
                "sha256": source_hash,
                "size_bytes": path.stat().st_size,
            }
        )

    require(
        any(
            item["instrument_group"] == "security"
            for item in discovered
        ),
        "No Global Datafeeds stock files found.",
    )

    require(
        any(
            item["instrument_group"] == "index"
            for item in discovered
        ),
        "No Global Datafeeds index files found.",
    )

    print(
        "Unique stock files: "
        f"{sum(item['instrument_group'] == 'security' for item in discovered)}"
    )

    print(
        "Unique index files: "
        f"{sum(item['instrument_group'] == 'index' for item in discovered)}"
    )

    print(f"Duplicate source files: {duplicate_files}")

    return discovered


# ============================================================
# Provider catalogue and source membership
# ============================================================

def inspect_source_file(source):

    path = source["path"]

    print(f"\nInspecting: {path.name}")

    frame = load_quality_checked_market_data(path)

    require(
        frame["instrument_group"].eq(
            source["instrument_group"]
        ).all(),
        "Source instrument group mismatch.",
    )

    require(
        frame["ticker"].notna().all(),
        "Missing provider tickers.",
    )

    frame["provider_symbol"] = (
        frame["ticker"].astype(str)
    )

    require(
        frame["provider_symbol"].str.len().gt(0).all(),
        "Empty provider symbols.",
    )

    require(
        frame["provider_symbol"].eq(
            frame["provider_symbol"].str.strip()
        ).all(),
        "Provider symbols contain surrounding whitespace.",
    )

    frame["trading_date"] = pd.to_datetime(
        frame["trading_date"]
    ).dt.strftime("%Y-%m-%d")

    membership = (
        frame.groupby(
            ["provider_symbol", "trading_date"],
            as_index=False,
        )
        .agg(
            source_records=("timestamp", "size"),
            first_timestamp=("timestamp", "min"),
            last_timestamp=("timestamp", "max"),
        )
    )

    membership["instrument_group"] = (
        source["instrument_group"]
    )

    membership["source_file"] = path.name

    membership["source_sha256"] = (
        source["sha256"]
    )

    source_summary = {
        "source_file": path.name,
        "source_sha256": source["sha256"],
        "instrument_group": source[
            "instrument_group"
        ],
        "file_size_bytes": source["size_bytes"],
        "records": int(len(frame)),
        "unique_symbols": int(
            frame["provider_symbol"].nunique()
        ),
        "trading_dates": sorted(
            frame["trading_date"].unique().tolist()
        ),
    }

    print(f"Records: {len(frame):,}")

    print(
        "Unique provider symbols: "
        f"{frame['provider_symbol'].nunique():,}"
    )

    print(
        "Trading dates: "
        f"{source_summary['trading_dates']}"
    )

    print("Source structure and OHLC validation: PASSED")

    return membership, source_summary


def build_provider_catalogue(
    membership,
    research,
):

    catalogue = (
        membership.groupby(
            ["instrument_group", "provider_symbol"],
            as_index=False,
        )
        .agg(
            first_observed_date=(
                "trading_date",
                "min",
            ),
            last_observed_date=(
                "trading_date",
                "max",
            ),
            observed_sessions=(
                "trading_date",
                "nunique",
            ),
            observed_source_files=(
                "source_sha256",
                "nunique",
            ),
        )
    )

    research_equities = set(
        research["equities"]
    )

    catalogue["research_equity_exact_match"] = (
        catalogue["instrument_group"].eq("security")
        & catalogue["provider_symbol"].isin(
            research_equities
        )
    )

    catalogue["symbol_mapping_status"] = (
        "unverified"
    )

    catalogue["forecast_eligible"] = False

    catalogue = catalogue.sort_values(
        ["instrument_group", "provider_symbol"]
    ).reset_index(drop=True)

    require(
        not catalogue.duplicated(
            subset=[
                "instrument_group",
                "provider_symbol",
            ]
        ).any(),
        "Duplicate provider catalogue entries.",
    )

    print("Provider catalogue uniqueness: PASSED")

    return catalogue


# ============================================================
# Active stock universe
# ============================================================

def initialize_active_universe(research):

    if ACTIVE_CONFIG_PATH.exists():

        active = load_json(
            ACTIVE_CONFIG_PATH
        )

        print("Existing active universe: PRESERVED")

    else:

        active = {
            "version": 1,
            "selection_status": (
                "pilot_defaults_pending_user_confirmation"
            ),
            "equities": list(
                research["equities"]
            ),
            "indices": dict(
                research["indices"]
            ),
            "expanded_universe_approved": False,
            "live_forecasting_enabled": False,
        }

        save_json(
            active,
            ACTIVE_CONFIG_PATH,
        )

        print("Active universe configuration: CREATED")

    return active


def validate_active_universe(active, research):

    equities = active["equities"]

    require(
        isinstance(equities, list),
        "Active equity universe must be a list.",
    )

    require(
        bool(equities),
        "Active equity universe is empty.",
    )

    require(
        all(
            isinstance(symbol, str)
            and symbol.strip() == symbol
            and bool(symbol)
            for symbol in equities
        ),
        "Invalid active equity symbol.",
    )

    require(
        len(equities) == len(set(equities)),
        "Duplicate active equity symbols.",
    )

    require(
        active["indices"] == research["indices"],
        "Required market index definitions have changed.",
    )

    require(
        active["expanded_universe_approved"] is False,
        "Expanded universe approval is not yet supported.",
    )

    require(
        active["live_forecasting_enabled"] is False,
        "Live forecasting must remain disabled.",
    )

    print(f"Configured active equities: {len(equities)}")
    print("Active universe validation: PASSED")
    print("Automatic universe expansion: DISABLED")

    return equities


# ============================================================
# Coverage assessment
# ============================================================

def assess_catalogue_coverage(
    catalogue,
    active_equities,
    research,
):

    securities = catalogue[
        catalogue["instrument_group"] == "security"
    ].copy()

    indices = catalogue[
        catalogue["instrument_group"] == "index"
    ].copy()

    provider_symbols = set(
        securities["provider_symbol"]
    )

    research_exact_matches = sorted(
        set(research["equities"])
        .intersection(provider_symbols)
    )

    active_exact_matches = sorted(
        set(active_equities)
        .intersection(provider_symbols)
    )

    unmatched_active_symbols = sorted(
        set(active_equities)
        .difference(provider_symbols)
    )

    (
        securities["selected_active_exact_match"]
    ) = securities[
        "provider_symbol"
    ].isin(active_equities)

    print(
        "Discovered security identifiers: "
        f"{len(securities):,}"
    )

    print(
        "Discovered index identifiers: "
        f"{len(indices):,}"
    )

    print(
        "Research equity exact matches: "
        f"{len(research_exact_matches)}"
        f"/{len(research['equities'])}"
    )

    print(
        "Active equity exact matches: "
        f"{len(active_exact_matches)}"
        f"/{len(active_equities)}"
    )

    if unmatched_active_symbols:

        print(
            "Active symbols requiring mapping or further "
            f"coverage inspection: {unmatched_active_symbols}"
        )

    return {
        "provider_security_identifiers": len(securities),
        "provider_index_identifiers": len(indices),
        "research_exact_matches": research_exact_matches,
        "active_exact_matches": active_exact_matches,
        "unmatched_active_symbols": unmatched_active_symbols,
    }


# ============================================================
# Main
# ============================================================

def main():

    heading("DYNAMIC STOCK UNIVERSE REGISTRY")

    research_hash = file_sha256(CONFIG_PATH)

    heading("RESEARCH UNIVERSE")

    research = load_research_universe()

    heading("GLOBAL DATAFEEDS SOURCE DISCOVERY")

    sources = discover_source_files()

    heading("PROVIDER SYMBOL DISCOVERY")

    memberships = []

    summaries = []

    for source in sources:

        membership, summary = inspect_source_file(
            source
        )

        memberships.append(membership)

        summaries.append(summary)

    membership_history = pd.concat(
        memberships,
        ignore_index=True,
    )

    membership_history = (
        membership_history.sort_values(
            [
                "trading_date",
                "instrument_group",
                "provider_symbol",
                "source_file",
            ]
        ).reset_index(drop=True)
    )

    require(
        not membership_history.duplicated(
            subset=[
                "source_sha256",
                "instrument_group",
                "provider_symbol",
                "trading_date",
            ]
        ).any(),
        "Duplicate source membership records.",
    )

    catalogue = build_provider_catalogue(
        membership_history,
        research,
    )

    heading("ACTIVE UNIVERSE CONFIGURATION")

    active = initialize_active_universe(
        research
    )

    active_equities = validate_active_universe(
        active,
        research,
    )

    heading("UNIVERSE COVERAGE ASSESSMENT")

    coverage = assess_catalogue_coverage(
        catalogue,
        active_equities,
        research,
    )

    catalogue["active_equity_exact_match"] = (
        catalogue["instrument_group"].eq("security")
        & catalogue["provider_symbol"].isin(
            active_equities
        )
    )

    heading("PROVIDER SECURITY SAMPLE")

    securities = catalogue[
        catalogue["instrument_group"] == "security"
    ]

    print(
        securities[
            [
                "provider_symbol",
                "first_observed_date",
                "last_observed_date",
                "observed_sessions",
                "active_equity_exact_match",
            ]
        ].head(25).to_string(index=False)
    )

    heading("PROVIDER INDEX IDENTIFIERS")

    print(
        catalogue.loc[
            catalogue["instrument_group"] == "index",
            [
                "provider_symbol",
                "first_observed_date",
                "last_observed_date",
            ],
        ].to_string(index=False)
    )

    heading("SOURCE INTEGRITY")

    require(
        file_sha256(CONFIG_PATH) == research_hash,
        "Original research configuration changed.",
    )

    for source in sources:

        require(
            file_sha256(source["path"])
            == source["sha256"],
            f"Original source modified: {source['path']}",
        )

    print("Original research configuration: UNCHANGED")
    print("Original Global Datafeeds files: UNCHANGED")

    heading("SAVING UNIVERSE REGISTRY")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_csv(
        catalogue,
        OUTPUT_DIR / "provider_catalogue.csv",
    )

    save_csv(
        membership_history,
        OUTPUT_DIR / "observed_membership_history.csv",
    )

    manifest = {
        "generated_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "research_equity_count": len(
            research["equities"]
        ),
        "active_equity_count": len(
            active_equities
        ),
        "research_index_count": len(
            research["indices"]
        ),
        "discovered_source_files": len(sources),
        "provider_catalogue_records": len(catalogue),
        "observed_membership_records": len(
            membership_history
        ),
        "coverage": coverage,
        "source_files": summaries,
        "provider_symbol_mappings_verified": False,
        "expanded_universe_approved": False,
        "live_forecasting_enabled": False,
        "research_universe_sha256": research_hash,
        "research_configuration_unchanged": True,
        "original_source_files_unchanged": True,
    }

    save_json(
        manifest,
        OUTPUT_DIR / "universe_manifest.json",
    )

    print("provider_catalogue.csv: saved")
    print("observed_membership_history.csv: saved")
    print("universe_manifest.json: saved")

    heading("FINAL SUMMARY")

    print(
        f"Research equities: {len(research['equities'])}"
    )

    print(
        f"Active equities: {len(active_equities)}"
    )

    print(
        "Discovered security identifiers: "
        f"{coverage['provider_security_identifiers']:,}"
    )

    print(
        "Discovered index identifiers: "
        f"{coverage['provider_index_identifiers']:,}"
    )

    print(
        "Observed membership records: "
        f"{len(membership_history):,}"
    )

    print("Provider symbol mapping: PENDING VERIFICATION")
    print("Research universe: UNCHANGED")
    print("Existing datasets: UNCHANGED")
    print("Expanded universe approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(f"Active configuration: {ACTIVE_CONFIG_PATH}")
    print(f"Registry output: {OUTPUT_DIR}")

    print("\nDYNAMIC UNIVERSE REGISTRY: PASSED")


if __name__ == "__main__":
    main()