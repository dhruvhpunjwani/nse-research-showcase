from __future__ import annotations

import hashlib
import json
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingestion.symbol_mapping import (
    classify_provider_symbol,
    build_symbol_mapping,
    CANDIDATE_CLASSES,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT
    / "config"
    / "universe.json"
)

UNIVERSE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "universe"
)

CATALOGUE_PATH = (
    UNIVERSE_DIR
    / "provider_catalogue.csv"
)

MEMBERSHIP_PATH = (
    UNIVERSE_DIR
    / "observed_membership_history.csv"
)

MAPPING_PATH = (
    UNIVERSE_DIR
    / "equity_candidates.csv"
)

ORIGINAL_MARKET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consolidated"
    / "daily_market_data.parquet"
)

OUTPUT_DIR = (
    UNIVERSE_DIR
    / "watchlist_catalogue"
)

SCHEMA_VERSION = 1

KEY_COLUMNS = [
    "instrument_group",
    "provider_symbol",
]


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

    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def capture_source_hashes():

    paths = [

        CONFIG_PATH,

        CATALOGUE_PATH,

        MEMBERSHIP_PATH,

        MAPPING_PATH,

        ORIGINAL_MARKET_PATH,

    ]

    hashes = {}

    for path in paths:

        require(
            path.is_file(),
            f"Required source missing: {path}",
        )

        hashes[
            path.relative_to(
                PROJECT_ROOT
            ).as_posix()
        ] = file_sha256(path)

    return hashes


def verify_source_hashes(hashes):

    for filename, expected_hash in hashes.items():

        path = PROJECT_ROOT / filename

        require(
            file_sha256(path) == expected_hash,
            f"Original source modified: {filename}",
        )

    print("Source integrity: PASSED")


# ============================================================
# Self-tests
# ============================================================

def run_self_tests():

    standard = classify_provider_symbol(
        "RELIANCE.NSE",
        "security",
    )

    require(
        standard["canonical_candidate"]
        == "RELIANCE",
        "Standard symbol mapping failed.",
    )

    special = classify_provider_symbol(
        "M&M.NSE",
        "security",
    )

    require(
        special["canonical_candidate"] == "M&M",
        "Special-character symbol mapping failed.",
    )

    excluded = classify_provider_symbol(
        "EXAMPLE.SM.NSE",
        "security",
    )

    require(
        excluded["instrument_class"]
        not in CANDIDATE_CLASSES,
        "Non-default series incorrectly included.",
    )

    require(
        standard["forecast_eligible"] is False,
        "Unverified symbol approved for forecasting.",
    )

    print("Standard symbol classification: PASSED")

    print("Special-character handling: PASSED")

    print("Non-default series isolation: PASSED")

    print("Forecast eligibility protection: PASSED")


# ============================================================
# Load source datasets
# ============================================================

def load_sources():

    catalogue = pd.read_csv(
        CATALOGUE_PATH,
        keep_default_na=False,
        dtype={
            "provider_symbol": str,
            "instrument_group": str,
        },
    )

    membership = pd.read_csv(
        MEMBERSHIP_PATH,
        keep_default_na=False,
        dtype={
            "provider_symbol": str,
            "instrument_group": str,
            "source_sha256": str,
        },
    )

    mapping = pd.read_csv(
        MAPPING_PATH,
        keep_default_na=False,
        dtype=str,
    )

    research = load_json(
        CONFIG_PATH
    )

    require(
        not catalogue.empty,
        "Provider catalogue is empty.",
    )

    require(
        not membership.empty,
        "Provider membership history is empty.",
    )

    require(
        not mapping.empty,
        "Candidate symbol mapping is empty.",
    )

    require(
        not catalogue.duplicated(
            KEY_COLUMNS
        ).any(),
        "Duplicate provider catalogue entries.",
    )

    require(
        not membership.duplicated(
            [
                "source_sha256",
                "instrument_group",
                "provider_symbol",
                "trading_date",
            ]
        ).any(),
        "Duplicate provider membership observations.",
    )

    require(
        mapping["canonical_candidate"].is_unique,
        "Ambiguous canonical candidate symbols.",
    )

    print(
        f"Provider catalogue records: {len(catalogue):,}"
    )

    print(
        f"Membership records: {len(membership):,}"
    )

    print(
        f"Mapped security candidates: {len(mapping):,}"
    )

    return (
        catalogue,
        membership,
        mapping,
        research,
    )


# ============================================================
# Membership and catalogue reconciliation
# ============================================================

def validate_membership(
    catalogue,
    membership,
):

    for column in [
        "first_observed_date",
        "last_observed_date",
    ]:

        parsed = pd.to_datetime(
            catalogue[column],
            format="%Y-%m-%d",
            errors="raise",
        )

        require(
            parsed.dt.strftime(
                "%Y-%m-%d"
            ).eq(catalogue[column]).all(),
            f"Invalid catalogue dates: {column}",
        )

    dates = pd.to_datetime(
        membership["trading_date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    require(
        dates.dt.strftime(
            "%Y-%m-%d"
        ).eq(
            membership["trading_date"]
        ).all(),
        "Invalid membership trading dates.",
    )

    reconstructed = (
        membership.groupby(
            KEY_COLUMNS,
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

    columns = [

        *KEY_COLUMNS,

        "first_observed_date",

        "last_observed_date",

        "observed_sessions",

        "observed_source_files",

    ]

    original = (
        catalogue[columns]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    reconstructed = (
        reconstructed[columns]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        original,
        reconstructed,
        check_dtype=False,
        check_exact=True,
    )

    print("Provider membership reconciliation: PASSED")


# ============================================================
# Mapping reproducibility
# ============================================================

def validate_mapping(
    catalogue,
    existing_mapping,
):

    rebuilt = build_symbol_mapping(
        catalogue
    )

    rebuilt = rebuilt[

        rebuilt["instrument_class"].isin(
            CANDIDATE_CLASSES
        )

        & rebuilt["mapping_status"].eq(
            "security_mapping_candidate"
        )

    ].copy()

    columns = [

        "provider_symbol",

        "instrument_group",

        "canonical_candidate",

        "instrument_class",

        "yahoo_candidate",

        "mapping_status",

        "first_observed_date",

        "last_observed_date",

    ]

    def normalise(frame):

        return (
            frame[columns]
            .fillna("")
            .astype(str)
            .sort_values(
                "canonical_candidate"
            )
            .reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(
        normalise(rebuilt),
        normalise(existing_mapping),
        check_exact=True,
    )

    require(
        rebuilt["canonical_candidate"].is_unique,
        "Rebuilt candidate mapping is ambiguous.",
    )

    require(
        not rebuilt["forecast_eligible"].any(),
        "Unverified candidate approved for forecasting.",
    )

    print("Candidate mapping reproducibility: PASSED")

    return rebuilt


# ============================================================
# Original research coverage
# ============================================================

def load_research_coverage(research):

    market = pd.read_parquet(
        ORIGINAL_MARKET_PATH,
        columns=[
            "ticker",
            "trading_date",
        ],
    )

    equities = set(
        research["equities"]
    )

    market = market[
        market["ticker"].isin(
            equities
        )
    ].copy()

    require(
        set(market["ticker"]) == equities,
        "Original research universe incomplete.",
    )

    require(
        not market.duplicated(
            [
                "ticker",
                "trading_date",
            ]
        ).any(),
        "Duplicate original research observations.",
    )

    counts = (
        market.groupby("ticker")
        ["trading_date"]
        .nunique()
        .to_dict()
    )

    print(
        f"Original research equities: {len(equities)}"
    )

    print("Original research coverage: PASSED")

    return equities, counts


# ============================================================
# Build watchlist-ready catalogue
# ============================================================

def build_watchlist_catalogue(
    catalogue,
    mapping,
    membership,
    research_equities,
    research_counts,
):

    security_membership = membership[
        membership["instrument_group"].eq(
            "security"
        )
    ]

    require(
        not security_membership.empty,
        "No security membership observations.",
    )

    latest_session = (
        security_membership[
            "trading_date"
        ].max()
    )

    coverage_columns = [

        *KEY_COLUMNS,

        "observed_sessions",

        "observed_source_files",

    ]

    result = mapping.merge(
        catalogue[coverage_columns],
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )

    require(
        len(result) == len(mapping),
        "Candidate coverage alignment failed.",
    )

    require(
        result["observed_sessions"].notna().all(),
        "Candidate observation coverage missing.",
    )

    result = result.rename(
        columns={
            "canonical_candidate": "symbol",
        }
    )

    result["observed_in_latest_session"] = (
        result["last_observed_date"].eq(
            latest_session
        )
    )

    result["research_pilot_member"] = (
        result["symbol"].isin(
            research_equities
        )
    )

    result["original_research_daily_sessions"] = (
        result["symbol"]
        .map(research_counts)
        .fillna(0)
        .astype(int)
    )

    result["watchlist_selectable"] = True

    result["official_identity_verified"] = False

    result["production_forecast_eligible"] = False

    result["research_status"] = (

        result["research_pilot_member"].map(
            {
                True: "existing_research_pilot",
                False: "not_model_validated",
            }
        )

    )

    result["identity_status"] = (
        "provider_mapping_candidate"
    )

    result["latest_provider_session"] = (
        latest_session
    )

    columns = [

        "symbol",

        "provider_symbol",

        "yahoo_candidate",

        "instrument_class",

        "first_observed_date",

        "last_observed_date",

        "observed_sessions",

        "observed_source_files",

        "latest_provider_session",

        "observed_in_latest_session",

        "research_pilot_member",

        "original_research_daily_sessions",

        "watchlist_selectable",

        "official_identity_verified",

        "production_forecast_eligible",

        "identity_status",

        "research_status",

    ]

    result = (
        result[columns]
        .sort_values("symbol")
        .reset_index(drop=True)
    )

    require(
        result["symbol"].is_unique,
        "Duplicate watchlist symbols.",
    )

    require(
        result["provider_symbol"].is_unique,
        "Duplicate watchlist provider symbols.",
    )

    require(
        set(
            result.loc[
                result["research_pilot_member"],
                "symbol",
            ]
        ) == research_equities,
        "Original research stocks missing from catalogue.",
    )

    require(
        not result["production_forecast_eligible"].any(),
        "Unexpected forecasting approval.",
    )

    require(
        not result["official_identity_verified"].any(),
        "Unexpected official identity approval.",
    )

    print(
        "Watchlist catalogue uniqueness: PASSED"
    )

    print(
        "Research universe separation: PASSED"
    )

    print(
        "Forecast approval restrictions: PASSED"
    )

    return result


# ============================================================
# Versioned catalogue publication
# ============================================================

def publish_catalogue(
    catalogue,
    source_hashes,
):

    identity = {

        "schema_version": SCHEMA_VERSION,

        "source_hashes": source_hashes,

    }

    identity_bytes = json.dumps(
        identity,
        sort_keys=True,
    ).encode("utf-8")

    version_id = hashlib.sha256(
        identity_bytes
    ).hexdigest()[:16]

    version_dir = (
        OUTPUT_DIR
        / version_id
    )

    csv_bytes = catalogue.to_csv(
        index=False,
        lineterminator="\n",
    ).encode("utf-8")

    expected_hash = hashlib.sha256(
        csv_bytes
    ).hexdigest()

    latest_session = str(
        catalogue[
            "latest_provider_session"
        ].iloc[0]
    )

    if version_dir.exists():

        manifest = load_json(
            version_dir
            / "catalogue_manifest.json"
        )

        require(
            manifest["version_identity"] == identity,
            "Existing catalogue identity mismatch.",
        )

        require(
            manifest["catalogue_sha256"]
            == expected_hash,
            "Existing catalogue manifest checksum mismatch.",
        )

        require(
            file_sha256(
                version_dir
                / "watchlist_catalogue.csv"
            ) == expected_hash,
            "Existing catalogue content mismatch.",
        )

        verify_source_hashes(
            source_hashes
        )

        print(
            "Existing watchlist catalogue: VERIFIED"
        )

        print(
            "Duplicate catalogue version: PREVENTED"
        )

        return version_dir, False

    manifest = {

        "version_identity": identity,

        "version_id": version_id,

        "generated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        "catalogue_sha256": expected_hash,

        "candidate_count": len(catalogue),

        "latest_provider_session": latest_session,

        "latest_session_candidates": int(
            catalogue[
                "observed_in_latest_session"
            ].sum()
        ),

        "research_pilot_members": int(
            catalogue[
                "research_pilot_member"
            ].sum()
        ),

        "official_identity_verified": False,

        "expanded_universe_approved": False,

        "production_forecast_eligible": False,

        "live_forecasting_enabled": False,

    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        dir=OUTPUT_DIR
    ) as temporary:

        staging = (
            Path(temporary)
            / "publication"
        )

        staging.mkdir()

        csv_path = (
            staging
            / "watchlist_catalogue.csv"
        )

        csv_path.write_bytes(
            csv_bytes
        )

        save_json(
            manifest,
            staging
            / "catalogue_manifest.json",
        )

        require(
            file_sha256(csv_path)
            == expected_hash,
            "Catalogue publication checksum mismatch.",
        )

        verify_source_hashes(
            source_hashes
        )

        require(
            not version_dir.exists(),
            "Concurrent catalogue publication detected.",
        )

        staging.rename(
            version_dir
        )

    print(
        "New watchlist catalogue: CREATED"
    )

    return version_dir, True


# ============================================================
# Main
# ============================================================

def main():

    heading("DYNAMIC WATCHLIST CATALOGUE")

    heading("CATALOGUE SELF-TESTS")

    run_self_tests()

    heading("SOURCE DATA VALIDATION")

    source_hashes = (
        capture_source_hashes()
    )

    (
        catalogue,
        membership,
        existing_mapping,
        research,
    ) = load_sources()

    validate_membership(
        catalogue,
        membership,
    )

    heading("SYMBOL MAPPING VALIDATION")

    mapping = validate_mapping(
        catalogue,
        existing_mapping,
    )

    heading("RESEARCH COVERAGE")

    (
        research_equities,
        research_counts,
    ) = load_research_coverage(
        research
    )

    heading("BUILDING WATCHLIST CATALOGUE")

    result = build_watchlist_catalogue(
        catalogue,
        mapping,
        membership,
        research_equities,
        research_counts,
    )

    heading("EXISTING RESEARCH STOCKS")

    print(
        result.loc[
            result["research_pilot_member"],
            [
                "symbol",
                "observed_sessions",
                "original_research_daily_sessions",
                "research_status",
            ],
        ].to_string(index=False)
    )

    heading("ADDITIONAL WATCHLIST CANDIDATES")

    print(
        result.loc[
            ~result["research_pilot_member"],
            [
                "symbol",
                "provider_symbol",
                "observed_sessions",
                "research_status",
            ],
        ].head(25).to_string(index=False)
    )

    heading("CATALOGUE PUBLICATION")

    version_dir, created = (
        publish_catalogue(
            result,
            source_hashes,
        )
    )

    verify_source_hashes(
        source_hashes
    )

    heading("FINAL SUMMARY")

    print(
        f"Searchable security candidates: {len(result):,}"
    )

    print(
        "Latest provider session: "
        f"{result['latest_provider_session'].iloc[0]}"
    )

    print(
        "Candidates observed in latest session: "
        f"{result['observed_in_latest_session'].sum():,}"
    )

    print(
        "Existing research pilot members: "
        f"{result['research_pilot_member'].sum()}"
    )

    print(
        "Additional provisional candidates: "
        f"{(~result['research_pilot_member']).sum():,}"
    )

    print(
        f"New catalogue version created: {created}"
    )

    print("Research universe modified: NO")

    print("Active universe modified: NO")

    print("Watchlist configuration modified: NO")

    print("Official identity verification: PENDING")

    print("Expanded model validation: PENDING")

    print("Production approval: NOT GRANTED")

    print("Live forecasting: DISABLED")

    print(
        f"Catalogue version: {version_dir}"
    )

    print(
        "\nDYNAMIC WATCHLIST CATALOGUE: PASSED"
    )


if __name__ == "__main__":
    main()