from __future__ import annotations

import hashlib
import json
import re

from pathlib import Path

import pandas as pd


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "config"

UNIVERSE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "universe"
)

RESEARCH_CONFIG_PATH = (
    CONFIG_DIR / "universe.json"
)

ACTIVE_CONFIG_PATH = (
    CONFIG_DIR / "active_universe.json"
)

CATALOGUE_PATH = (
    UNIVERSE_DIR / "provider_catalogue.csv"
)

INDEX_MAPPING = {
    "NIFTY 50.NSE_IDX": {
        "canonical_symbol": "NIFTY50",
        "yahoo_symbol": "^NSEI",
    },
    "NIFTY BANK.NSE_IDX": {
        "canonical_symbol": "BANKNIFTY",
        "yahoo_symbol": "^NSEBANK",
    },
}

SECURITY_SYMBOL_PATTERN = re.compile(
    r"^[A-Z0-9][A-Z0-9&_-]*$"
)

CANDIDATE_CLASSES = {
    "nse_unqualified_candidate",
    "nse_eq_series_candidate",
}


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
# Provider symbol classification
# ============================================================

def classify_provider_symbol(
    provider_symbol,
    instrument_group,
):

    result = {
        "provider_symbol": provider_symbol,
        "instrument_group": instrument_group,
        "canonical_candidate": None,
        "series": None,
        "exchange": None,
        "instrument_class": "unclassified",
        "yahoo_candidate": None,
        "mapping_status": "unverified",
        "security_type_verified": False,
        "forecast_eligible": False,
    }

    # --------------------------------------------------------
    # Market indices
    # --------------------------------------------------------

    if instrument_group == "index":

        if provider_symbol.endswith(".NSE_IDX"):

            result["exchange"] = "NSE"

            result["instrument_class"] = "market_index"

        if provider_symbol in INDEX_MAPPING:

            index = INDEX_MAPPING[
                provider_symbol
            ]

            result["canonical_candidate"] = (
                index["canonical_symbol"]
            )

            result["yahoo_candidate"] = (
                index["yahoo_symbol"]
            )

            result["mapping_status"] = (
                "configured_index_candidate"
            )

        return result

    # --------------------------------------------------------
    # Security identifiers
    # --------------------------------------------------------

    parts = provider_symbol.split(".")

    if len(parts) == 2:

        symbol, exchange = parts

        series = None

    elif len(parts) == 3:

        symbol, series, exchange = parts

    else:

        result["mapping_status"] = (
            "unrecognized_provider_format"
        )

        return result

    result["exchange"] = exchange

    result["series"] = series

    # --------------------------------------------------------
    # Exchange isolation
    # --------------------------------------------------------

    if exchange != "NSE":

        result["instrument_class"] = (
            "other_exchange_security"
        )

        result["mapping_status"] = (
            "excluded_other_exchange"
        )

        return result

    # --------------------------------------------------------
    # Series filtering
    # --------------------------------------------------------

    if series is not None and series != "EQ":

        result["instrument_class"] = (
            "other_nse_series"
        )

        result["mapping_status"] = (
            "excluded_from_default_candidates"
        )

        return result

    # --------------------------------------------------------
    # Symbol validation
    # --------------------------------------------------------

    if not SECURITY_SYMBOL_PATTERN.fullmatch(symbol):

        result["instrument_class"] = (
            "unrecognized_security_symbol"
        )

        result["mapping_status"] = (
            "manual_review_required"
        )

        return result

    # --------------------------------------------------------
    # Candidate generation
    # --------------------------------------------------------

    if series is None:

        result["instrument_class"] = (
            "nse_unqualified_candidate"
        )

    else:

        result["instrument_class"] = (
            "nse_eq_series_candidate"
        )

    result["canonical_candidate"] = symbol

    result["yahoo_candidate"] = f"{symbol}.NS"

    result["mapping_status"] = (
        "security_mapping_candidate"
    )

    return result


# ============================================================
# Catalogue loading
# ============================================================

def load_catalogue():

    require(
        CATALOGUE_PATH.is_file(),
        "Provider catalogue does not exist.",
    )

    catalogue = pd.read_csv(
        CATALOGUE_PATH,
        keep_default_na=False,
        dtype={
            "provider_symbol": str,
            "instrument_group": str,
        },
    )

    required = [
        "provider_symbol",
        "instrument_group",
        "first_observed_date",
        "last_observed_date",
    ]

    missing = [
        column
        for column in required
        if column not in catalogue.columns
    ]

    require(
        not missing,
        f"Missing catalogue columns: {missing}",
    )

    require(
        not catalogue.empty,
        "Provider catalogue is empty.",
    )

    require(
        not catalogue.duplicated(
            subset=[
                "provider_symbol",
                "instrument_group",
            ]
        ).any(),
        "Duplicate provider catalogue identifiers.",
    )

    require(
        catalogue["provider_symbol"].ne("").all(),
        "Empty provider identifiers detected.",
    )

    require(
        catalogue["instrument_group"].isin(
            ["security", "index"]
        ).all(),
        "Unexpected instrument group.",
    )

    return catalogue


# ============================================================
# Instrument mapping
# ============================================================

def build_symbol_mapping(catalogue):

    records = []

    for row in catalogue.itertuples(index=False):

        record = classify_provider_symbol(
            row.provider_symbol,
            row.instrument_group,
        )

        record["first_observed_date"] = (
            row.first_observed_date
        )

        record["last_observed_date"] = (
            row.last_observed_date
        )

        records.append(record)

    mapping = pd.DataFrame(records)

    candidates = mapping[
        mapping["canonical_candidate"].notna()
    ]

    ambiguous = candidates[
        candidates.duplicated(
            subset=[
                "instrument_group",
                "canonical_candidate",
            ],
            keep=False,
        )
    ]

    mapping.loc[
        ambiguous.index,
        "mapping_status",
    ] = "ambiguous_mapping"

    require(
        len(mapping) == len(catalogue),
        "Mapping changed provider catalogue size.",
    )

    require(
        not mapping["forecast_eligible"].any(),
        "Unverified mapping marked forecast eligible.",
    )

    require(
        not mapping["security_type_verified"].any(),
        "Security type incorrectly marked verified.",
    )

    return mapping


# ============================================================
# Configured equity mapping
# ============================================================

def match_equities(
    mapping,
    symbols,
    universe_name,
):

    records = []

    for symbol in symbols:

        matches = mapping[
            mapping["canonical_candidate"].eq(symbol)
            & mapping["instrument_class"].isin(
                CANDIDATE_CLASSES
            )
        ]

        record = {
            "universe": universe_name,
            "canonical_symbol": symbol,
            "provider_symbol": None,
            "yahoo_candidate": None,
            "series": None,
            "instrument_class": None,
            "candidate_count": len(matches),
            "mapping_status": "not_found",
            "cross_source_verified": False,
            "security_type_verified": False,
        }

        if len(matches) == 1:

            row = matches.iloc[0]

            record["provider_symbol"] = (
                row["provider_symbol"]
            )

            record["yahoo_candidate"] = (
                row["yahoo_candidate"]
            )

            record["series"] = row["series"]

            record["instrument_class"] = (
                row["instrument_class"]
            )

            record["mapping_status"] = (
                "unique_equity_candidate"
                if row["mapping_status"]
                != "ambiguous_mapping"
                else "ambiguous_mapping"
            )

        elif len(matches) > 1:

            record["mapping_status"] = (
                "ambiguous_mapping"
            )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# Configured index mapping
# ============================================================

def match_indices(
    mapping,
    configured_indices,
):

    records = []

    for symbol, yahoo_symbol in configured_indices.items():

        matches = mapping[
            mapping["instrument_class"].eq(
                "market_index"
            )
            & mapping["canonical_candidate"].eq(
                symbol
            )
        ]

        record = {
            "canonical_symbol": symbol,
            "provider_symbol": None,
            "yahoo_candidate": yahoo_symbol,
            "candidate_count": len(matches),
            "mapping_status": "not_found",
            "cross_source_verified": False,
        }

        if len(matches) == 1:

            row = matches.iloc[0]

            require(
                row["yahoo_candidate"] == yahoo_symbol,
                f"Conflicting index mapping: {symbol}",
            )

            record["provider_symbol"] = (
                row["provider_symbol"]
            )

            record["mapping_status"] = (
                "unique_index_candidate"
                if row["mapping_status"]
                != "ambiguous_mapping"
                else "ambiguous_mapping"
            )

        elif len(matches) > 1:

            record["mapping_status"] = (
                "ambiguous_mapping"
            )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# Mapping self-tests
# ============================================================

def run_self_tests():

    standard = classify_provider_symbol(
        "RELIANCE.NSE",
        "security",
    )

    require(
        standard["canonical_candidate"] == "RELIANCE",
        "Unqualified NSE symbol parsing failed.",
    )

    require(
        standard["series"] is None,
        "Unspecified series incorrectly inferred.",
    )

    require(
        standard["yahoo_candidate"] == "RELIANCE.NS",
        "Yahoo candidate generation failed.",
    )

    explicit = classify_provider_symbol(
        "TCS.EQ.NSE",
        "security",
    )

    require(
        explicit["canonical_candidate"] == "TCS",
        "Explicit EQ series parsing failed.",
    )

    require(
        explicit["series"] == "EQ",
        "Explicit series preservation failed.",
    )

    special = classify_provider_symbol(
        "M&M.NSE",
        "security",
    )

    require(
        special["canonical_candidate"] == "M&M",
        "Special-character symbol parsing failed.",
    )

    etf_candidate = classify_provider_symbol(
        "ABSLBANETF.NSE",
        "security",
    )

    require(
        not etf_candidate["security_type_verified"],
        "Unqualified symbol type incorrectly verified.",
    )

    require(
        not etf_candidate["forecast_eligible"],
        "Unverified instrument incorrectly approved.",
    )

    other_series = classify_provider_symbol(
        "TEST.BE.NSE",
        "security",
    )

    require(
        other_series["canonical_candidate"] is None,
        "Other series exclusion failed.",
    )

    bond = classify_provider_symbol(
        "0MOFSL27.N3.NSE",
        "security",
    )

    require(
        bond["canonical_candidate"] is None,
        "Non-default series exclusion failed.",
    )

    foreign = classify_provider_symbol(
        "TEST.BSE",
        "security",
    )

    require(
        foreign["canonical_candidate"] is None,
        "Exchange isolation failed.",
    )

    malformed = classify_provider_symbol(
        "UNKNOWN",
        "security",
    )

    require(
        malformed["canonical_candidate"] is None,
        "Unknown symbol exclusion failed.",
    )

    index = classify_provider_symbol(
        "NIFTY BANK.NSE_IDX",
        "index",
    )

    require(
        index["canonical_candidate"] == "BANKNIFTY",
        "Index mapping failed.",
    )

    ambiguous_catalogue = pd.DataFrame(
        {
            "provider_symbol": [
                "TEST.NSE",
                "TEST.EQ.NSE",
            ],
            "instrument_group": [
                "security",
                "security",
            ],
            "first_observed_date": [
                "2026-12-11",
                "2026-12-11",
            ],
            "last_observed_date": [
                "2026-12-11",
                "2026-12-11",
            ],
        }
    )

    ambiguous_mapping = build_symbol_mapping(
        ambiguous_catalogue
    )

    require(
        ambiguous_mapping["mapping_status"].eq(
            "ambiguous_mapping"
        ).all(),
        "Ambiguous mapping detection failed.",
    )

    print("Unqualified NSE symbol parsing: PASSED")
    print("Explicit EQ series parsing: PASSED")
    print("Unspecified series preservation: PASSED")
    print("Special-character symbol parsing: PASSED")
    print("Unverified instrument protection: PASSED")
    print("Other NSE series exclusion: PASSED")
    print("Exchange isolation: PASSED")
    print("Unknown symbol exclusion: PASSED")
    print("Index symbol mapping: PASSED")
    print("Ambiguous mapping detection: PASSED")


# ============================================================
# Main
# ============================================================

def main():

    heading("INSTRUMENT CLASSIFICATION AND SYMBOL MAPPING")

    protected_paths = [
        RESEARCH_CONFIG_PATH,
        ACTIVE_CONFIG_PATH,
        CATALOGUE_PATH,
    ]

    original_hashes = {
        path: file_sha256(path)
        for path in protected_paths
    }

    research = load_json(
        RESEARCH_CONFIG_PATH
    )

    active = load_json(
        ACTIVE_CONFIG_PATH
    )

    heading("SYMBOL MAPPING SELF-TESTS")

    run_self_tests()

    heading("PROVIDER CATALOGUE CLASSIFICATION")

    catalogue = load_catalogue()

    mapping = build_symbol_mapping(
        catalogue
    )

    class_counts = (
        mapping["instrument_class"]
        .value_counts()
    )

    print(class_counts.to_string())

    print("\nSECURITY SERIES DISTRIBUTION")

    securities = mapping[
        mapping["instrument_group"].eq("security")
    ]

    print(
        securities["series"]
        .fillna("UNSPECIFIED")
        .value_counts()
        .head(20)
        .to_string()
    )

    heading("RESEARCH EQUITY MAPPING")

    research_mapping = match_equities(
        mapping,
        research["equities"],
        "research",
    )

    display_columns = [
        "canonical_symbol",
        "provider_symbol",
        "yahoo_candidate",
        "mapping_status",
    ]

    print(
        research_mapping[
            display_columns
        ].to_string(index=False)
    )

    heading("ACTIVE EQUITY MAPPING")

    active_mapping = match_equities(
        mapping,
        active["equities"],
        "active",
    )

    print(
        active_mapping[
            display_columns
        ].to_string(index=False)
    )

    heading("REQUIRED INDEX MAPPING")

    index_mapping = match_indices(
        mapping,
        research["indices"],
    )

    print(
        index_mapping[
            display_columns
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # Candidate NSE instruments
    # --------------------------------------------------------

    equity_candidates = mapping[
        mapping["instrument_class"].isin(
            CANDIDATE_CLASSES
        )
        & mapping["mapping_status"].eq(
            "security_mapping_candidate"
        )
    ].copy()

    require(
        not equity_candidates[
            "canonical_candidate"
        ].duplicated().any(),
        "Ambiguous security candidates not excluded.",
    )

    require(
        not equity_candidates[
            "forecast_eligible"
        ].any(),
        "Unverified candidate approved for forecasting.",
    )

    heading("CANDIDATE SECURITY SAMPLE")

    print(
        equity_candidates[
            [
                "provider_symbol",
                "canonical_candidate",
                "series",
                "yahoo_candidate",
                "instrument_class",
            ]
        ].head(25).to_string(index=False)
    )

    # --------------------------------------------------------
    # Coverage statistics
    # --------------------------------------------------------

    research_matched = int(
        research_mapping["mapping_status"]
        .eq("unique_equity_candidate")
        .sum()
    )

    active_matched = int(
        active_mapping["mapping_status"]
        .eq("unique_equity_candidate")
        .sum()
    )

    index_matched = int(
        index_mapping["mapping_status"]
        .eq("unique_index_candidate")
        .sum()
    )

    unqualified_count = int(
        mapping["instrument_class"]
        .eq("nse_unqualified_candidate")
        .sum()
    )

    explicit_eq_count = int(
        mapping["instrument_class"]
        .eq("nse_eq_series_candidate")
        .sum()
    )

    other_series_count = int(
        mapping["instrument_class"]
        .eq("other_nse_series")
        .sum()
    )

    ambiguous_count = int(
        mapping["mapping_status"]
        .eq("ambiguous_mapping")
        .sum()
    )

    heading("SOURCE INTEGRITY")

    for path, original_hash in original_hashes.items():

        require(
            file_sha256(path) == original_hash,
            f"Protected source modified: {path}",
        )

    print("Research configuration: UNCHANGED")
    print("Active configuration: UNCHANGED")
    print("Provider catalogue: UNCHANGED")

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    heading("SAVING SYMBOL MAPPING RESULTS")

    configured_mapping = pd.concat(
        [
            research_mapping,
            active_mapping,
        ],
        ignore_index=True,
    )

    save_csv(
        mapping,
        UNIVERSE_DIR / "instrument_mapping.csv",
    )

    save_csv(
        equity_candidates,
        UNIVERSE_DIR / "equity_candidates.csv",
    )

    save_csv(
        configured_mapping,
        UNIVERSE_DIR / "configured_equity_mapping.csv",
    )

    save_csv(
        index_mapping,
        UNIVERSE_DIR / "required_index_mapping.csv",
    )

    manifest = {
        "version": 2,
        "generated_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "provider_catalogue_records": len(catalogue),
        "instrument_mapping_records": len(mapping),
        "unqualified_nse_candidates": unqualified_count,
        "explicit_eq_series_candidates": explicit_eq_count,
        "potential_equity_candidates": len(
            equity_candidates
        ),
        "other_nse_series": other_series_count,
        "ambiguous_mappings": ambiguous_count,
        "classification_counts": {
            str(key): int(value)
            for key, value in class_counts.items()
        },
        "research_equities": len(
            research["equities"]
        ),
        "research_equity_candidates_matched": (
            research_matched
        ),
        "active_equities": len(
            active["equities"]
        ),
        "active_equity_candidates_matched": (
            active_matched
        ),
        "required_indices": len(
            research["indices"]
        ),
        "index_candidates_matched": index_matched,
        "unspecified_series_inferred_as_eq": False,
        "cross_source_mapping_verified": False,
        "full_security_master_verified": False,
        "expanded_universe_approved": False,
        "live_forecasting_enabled": False,
        "original_sources_unchanged": True,
    }

    save_json(
        manifest,
        UNIVERSE_DIR / "symbol_mapping_manifest.json",
    )

    print("instrument_mapping.csv: saved")
    print("equity_candidates.csv: saved")
    print("configured_equity_mapping.csv: saved")
    print("required_index_mapping.csv: saved")
    print("symbol_mapping_manifest.json: saved")

    heading("FINAL SUMMARY")

    print(
        "Provider identifiers classified: "
        f"{len(mapping):,}"
    )

    print(
        "Unqualified NSE candidates: "
        f"{unqualified_count:,}"
    )

    print(
        "Explicit EQ-series candidates: "
        f"{explicit_eq_count:,}"
    )

    print(
        "Other NSE series identifiers: "
        f"{other_series_count:,}"
    )

    print(
        "Unique security mapping candidates: "
        f"{len(equity_candidates):,}"
    )

    print(
        "Ambiguous mappings: "
        f"{ambiguous_count:,}"
    )

    print(
        "Research equity candidates matched: "
        f"{research_matched}/{len(research['equities'])}"
    )

    print(
        "Active equity candidates matched: "
        f"{active_matched}/{len(active['equities'])}"
    )

    print(
        "Required index candidates matched: "
        f"{index_matched}/{len(research['indices'])}"
    )

    print("Unspecified series inferred as EQ: NO")
    print("Cross-source identity verification: PENDING")
    print("Official security classification: PENDING")
    print("Expanded universe approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(
        "\nINSTRUMENT CLASSIFICATION AND SYMBOL MAPPING: PASSED"
    )


if __name__ == "__main__":
    main()