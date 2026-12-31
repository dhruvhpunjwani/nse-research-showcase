from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingestion.watchlist_manager import (
    load_current_catalogue,
)

from src.ingestion import watchlist_catalogue


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = watchlist_catalogue.PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data/raw/nse/security_master"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/universe/security_master"
)

SCHEMA_VERSION = 2

SECURITY_FILES = {
    "EQUITY_L.csv": "equity_segment",
    "eq_etfseclist.csv": "etf",
    "SME_EQUITY_L.csv": "sme",
    "INVITS_L.csv": "invit",
    "REITS_L.csv": "reit",
    "mf_close-end.csv": "closed_end_mf",
}

ACTIVE_FILE = "List_of_Active_Securities_CM_DEBT.csv"

HISTORY_FILES = [
    "symbolchange.csv",
    "namechange.csv",
]

ALL_FILES = [
    *SECURITY_FILES,
    ACTIVE_FILE,
    *HISTORY_FILES,
]

ISIN_PATTERN = re.compile(
    r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$"
)

MARKET_LOT_FOOTER_PATTERN = re.compile(
    r"^Note\s*:\s*The Market lot is updated "
    r"as on the date of listing",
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


def normalize_header(value):

    return re.sub(
        r"[^A-Z0-9]",
        "",
        value.strip().upper(),
    )


def normalize_symbol(value):

    return value.strip().upper()


def join_unique(values):

    return " | ".join(
        sorted({
            str(value)
            for value in values
            if str(value)
        })
    )


def parse_date(value):

    value = value.strip()

    for date_format in [
        "%d-%b-%Y",
        "%d-%b-%y",
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
    ]:

        try:

            return datetime.strptime(
                value,
                date_format,
            ).date().isoformat()

        except ValueError:

            continue

    return ""


# ============================================================
# ISIN validation
# ============================================================

def valid_isin(value):

    value = value.strip().upper()

    if not ISIN_PATTERN.fullmatch(value):

        return False

    expanded = "".join(
        str(ord(character) - 55)
        if character.isalpha()
        else character
        for character in value
    )

    total = 0

    for position, character in enumerate(
        reversed(expanded)
    ):

        digit = int(character)

        if position % 2 == 1:

            digit *= 2

        total += digit // 10 + digit % 10

    return total % 10 == 0


# ============================================================
# Reference CSV ingestion
# ============================================================

def read_reference_csv(path):

    require(
        path.is_file(),
        f"Reference file missing: {path}",
    )

    raw = path.read_bytes()

    try:

        decoded = raw.decode("utf-8-sig")
        encoding = "utf-8-sig"

    except UnicodeDecodeError:

        decoded = raw.decode("cp1252")
        encoding = "cp1252"

    reader = csv.reader(
        io.StringIO(decoded),
        strict=True,
    )

    headers = [
        normalize_header(value)
        for value in next(reader)
    ]

    named_headers = [
        value
        for value in headers
        if value
    ]

    require(
        len(named_headers)
        == len(set(named_headers)),
        f"Duplicate normalized headers: {path.name}",
    )

    records = []

    blank_rows = 0

    footer_rows = 0

    repaired_records = 0

    for row in reader:

        line_number = reader.line_num

        values = [
            value.strip()
            for value in row
        ]

        # Ignore completely blank records.

        if not any(values):

            blank_rows += 1

            continue

        # Exclude recognized NSE market-lot footnotes.

        if path.name in {
            "INVITS_L.csv",
            "REITS_L.csv",
        }:

            if (
                values
                and MARKET_LOT_FOOTER_PATTERN.match(
                    values[0]
                )
                and not any(values[1:])
            ):

                footer_rows += 1

                print(
                    f"Recognized NSE footnote excluded: "
                    f"{path.name}, line {line_number}"
                )

                continue

        # Recover the narrowly defined split-record
        # structure observed in the active reference file.

        if (
            path.name == ACTIVE_FILE
            and len(headers) == 4
            and len(values) == 2
            and values[0].isdigit()
            and bool(values[1])
        ):

            continuation = next(
                reader,
                None,
            )

            require(
                continuation is not None,
                f"Missing continuation after "
                f"line {line_number}: {path.name}",
            )

            continuation = [
                value.strip()
                for value in continuation
            ]

            require(
                reader.line_num == line_number + 1,
                "Unexpected continuation line position.",
            )

            require(
                len(continuation) == 3,
                "Unexpected continuation field count.",
            )

            require(
                continuation[0].startswith("-"),
                "Unrecognized company-name continuation.",
            )

            require(
                valid_isin(continuation[1]),
                "Invalid ISIN in split reference record.",
            )

            require(
                bool(continuation[2]),
                "Missing instrument type in continuation.",
            )

            values = [
                values[0],
                values[1] + " " + continuation[0],
                continuation[1],
                continuation[2],
            ]

            repaired_records += 1

            print(
                f"Split reference record recovered: "
                f"{path.name}, lines "
                f"{line_number}-{reader.line_num}"
            )

            print(
                f"  ISIN: {values[2]}"
            )

        # All other records must retain strict field counts.

        require(
            len(values) == len(headers),
            f"Unexpected field count in "
            f"{path.name}, line {line_number}",
        )

        record = {}

        for header, value in zip(
            headers,
            values,
        ):

            if not header:

                require(
                    not value,
                    f"Unexpected unnamed-column value: "
                    f"{path.name}",
                )

                continue

            record[header] = value

        records.append(record)

    require(
        bool(records),
        f"Empty reference file: {path.name}",
    )

    frame = pd.DataFrame(
        records,
        columns=named_headers,
    )

    print(
        f"{path.name}: "
        f"{len(frame):,} records, "
        f"{blank_rows} blank rows removed, "
        f"{footer_rows} recognized footnotes excluded, "
        f"{repaired_records} split records recovered, "
        f"encoding={encoding}"
    )

    return frame


def require_columns(frame, columns, filename):

    missing = set(columns) - set(frame.columns)

    require(
        not missing,
        f"Missing columns in {filename}: "
        f"{sorted(missing)}",
    )


# ============================================================
# Normalize official security listings
# ============================================================

def normalize_security_reference(
    path,
    category,
    snapshot_date,
):

    frame = read_reference_csv(path)

    name_column = (
        "SECURITYNAME"
        if category == "etf"
        else "NAMEOFCOMPANY"
    )

    required = [
        "SYMBOL",
        name_column,
        "ISINNUMBER",
        "DATEOFLISTING",
    ]

    if category != "etf":

        required.append("SERIES")

    require_columns(
        frame,
        required,
        path.name,
    )

    result = pd.DataFrame({

        "symbol": (
            frame["SYMBOL"]
            .map(normalize_symbol)
        ),

        "official_name": frame[name_column],

        "official_isin": (
            frame["ISINNUMBER"]
            .str.strip()
            .str.upper()
        ),

        "listing_date_raw": (
            frame["DATEOFLISTING"]
        ),

        "listing_date": (
            frame["DATEOFLISTING"]
            .map(parse_date)
        ),

        "reference_category": category,

        "source_file": path.name,

    })

    if "SERIES" in frame.columns:

        result["official_series"] = (
            frame["SERIES"]
            .str.strip()
            .str.upper()
        )

    else:

        result["official_series"] = ""

    if "ETFUNDERLYING" in frame.columns:

        result["etf_underlying_type"] = (
            frame["ETFUNDERLYING"]
        )

    else:

        result["etf_underlying_type"] = ""

    result["isin_valid"] = (

        result["official_isin"]
        .map(valid_isin)

    )

    result["listing_date_valid"] = (
        result["listing_date"].ne("")
        & result["listing_date"].le(
            snapshot_date.isoformat()
        )
    )

    result["identity_fields_valid"] = (
        result["symbol"].ne("")
        & result["official_name"].ne("")
        & result["isin_valid"]
    )

    print(
        f"  Invalid ISINs: "
        f"{(~result['isin_valid']).sum():,}"
    )

    print(
        f"  Listing dates requiring review: "
        f"{(~result['listing_date_valid']).sum():,}"
    )

    return result


def build_security_master(
    directory,
    snapshot_date,
):

    frames = [

        normalize_security_reference(
            directory / filename,
            category,
            snapshot_date,
        )

        for filename, category
        in SECURITY_FILES.items()

    ]

    master = pd.concat(
        frames,
        ignore_index=True,
    )

    duplicates = int(
        master.duplicated().sum()
    )

    master = (
        master.drop_duplicates()
        .sort_values([
            "symbol",
            "official_isin",
            "reference_category",
            "official_series",
            "source_file",
        ])
        .reset_index(drop=True)
    )

    print(
        f"Exact duplicate reference rows removed: "
        f"{duplicates}"
    )

    print(
        f"Normalized security records: "
        f"{len(master):,}"
    )

    return master


# ============================================================
# Active securities CM and Debt reference
# ============================================================

def load_active_reference(directory):

    frame = read_reference_csv(
        directory / ACTIVE_FILE
    )

    require_columns(
        frame,
        [
            "COMPANYNAME",
            "ISIN",
            "INSTRUMENTTYPE",
        ],
        ACTIVE_FILE,
    )

    active = pd.DataFrame({

        "official_name": (
            frame["COMPANYNAME"]
        ),

        "official_isin": (
            frame["ISIN"]
            .str.strip()
            .str.upper()
        ),

        "instrument_type": (
            frame["INSTRUMENTTYPE"]
            .str.strip()
            .str.upper()
        ),

    })

    active["isin_valid"] = (
        active["official_isin"]
        .map(valid_isin)
    )

    active["identity_fields_valid"] = (
        active["official_name"].ne("")
        & active["instrument_type"].ne("")
        & active["isin_valid"]
    )

    active = (
        active.drop_duplicates()
        .sort_values([
            "official_isin",
            "instrument_type",
            "official_name",
        ])
        .reset_index(drop=True)
    )

    print(
        f"Active security records: {len(active):,}"
    )

    print(
        "Active-reference invalid ISINs: "
        f"{(~active['isin_valid']).sum():,}"
    )

    print("\nOfficial instrument types")

    print(
        active["instrument_type"]
        .value_counts()
        .to_string()
    )

    return active


# ============================================================
# Historical security changes
# ============================================================

def load_change_history(directory):

    symbol_frame = read_reference_csv(
        directory / "symbolchange.csv"
    )

    name_frame = read_reference_csv(
        directory / "namechange.csv"
    )

    require_columns(
        symbol_frame,
        [
            "NAMEOFTHECOMPANY",
            "OLDSYMBOL",
            "NEWSYMBOL",
            "EFFECTIVEDATE",
        ],
        "symbolchange.csv",
    )

    require_columns(
        name_frame,
        [
            "SYMBOL",
            "OLDNAMEOFTHECOMPANY",
            "NEWNAMEOFTHECOMPANY",
            "EFFECTIVEDATE",
        ],
        "namechange.csv",
    )

    symbols = pd.DataFrame({

        "company_name": (
            symbol_frame["NAMEOFTHECOMPANY"]
        ),

        "old_symbol": (
            symbol_frame["OLDSYMBOL"]
            .map(normalize_symbol)
        ),

        "new_symbol": (
            symbol_frame["NEWSYMBOL"]
            .map(normalize_symbol)
        ),

        "effective_date_raw": (
            symbol_frame["EFFECTIVEDATE"]
        ),

        "effective_date": (
            symbol_frame["EFFECTIVEDATE"]
            .map(parse_date)
        ),

    })

    names = pd.DataFrame({

        "symbol": (
            name_frame["SYMBOL"]
            .map(normalize_symbol)
        ),

        "old_company_name": (
            name_frame["OLDNAMEOFTHECOMPANY"]
        ),

        "new_company_name": (
            name_frame["NEWNAMEOFTHECOMPANY"]
        ),

        "effective_date_raw": (
            name_frame["EFFECTIVEDATE"]
        ),

        "effective_date": (
            name_frame["EFFECTIVEDATE"]
            .map(parse_date)
        ),

    })

    symbols = (
        symbols.drop_duplicates()
        .sort_values([
            "effective_date",
            "old_symbol",
            "new_symbol",
        ])
        .reset_index(drop=True)
    )

    names = (
        names.drop_duplicates()
        .sort_values([
            "effective_date",
            "symbol",
        ])
        .reset_index(drop=True)
    )

    print(
        f"Historical symbol changes: "
        f"{len(symbols):,}"
    )

    print(
        f"Historical name changes: "
        f"{len(names):,}"
    )

    print(
        "Automatic historical remapping: DISABLED"
    )

    return symbols, names


# ============================================================
# Official symbol identity resolution
# ============================================================

def resolve_identity(rows):

    result = {

        "official_match_status": "not_found",

        "official_symbol_match": False,

        "security_classification": "unclassified",

        "official_name": "",

        "official_isin": "",

        "official_series": "",

        "official_listing_date": "",

        "official_reference_sources": "",

        "official_reference_categories": "",

        "listing_date_review_required": False,

    }

    if rows.empty:

        return result

    result["official_reference_sources"] = (
        join_unique(rows["source_file"])
    )

    result["official_reference_categories"] = (
        join_unique(rows["reference_category"])
    )

    if not rows["identity_fields_valid"].all():

        result["official_match_status"] = (
            "reference_fields_require_review"
        )

        return result

    isins = set(
        rows["official_isin"]
    )

    if len(isins) != 1:

        result["official_match_status"] = (
            "ambiguous_isin"
        )

        return result

    categories = set(
        rows["reference_category"]
    )

    specific = categories - {
        "equity_segment"
    }

    if len(specific) > 1:

        result["official_match_status"] = (
            "conflicting_security_classification"
        )

        return result

    if specific:

        classification = next(iter(specific))

        selected = rows[
            rows["reference_category"].eq(
                classification
            )
        ]

    else:

        classification = "equity_segment"
        selected = rows

    series = {
        value
        for value in selected["official_series"]
        if value
    }

    listing_dates = {
        value
        for value in selected["listing_date"]
        if value
    }

    result.update({

        "official_match_status": (
            "unique_symbol_isin_match"
        ),

        "official_symbol_match": True,

        "official_name": (
            join_unique(selected["official_name"])
        ),

        "official_isin": next(iter(isins)),

        "official_series": join_unique(series),

        "official_listing_date": (
            join_unique(listing_dates)
        ),

        "listing_date_review_required": (
            len(listing_dates) != 1
            or not selected[
                "listing_date_valid"
            ].all()
        ),

    })

    if classification == "equity_segment":

        if series == {"EQ"}:

            classification = (
                "main_board_eq_candidate"
            )

        else:

            classification = (
                "other_equity_series"
            )

    result["security_classification"] = (
        classification
    )

    return result


# ============================================================
# Active reference resolution by ISIN
# ============================================================

def resolve_active_reference(
    isin,
    active_groups,
):

    result = {

        "active_reference_status": (
            "not_assessed"
        ),

        "active_reference_match": False,

        "official_instrument_type": "",

        "active_reference_company_names": "",

    }

    if not isin:

        return result

    if isin not in active_groups:

        result["active_reference_status"] = (
            "isin_not_found"
        )

        return result

    records = active_groups[isin]

    if not records[
        "identity_fields_valid"
    ].all():

        result["active_reference_status"] = (
            "reference_fields_require_review"
        )

        return result

    types = set(
        records["instrument_type"]
    )

    result["official_instrument_type"] = (
        join_unique(types)
    )

    result["active_reference_company_names"] = (
        join_unique(records["official_name"])
    )

    if len(types) != 1:

        result["active_reference_status"] = (
            "conflicting_instrument_types"
        )

        return result

    result["active_reference_status"] = (
        "unique_isin_type_match"
    )

    result["active_reference_match"] = True

    return result


# ============================================================
# Provider candidate reconciliation
# ============================================================

def reconcile_candidates(
    catalogue,
    master,
    active,
    symbol_changes,
    name_changes,
):

    symbol_groups = {

        symbol: rows

        for symbol, rows in master.groupby(
            "symbol",
            sort=False,
        )

    }

    active_groups = {

        isin: rows

        for isin, rows in active.groupby(
            "official_isin",
            sort=False,
        )

    }

    old_symbols = set(
        symbol_changes["old_symbol"]
    )

    new_symbols = set(
        symbol_changes["new_symbol"]
    )

    changed_names = set(
        name_changes["symbol"]
    )

    empty = master.iloc[0:0]

    records = []

    for candidate in catalogue.to_dict(
        orient="records"
    ):

        symbol = candidate["symbol"]

        identity = resolve_identity(
            symbol_groups.get(
                symbol,
                empty,
            )
        )

        active_identity = (
            resolve_active_reference(
                identity["official_isin"],
                active_groups,
            )
        )

        observed_latest = (
            str(
                candidate[
                    "observed_in_latest_session"
                ]
            ).lower() == "true"
        )

        research_member = (
            str(
                candidate["research_pilot_member"]
            ).lower() == "true"
        )

        provider_parts = (
            candidate["provider_symbol"].split(".")
        )

        explicit_series = (
            provider_parts[1]
            if len(provider_parts) == 3
            else ""
        )

        series_consistent = (
            not explicit_series
            or explicit_series
            == identity["official_series"]
        )

        result = {

            **candidate,

            **identity,

            **active_identity,

            "observed_in_latest_session": (
                observed_latest
            ),

            "research_pilot_member": (
                research_member
            ),

            "historical_old_symbol": (
                symbol in old_symbols
            ),

            "historical_new_symbol": (
                symbol in new_symbols
            ),

            "historical_name_change": (
                symbol in changed_names
            ),

            "provider_series_consistent": (
                series_consistent
            ),

            "official_identity_verified": False,

            "cross_provider_identity_verified": False,

            "production_forecast_eligible": False,

        }

        result["readiness_assessment_candidate"] = (

            identity["official_symbol_match"]

            and identity[
                "security_classification"
            ] == "main_board_eq_candidate"

            and active_identity[
                "active_reference_match"
            ]

            and active_identity[
                "official_instrument_type"
            ] == "EQUITY"

            and series_consistent

            and observed_latest

            and not identity[
                "listing_date_review_required"
            ]

        )

        records.append(result)

    reconciled = (
        pd.DataFrame(records)
        .sort_values("symbol")
        .reset_index(drop=True)
    )

    require(
        len(reconciled) == len(catalogue),
        "Candidate reconciliation changed row count.",
    )

    require(
        reconciled["symbol"].is_unique,
        "Duplicate reconciled symbols.",
    )

    require(
        not reconciled[
            "production_forecast_eligible"
        ].any(),
        "Unexpected production forecast approval.",
    )

    require(
        not reconciled[
            "cross_provider_identity_verified"
        ].any(),
        "Cross-provider identity incorrectly approved.",
    )

    print("Candidate alignment: PASSED")

    print("Candidate uniqueness: PASSED")

    print("Forecast approval isolation: PASSED")

    return reconciled


# ============================================================
# Self-tests
# ============================================================

def run_self_tests():

    require(
        valid_isin("INE144J01027"),
        "Valid ISIN rejected.",
    )

    require(
        not valid_isin("INE144J01028"),
        "Invalid ISIN checksum accepted.",
    )

    require(
        parse_date("06-OCT-2008")
        == "2008-10-06",
        "Long date format parsing failed.",
    )

    require(
        parse_date("08-Jan-02")
        == "2002-01-08",
        "Short date format parsing failed.",
    )

    require(
        normalize_header("NAME_OF_COMPANY")
        == "NAMEOFCOMPANY",
        "Header normalization failed.",
    )

    fixture = pd.DataFrame([

        {
            "official_isin": "INE144J01027",
            "official_name": "Synthetic Test",
            "instrument_type": "EQUITY",
            "identity_fields_valid": True,
        },

        {
            "official_isin": "INE144J01027",
            "official_name": "Synthetic Test",
            "instrument_type": "DEBT",
            "identity_fields_valid": True,
        },

    ])

    result = resolve_active_reference(
        "INE144J01027",
        {
            "INE144J01027": fixture,
        },
    )

    require(
        result["active_reference_status"]
        == "conflicting_instrument_types",
        "Instrument type conflict not detected.",
    )

    require(
        not result["active_reference_match"],
        "Conflicting ISIN type incorrectly approved.",
    )

    # Test recovery and footer exclusion using
    # isolated temporary files.

    with tempfile.TemporaryDirectory() as temporary:

        directory = Path(temporary)

        split_path = directory / ACTIVE_FILE

        split_path.write_text(
            "Sr.No.,Company Name,ISIN,Instrument Type\n"
            "1,Synthetic Security\n"
            "- Continuation,INE144J01027,Equity\n",
            encoding="utf-8",
        )

        split_frame = read_reference_csv(
            split_path
        )

        require(
            len(split_frame) == 1,
            "Split-record recovery count incorrect.",
        )

        require(
            split_frame["COMPANYNAME"].iloc[0]
            == "Synthetic Security - Continuation",
            "Split-record company name recovery failed.",
        )

        footer_path = (
            directory / "REITS_L.csv"
        )

        footer_path.write_text(
            "SYMBOL,NAME OF COMPANY,SERIES\n"
            "TESTREIT,Synthetic REIT,RR\n"
            ",,\n"
            '"Note: The Market lot is updated as on '
            'the date of listing",,\n',
            encoding="utf-8",
        )

        footer_frame = read_reference_csv(
            footer_path
        )

        require(
            len(footer_frame) == 1,
            "Recognized footer exclusion failed.",
        )

        require(
            footer_frame["SYMBOL"].iloc[0]
            == "TESTREIT",
            "Valid security lost during footer exclusion.",
        )

    print("ISIN check-digit validation: PASSED")

    print("Mixed date formats: PASSED")

    print("Header normalization: PASSED")

    print("Instrument classification conflict: PASSED")

    print("Split-record recovery: PASSED")

    print("Recognized NSE footnote exclusion: PASSED")

    print("Synthetic test isolation: PASSED")


# ============================================================
# Versioned result publication
# ============================================================

def publish_results(
    frames,
    source_hashes,
    snapshot_date,
    catalogue_version,
):

    identity = {

        "schema_version": SCHEMA_VERSION,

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

    directory = OUTPUT_DIR / version_id

    payloads = {}

    output_hashes = {}

    for filename, frame in frames.items():

        payload = frame.to_csv(
            index=False,
            lineterminator="\n",
        ).encode("utf-8")

        payloads[filename] = payload

        output_hashes[filename] = (
            hashlib.sha256(payload)
            .hexdigest()
        )

    if directory.exists():

        manifest = watchlist_catalogue.load_json(
            directory
            / "security_master_manifest.json"
        )

        require(
            manifest["version_identity"] == identity,
            "Existing security master identity mismatch.",
        )

        require(
            manifest["output_hashes"] == output_hashes,
            "Existing output manifest mismatch.",
        )

        for filename, digest in output_hashes.items():

            require(
                watchlist_catalogue.file_sha256(
                    directory / filename
                ) == digest,
                f"Existing output corrupted: {filename}",
            )

        watchlist_catalogue.verify_source_hashes(
            source_hashes
        )

        print("Existing security master: VERIFIED")

        print("Duplicate master version: PREVENTED")

        return directory, False

    manifest = {

        "version_identity": identity,

        "version_id": version_id,

        "generated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        "output_hashes": output_hashes,

        "row_counts": {

            filename: len(frame)

            for filename, frame in frames.items()

        },

        "historical_membership_verified": False,

        "cross_provider_identity_verified": False,

        "expanded_universe_approved": False,

        "production_model_approved": False,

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

        for filename, payload in payloads.items():

            path = staging / filename

            path.write_bytes(payload)

            require(
                watchlist_catalogue.file_sha256(path)
                == output_hashes[filename],
                f"Publication checksum mismatch: "
                f"{filename}",
            )

        watchlist_catalogue.save_json(
            manifest,
            staging
            / "security_master_manifest.json",
        )

        watchlist_catalogue.verify_source_hashes(
            source_hashes
        )

        require(
            not directory.exists(),
            "Concurrent publication detected.",
        )

        staging.rename(directory)

    print("New security master version: CREATED")

    return directory, True


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Versioned NSE security master "
            "and provider candidate reconciliation."
        )
    )

    parser.add_argument(
        "--snapshot-date",
        type=date.fromisoformat,
        required=True,
    )

    args = parser.parse_args()

    snapshot_date = args.snapshot_date

    source_directory = (
        RAW_DIR / snapshot_date.isoformat()
    )

    heading("OFFICIAL NSE SECURITY MASTER")

    print(
        f"Reference retrieval date: {snapshot_date}"
    )

    heading("SELF-TESTS")

    run_self_tests()

    heading("PROVIDER CATALOGUE VALIDATION")

    catalogue, catalogue_version = (
        load_current_catalogue()
    )

    source_hashes = (
        watchlist_catalogue.capture_source_hashes()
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
        "Catalogue sources changed during loading.",
    )

    paths = [

        source_directory / filename

        for filename in ALL_FILES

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
            f"Missing reference source: {path}",
        )

        source_hashes[
            path.relative_to(
                PROJECT_ROOT
            ).as_posix()
        ] = watchlist_catalogue.file_sha256(path)

    heading("OFFICIAL SECURITY LISTINGS")

    master = build_security_master(
        source_directory,
        snapshot_date,
    )

    heading("ACTIVE SECURITIES CM AND DEBT")

    active = load_active_reference(
        source_directory
    )

    heading("HISTORICAL SECURITY CHANGES")

    symbol_changes, name_changes = (
        load_change_history(
            source_directory
        )
    )

    heading("PROVIDER IDENTITY RECONCILIATION")

    reconciled = reconcile_candidates(
        catalogue,
        master,
        active,
        symbol_changes,
        name_changes,
    )

    heading("OFFICIAL SYMBOL MATCH STATUS")

    print(
        reconciled["official_match_status"]
        .value_counts()
        .to_string()
    )

    heading("OFFICIAL SECURITY CLASSIFICATIONS")

    print(
        reconciled["security_classification"]
        .value_counts()
        .to_string()
    )

    heading("ACTIVE REFERENCE MATCH STATUS")

    print(
        reconciled["active_reference_status"]
        .value_counts()
        .to_string()
    )

    heading("MATCHED INSTRUMENT TYPES")

    print(
        reconciled["official_instrument_type"]
        .replace("", "UNAVAILABLE")
        .value_counts()
        .to_string()
    )

    heading("ORIGINAL RESEARCH PILOT")

    print(
        reconciled.loc[
            reconciled["research_pilot_member"],
            [

                "symbol",

                "official_isin",

                "official_series",

                "security_classification",

                "official_instrument_type",

                "readiness_assessment_candidate",

            ],
        ].to_string(index=False)
    )

    heading("ETF CLASSIFICATION SAMPLE")

    print(
        reconciled.loc[
            reconciled[
                "security_classification"
            ].eq("etf"),
            [

                "symbol",

                "official_name",

                "official_isin",

                "official_instrument_type",

            ],
        ].head(20).to_string(index=False)
    )

    heading("VERSIONED SECURITY MASTER PUBLICATION")

    frames = {

        "official_security_records.csv": master,

        "active_securities_reference.csv": active,

        "candidate_identity.csv": reconciled,

        "symbol_changes.csv": symbol_changes,

        "name_changes.csv": name_changes,

    }

    directory, created = publish_results(
        frames,
        source_hashes,
        snapshot_date,
        catalogue_version,
    )

    watchlist_catalogue.verify_source_hashes(
        source_hashes
    )

    heading("FINAL SUMMARY")

    print(
        f"Reference files imported: "
        f"{len(ALL_FILES)}"
    )

    print(
        f"Normalized security records: "
        f"{len(master):,}"
    )

    print(
        f"Active reference records: "
        f"{len(active):,}"
    )

    print(
        f"Provider candidates assessed: "
        f"{len(reconciled):,}"
    )

    print(
        "Official symbol and ISIN matches: "
        f"{reconciled['official_symbol_match'].sum():,}"
    )

    print(
        "Active reference ISIN matches: "
        f"{reconciled['active_reference_match'].sum():,}"
    )

    print(
        "Expanded forecasting assessment candidates: "
        f"{reconciled['readiness_assessment_candidate'].sum():,}"
    )

    print(
        f"New security master created: {created}"
    )

    print("Original datasets: UNCHANGED")

    print("Watchlist configuration: UNCHANGED")

    print("Research universe: UNCHANGED")

    print("Historical symbol remapping: NOT PERFORMED")

    print("Cross-provider identity verification: PENDING")

    print("Model retraining: NOT PERFORMED")

    print("Expanded universe approval: NOT GRANTED")

    print("Live forecasting: DISABLED")

    print(f"Security master version: {directory}")

    print(
        "\nOFFICIAL NSE SECURITY MASTER: PASSED"
    )


if __name__ == "__main__":
    main()