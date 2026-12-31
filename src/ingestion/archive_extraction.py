from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from src.ingestion.global_datafeeds import EXPECTED_COLUMNS

from src.trading_calendar import (
    get_trading_sessions,
    is_trading_session,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "global_datafeeds"
)

ARCHIVE_DIR = RAW_DIR / "archives"

REPORT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ingestion"
    / "archive_extraction"
)

CONSOLIDATED_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consolidated"
    / "daily_market_data.parquet"
)

INNER_ZIP_PATTERN = re.compile(
    r"^GFDLCM_(STOCK|INDICES)_(\d{8})\.zip$",
    re.IGNORECASE,
)

OUTER_DATE_PATTERN = re.compile(
    r"(\d{2}\.\d{2}\.\d{4})"
)

MAX_INNER_ZIP_BYTES = 32 * 1024 * 1024

MAX_CSV_BYTES = 128 * 1024 * 1024

CHUNK_SIZE = 1024 * 1024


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


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(CHUNK_SIZE),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def archive_basename(name):

    return name.replace(
        "\\",
        "/",
    ).rsplit("/", 1)[-1]


def parse_date(date_text):

    return datetime.strptime(
        date_text,
        "%d%m%Y",
    ).strftime("%Y-%m-%d")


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


# ============================================================
# Archive discovery
# ============================================================

def discover_archives():

    require(
        ARCHIVE_DIR.is_dir(),
        f"Archive directory not found: {ARCHIVE_DIR}",
    )

    archives = sorted(
        ARCHIVE_DIR.glob("*.zip")
    )

    require(
        bool(archives),
        "No ZIP archives found.",
    )

    print(f"Daily ZIP archives discovered: {len(archives)}")

    total_bytes = sum(
        path.stat().st_size
        for path in archives
    )

    print(
        "Total compressed archive size: "
        f"{total_bytes / 1024**2:.2f} MiB"
    )

    return archives


# ============================================================
# Extract one CSV safely
# ============================================================

def extract_csv_to_staging(
    nested_zip,
    member,
    destination,
):

    require(
        member.file_size > 0,
        f"Empty CSV member: {member.filename}",
    )

    require(
        member.file_size <= MAX_CSV_BYTES,
        f"CSV exceeds extraction limit: {member.filename}",
    )

    digest = hashlib.sha256()

    extracted_bytes = 0

    with nested_zip.open(member) as source:

        with destination.open("xb") as output:

            while True:

                chunk = source.read(
                    CHUNK_SIZE
                )

                if not chunk:

                    break

                extracted_bytes += len(chunk)

                require(
                    extracted_bytes <= MAX_CSV_BYTES,
                    "CSV exceeded extraction size limit.",
                )

                digest.update(chunk)

                output.write(chunk)

    require(
        extracted_bytes == member.file_size,
        "Extracted file size mismatch.",
    )

    return {
        "sha256": digest.hexdigest(),
        "size_bytes": extracted_bytes,
    }


def validate_csv_header(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.reader(handle)

        header = next(
            reader,
            None,
        )

        first_record = next(
            reader,
            None,
        )

    require(
        header == EXPECTED_COLUMNS,
        f"Unexpected CSV header: {path.name}",
    )

    require(
        first_record is not None,
        f"CSV contains no observations: {path.name}",
    )

    require(
        len(first_record) == len(EXPECTED_COLUMNS),
        f"Invalid first CSV record: {path.name}",
    )

    return first_record


# ============================================================
# Nested archive inspection
# ============================================================

def inspect_outer_archive(
    archive_path,
    staging_dir,
    archive_number,
):

    records = []

    archive_hash = file_sha256(
        archive_path
    )

    print(f"\nInspecting: {archive_path.name}")

    outer_date_matches = (
        OUTER_DATE_PATTERN.findall(
            archive_path.name
        )
    )

    expected_outer_date = None

    if outer_date_matches:

        require(
            len(set(outer_date_matches)) == 1,
            "Multiple dates in outer archive filename.",
        )

        expected_outer_date = datetime.strptime(
            outer_date_matches[0],
            "%d.%m.%Y",
        ).strftime("%Y-%m-%d")

    with ZipFile(archive_path) as outer_zip:

        members = [
            member
            for member in outer_zip.infolist()
            if not member.is_dir()
        ]

        require(
            len(members) == 2,
            (
                "Expected exactly two nested ZIP files: "
                f"{archive_path.name}"
            ),
        )

        observed_groups = set()

        observed_dates = set()

        for member_number, member in enumerate(members):

            filename = archive_basename(
                member.filename
            )

            match = INNER_ZIP_PATTERN.fullmatch(
                filename
            )

            require(
                match is not None,
                f"Unexpected nested archive: {filename}",
            )

            instrument_group = match.group(1).upper()

            date_suffix = match.group(2)

            trading_date = parse_date(date_suffix)

            require(
                is_trading_session(
                    pd.Timestamp(trading_date)
                ),
                f"Archive date is not a trading session: {trading_date}",
            )

            if expected_outer_date is not None:

                require(
                    trading_date == expected_outer_date,
                    "Outer and inner archive dates differ.",
                )

            require(
                instrument_group not in observed_groups,
                "Duplicate instrument group in outer archive.",
            )

            observed_groups.add(
                instrument_group
            )

            observed_dates.add(
                trading_date
            )

            require(
                0 < member.file_size <= MAX_INNER_ZIP_BYTES,
                f"Invalid nested ZIP size: {filename}",
            )

            nested_content = outer_zip.read(
                member
            )

            require(
                len(nested_content) == member.file_size,
                "Nested ZIP file size mismatch.",
            )

            expected_csv = (
                f"GFDLCM_{instrument_group}_"
                f"{date_suffix}.csv"
            )

            with ZipFile(
                BytesIO(nested_content)
            ) as nested_zip:

                csv_members = [
                    item
                    for item in nested_zip.infolist()
                    if not item.is_dir()
                ]

                require(
                    len(csv_members) == 1,
                    f"Unexpected nested ZIP contents: {filename}",
                )

                csv_member = csv_members[0]

                require(
                    archive_basename(
                        csv_member.filename
                    ).upper()
                    == expected_csv.upper(),
                    (
                        "Unexpected CSV filename: "
                        f"{csv_member.filename}"
                    ),
                )

                staged_path = (
                    staging_dir
                    / (
                        f"{archive_number:03d}_"
                        f"{member_number:02d}_"
                        f"{expected_csv}"
                    )
                )

                extracted = extract_csv_to_staging(
                    nested_zip,
                    csv_member,
                    staged_path,
                )

                first_record = validate_csv_header(
                    staged_path
                )

                first_record_date = datetime.strptime(
                    first_record[1],
                    "%d/%m/%Y",
                ).strftime("%Y-%m-%d")

                require(
                    first_record_date == trading_date,
                    "First CSV observation date differs from archive date.",
                )

                records.append(
                    {
                        "trading_date": trading_date,
                        "instrument_group": instrument_group,
                        "outer_archive": archive_path.name,
                        "outer_archive_sha256": archive_hash,
                        "inner_archive": filename,
                        "inner_archive_sha256": (
                            hashlib.sha256(
                                nested_content
                            ).hexdigest()
                        ),
                        "csv_filename": expected_csv,
                        "csv_sha256": extracted["sha256"],
                        "csv_size_bytes": extracted["size_bytes"],
                        "staged_path": staged_path,
                    }
                )

                print(
                    f"  {expected_csv}: "
                    f"{extracted['size_bytes'] / 1024**2:.2f} MiB"
                )

    require(
        observed_groups == {"STOCK", "INDICES"},
        "Incomplete stock/index archive pair.",
    )

    require(
        len(observed_dates) == 1,
        "Stock and index archive dates differ.",
    )

    require(
        file_sha256(archive_path) == archive_hash,
        "Original ZIP archive changed during inspection.",
    )

    print("Nested archive integrity: PASSED")

    return records


# ============================================================
# Extraction planning and duplicate detection
# ============================================================

def build_extraction_plan(records):

    plan = []

    seen_filenames = {}

    for record in records:

        filename = record["csv_filename"]

        expected_hash = record["csv_sha256"]

        if filename in seen_filenames:

            original_hash = seen_filenames[filename]

            record["status"] = (
                "DUPLICATE_ARCHIVE_CONTENT"
                if original_hash == expected_hash
                else "CONFLICTING_ARCHIVE_CONTENT"
            )

            plan.append(record)

            continue

        seen_filenames[filename] = expected_hash

        existing_paths = sorted(
            RAW_DIR.rglob(filename)
        )

        if existing_paths:

            existing_hashes = {
                file_sha256(path)
                for path in existing_paths
            }

            if existing_hashes == {expected_hash}:

                record["status"] = (
                    "ALREADY_PRESENT_IDENTICAL"
                )

            else:

                record["status"] = (
                    "CONFLICTING_EXISTING_FILE"
                )

            record["existing_paths"] = [
                str(path.relative_to(PROJECT_ROOT))
                for path in existing_paths
            ]

        else:

            record["status"] = "READY_TO_EXTRACT"

        plan.append(record)

    return plan


# ============================================================
# Trading session coverage
# ============================================================

def assess_session_coverage(records):

    coverage = {}

    for record in records:

        if record["status"].startswith(
            "CONFLICTING"
        ):

            continue

        trading_date = record["trading_date"]

        coverage.setdefault(
            trading_date,
            set(),
        ).add(
            record["instrument_group"]
        )

    require(
        bool(coverage),
        "No valid trading session coverage.",
    )

    observed_dates = sorted(coverage)

    expected_sessions = get_trading_sessions(
        observed_dates[0],
        observed_dates[-1],
    )

    expected_dates = {
        pd.Timestamp(session).strftime("%Y-%m-%d")
        for session in expected_sessions
    }

    complete_dates = sorted(
        trading_date
        for trading_date, groups in coverage.items()
        if groups == {"STOCK", "INDICES"}
    )

    missing_dates = sorted(
        expected_dates - set(complete_dates)
    )

    incomplete_dates = sorted(
        trading_date
        for trading_date, groups in coverage.items()
        if groups != {"STOCK", "INDICES"}
    )

    return {
        "first_observed_session": observed_dates[0],
        "last_observed_session": observed_dates[-1],
        "expected_sessions": len(expected_dates),
        "complete_sessions": len(complete_dates),
        "complete_session_dates": complete_dates,
        "missing_sessions": missing_dates,
        "incomplete_sessions": incomplete_dates,
    }


# ============================================================
# Safe file publication
# ============================================================

def publish_csv(record):

    staged_path = record["staged_path"]

    destination = (
        RAW_DIR
        / record["csv_filename"]
    )

    require(
        not destination.exists(),
        f"Destination already exists: {destination}",
    )

    require(
        file_sha256(staged_path)
        == record["csv_sha256"],
        "Staged CSV integrity failure.",
    )

    # Publish without overwriting an existing file.

    if os.name == "nt":

        staged_path.rename(
            destination
        )

    else:

        os.link(
            staged_path,
            destination,
        )

        staged_path.unlink()

    require(
        file_sha256(destination)
        == record["csv_sha256"],
        "Published CSV integrity failure.",
    )

    record["status"] = "EXTRACTED_AND_VERIFIED"

    record["destination"] = str(
        destination.relative_to(PROJECT_ROOT)
    )

    print(
        f"{destination.name}: "
        "EXTRACTED AND VERIFIED"
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Safely extract nested Global Datafeeds "
            "daily market archives."
        )
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Publish verified CSV files to raw storage.",
    )

    args = parser.parse_args()

    heading("GLOBAL DATAFEEDS ARCHIVE EXTRACTION")

    print(
        "Execution mode: "
        f"{'APPLY' if args.apply else 'DRY RUN'}"
    )

    protected_market_hash = file_sha256(
        CONSOLIDATED_PATH
    )

    archives = discover_archives()

    archive_hashes = {
        path: file_sha256(path)
        for path in archives
    }

    with tempfile.TemporaryDirectory(
        prefix=".gfdl_extraction_",
        dir=RAW_DIR.parent,
    ) as temporary_root:

        staging_dir = Path(
            temporary_root
        )

        heading("NESTED ARCHIVE INSPECTION")

        records = []

        for archive_number, archive_path in enumerate(
            archives
        ):

            records.extend(
                inspect_outer_archive(
                    archive_path,
                    staging_dir,
                    archive_number,
                )
            )

        heading("EXTRACTION PLAN")

        plan = build_extraction_plan(
            records
        )

        display = pd.DataFrame(
            [
                {
                    "trading_date": item["trading_date"],
                    "instrument_group": item["instrument_group"],
                    "csv_filename": item["csv_filename"],
                    "status": item["status"],
                }
                for item in plan
            ]
        )

        print(
            display.to_string(
                index=False
            )
        )

        heading("TRADING SESSION COVERAGE")

        coverage = assess_session_coverage(
            plan
        )

        for key, value in coverage.items():

            print(f"{key}: {value}")

        heading("DUPLICATE AND CONFLICT CHECKS")

        conflicts = [
            item
            for item in plan
            if item["status"].startswith(
                "CONFLICTING"
            )
        ]

        ready = [
            item
            for item in plan
            if item["status"] == "READY_TO_EXTRACT"
        ]

        existing = [
            item
            for item in plan
            if item["status"]
            == "ALREADY_PRESENT_IDENTICAL"
        ]

        duplicate_archives = [
            item
            for item in plan
            if item["status"]
            == "DUPLICATE_ARCHIVE_CONTENT"
        ]

        print(f"CSV payloads discovered: {len(plan)}")

        print(f"New CSV files: {len(ready)}")

        print(
            "Existing identical CSV files: "
            f"{len(existing)}"
        )

        print(
            "Duplicate archive payloads: "
            f"{len(duplicate_archives)}"
        )

        print(f"Conflicting files: {len(conflicts)}")

        print(
            "Additional raw storage required: "
            f"{sum(item['csv_size_bytes'] for item in ready) / 1024**2:.2f} MiB"
        )

        for path, expected_hash in archive_hashes.items():

            require(
                file_sha256(path) == expected_hash,
                f"Original archive changed: {path}",
            )

        require(
            file_sha256(CONSOLIDATED_PATH)
            == protected_market_hash,
            "Consolidated dataset changed.",
        )

        require(
            not conflicts,
            (
                "Extraction blocked by conflicting files. "
                "No new CSV files have been published."
            ),
        )

        if not args.apply:

            heading("DRY-RUN FINAL SUMMARY")

            print("Archive structure validation: PASSED")
            print("CSV header validation: PASSED")
            print("Duplicate detection: PASSED")
            print("Conflicting files: 0")
            print("Original ZIP archives: UNCHANGED")
            print("Original market dataset: UNCHANGED")
            print("New raw CSV files published: 0")

            print(
                "\nARCHIVE EXTRACTION DRY RUN: PASSED"
            )

            return

        heading("PUBLISHING VERIFIED RAW CSV FILES")

        for record in ready:

            publish_csv(record)

        heading("FINAL SOURCE INTEGRITY")

        for path, expected_hash in archive_hashes.items():

            require(
                file_sha256(path) == expected_hash,
                f"Original archive changed: {path}",
            )

        require(
            file_sha256(CONSOLIDATED_PATH)
            == protected_market_hash,
            "Consolidated dataset changed.",
        )

        print("Original ZIP archives: UNCHANGED")
        print("Original consolidated dataset: UNCHANGED")

        report = {
            "generated_at_utc": utc_now(),
            "archive_count": len(archives),
            "csv_payloads_discovered": len(plan),
            "new_csv_files_extracted": len(ready),
            "existing_identical_files": len(existing),
            "duplicate_archive_payloads": len(
                duplicate_archives
            ),
            "conflicting_files": 0,
            "session_coverage": coverage,
            "full_market_data_validation_completed": False,
            "consolidated_dataset_updated": False,
            "production_ingestion_approved": False,
            "archives": {
                str(path.relative_to(PROJECT_ROOT)): digest
                for path, digest in archive_hashes.items()
            },
            "files": [
                {
                    key: value
                    for key, value in record.items()
                    if key != "staged_path"
                }
                for record in plan
            ],
        }

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = (
            REPORT_DIR
            / "latest_extraction_manifest.json"
        )

        save_json(
            report,
            report_path,
        )

        heading("FINAL SUMMARY")

        print(f"Original archives: {len(archives)}")

        print(
            "New CSV files extracted: "
            f"{len(ready)}"
        )

        print(
            "Existing identical files preserved: "
            f"{len(existing)}"
        )

        print(
            "Complete archive sessions: "
            f"{coverage['complete_sessions']}"
        )

        print("Original ZIP archives: UNCHANGED")
        print("Consolidated dataset updated: NO")
        print("Full market data validation: PENDING")
        print("Production ingestion approval: NOT GRANTED")

        print(f"Extraction manifest: {report_path}")

        print(
            "\nGLOBAL DATAFEEDS ARCHIVE EXTRACTION: PASSED"
        )


if __name__ == "__main__":
    main()