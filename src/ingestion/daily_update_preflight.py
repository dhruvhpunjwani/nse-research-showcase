from __future__ import annotations

import hashlib
import json
import re

from datetime import date, datetime
from pathlib import Path
from zipfile import ZipFile, BadZipFile

import pandas as pd

from src.trading_calendar import (
    get_trading_sessions,
    next_trading_session,
)

from src.forecasting.data_readiness import (
    MARKET_TIMEZONE,
    get_expected_completed_session,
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

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ORIGINAL_MARKET_PATH = (
    PROCESSED_DIR
    / "consolidated"
    / "daily_market_data.parquet"
)

MARKET_VERSION_DIR = (
    PROCESSED_DIR
    / "operational"
    / "market_versions"
)

FEATURE_VERSION_DIR = (
    PROCESSED_DIR
    / "operational"
    / "feature_versions"
)

SHADOW_DIR = (
    PROCESSED_DIR
    / "forecasts"
    / "prospective_shadow"
)

PROVENANCE_DIR = (
    PROCESSED_DIR
    / "forecasts"
    / "provenance"
)

SOURCE_PATTERN = re.compile(
    r"^GFDLCM_(STOCK|INDICES)_(\d{8})\.(csv|zip)$",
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


def normalize_date(value):

    return pd.Timestamp(value).date()


def discover_date_directories(root):

    directories = {}

    if not root.exists():
        return directories

    for path in sorted(root.iterdir()):

        if not path.is_dir():
            continue

        try:
            session = date.fromisoformat(path.name)

        except ValueError:
            continue

        directories[session] = path

    return directories


# ============================================================
# Original market dataset
# ============================================================

def inspect_original_market():

    require(
        ORIGINAL_MARKET_PATH.is_file(),
        "Original consolidated market dataset missing.",
    )

    original_hash = file_sha256(
        ORIGINAL_MARKET_PATH
    )

    market = pd.read_parquet(
        ORIGINAL_MARKET_PATH,
        columns=["ticker", "trading_date"],
    )

    require(
        not market.empty,
        "Original market dataset is empty.",
    )

    require(
        not market.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate original market observations.",
    )

    dates = market["trading_date"].map(
        normalize_date
    )

    anchor = dates.max()

    instruments = market["ticker"].nunique()

    anchor_records = market[
        dates.eq(anchor)
    ]

    require(
        len(anchor_records) == instruments,
        "Original anchor session has incomplete coverage.",
    )

    print(f"Original observations: {len(market):,}")
    print(f"Original instruments: {instruments}")
    print(f"Original market anchor: {anchor}")

    print("Original market integrity: PASSED")

    return anchor, original_hash


# ============================================================
# Operational market versions
# ============================================================

def inspect_market_versions(anchor, expected):

    versions = discover_date_directories(
        MARKET_VERSION_DIR
    )

    for session, directory in sorted(
        versions.items()
    ):

        market_path = (
            directory
            / "daily_market_data.parquet"
        )

        manifest_path = (
            directory
            / "market_version_manifest.json"
        )

        require(
            market_path.is_file()
            and manifest_path.is_file(),
            f"Incomplete market version: {session}",
        )

        manifest = load_json(
            manifest_path
        )

        require(
            normalize_date(
                manifest["latest_trading_date"]
            ) == session,
            f"Market version date mismatch: {session}",
        )

        require(
            file_sha256(market_path)
            == manifest["market_dataset_sha256"],
            f"Market version checksum mismatch: {session}",
        )

        require(
            manifest["three_source_validation_passed"]
            is True,
            f"Unverified market version: {session}",
        )

        require(
            manifest["original_observations_preserved"]
            is True,
            f"Original market preservation failure: {session}",
        )

        require(
            manifest["production_ingestion_approved"]
            is False,
            f"Unexpected production ingestion approval: {session}",
        )

        require(
            manifest["live_forecasting_enabled"]
            is False,
            f"Unexpected live forecasting approval: {session}",
        )

        require(
            session > anchor,
            f"Operational version predates anchor: {session}",
        )

        require(
            session <= expected,
            f"Future operational market version: {session}",
        )

        print(
            f"Market version {session}: "
            "CHECKSUM VERIFIED"
        )

    latest = max(
        versions,
        default=anchor,
    )

    print(f"Operational market versions: {len(versions)}")
    print(f"Latest available market session: {latest}")

    return versions, latest


# ============================================================
# Raw source availability
# ============================================================

def discover_raw_sources():

    extracted = {}

    archived = {}

    require(
        RAW_DIR.is_dir(),
        "Global Datafeeds raw directory missing.",
    )

    for path in sorted(
        RAW_DIR.rglob("*.csv")
    ):

        match = SOURCE_PATTERN.fullmatch(
            path.name
        )

        if match is None:
            continue

        group, date_text, extension = match.groups()

        session = datetime.strptime(
            date_text,
            "%d%m%Y",
        ).date()

        key = (
            session,
            group.upper(),
        )

        extracted.setdefault(
            key,
            [],
        ).append(path)

    archives = (
        sorted(ARCHIVE_DIR.glob("*.zip"))
        if ARCHIVE_DIR.exists()
        else []
    )

    for path in archives:

        try:

            with ZipFile(path) as archive:

                for member in archive.infolist():

                    if member.is_dir():
                        continue

                    member_name = (
                        member.filename
                        .replace("\\", "/")
                        .rsplit("/", 1)[-1]
                    )

                    match = SOURCE_PATTERN.fullmatch(
                        member_name
                    )

                    if match is None:
                        continue

                    group, date_text, extension = (
                        match.groups()
                    )

                    if extension.lower() != "zip":
                        continue

                    session = datetime.strptime(
                        date_text,
                        "%d%m%Y",
                    ).date()

                    key = (
                        session,
                        group.upper(),
                    )

                    archived.setdefault(
                        key,
                        [],
                    ).append(path)

        except BadZipFile as exc:

            raise RuntimeError(
                f"Unreadable ZIP archive: {path}"
            ) from exc

    print(f"Daily ZIP archives discovered: {len(archives)}")
    print(f"Extracted source groups: {len(extracted)}")
    print(f"Archived source groups: {len(archived)}")

    print(
        "Source availability inspection: COMPLETE"
    )

    print(
        "Archive payload validation: "
        "DEFERRED TO EXTRACTION"
    )

    return extracted, archived


# ============================================================
# Required market session schedule
# ============================================================

def assess_required_sources(
    anchor,
    latest,
    expected,
    extracted,
    archived,
):

    # A new version is constructed from the
    # immutable research anchor, not by modifying
    # an existing operational dataset.

    sessions = sorted(
        {
            normalize_date(session)
            for session in get_trading_sessions(
                anchor,
                expected,
            )
        }
    )

    records = []

    for session in sessions:

        for group in (
            "STOCK",
            "INDICES",
        ):

            key = (
                session,
                group,
            )

            if key in extracted:

                status = "EXTRACTED"

            elif key in archived:

                status = "ARCHIVE_AVAILABLE"

            else:

                status = "MISSING"

            records.append(
                {
                    "trading_date": session,
                    "group": group,
                    "source_status": status,
                    "new_market_session": (
                        session > latest
                    ),
                }
            )

    schedule = pd.DataFrame(records)

    missing = schedule[
        schedule["source_status"].eq(
            "MISSING"
        )
    ].copy()

    new_sessions = [
        session
        for session in sessions
        if session > latest
    ]

    print(f"Anchor-to-current sessions: {len(sessions)}")

    print(
        "New market sessions required: "
        f"{len(new_sessions)}"
    )

    print(
        "Missing required source groups: "
        f"{len(missing)}"
    )

    print(
        "\n"
        + schedule.to_string(index=False)
    )

    return schedule, missing, new_sessions


# ============================================================
# Operational feature version
# ============================================================

def inspect_feature_version(expected):

    directory = (
        FEATURE_VERSION_DIR
        / str(expected)
    )

    required = [
        directory / "daily_features_full.parquet",
        directory / "latest_features.parquet",
        directory / "operational_feature_manifest.json",
    ]

    if not directory.exists():

        print(
            "Current operational feature version: "
            "NOT CREATED"
        )

        return False

    require(
        all(path.is_file() for path in required),
        "Incomplete current feature version.",
    )

    manifest = load_json(required[2])

    require(
        manifest["historical_features_exactly_preserved"]
        is True,
        "Historical feature preservation not verified.",
    )

    inference = pd.read_parquet(required[1])

    require(
        not inference.empty,
        "Operational inference dataset is empty.",
    )

    require(
        inference["ticker"].is_unique,
        "Duplicate inference tickers.",
    )

    dates = inference["trading_date"].map(
        normalize_date
    )

    require(
        dates.eq(expected).all(),
        "Operational inference date mismatch.",
    )

    target_columns = [
        name
        for name in inference.columns
        if name.startswith("target_")
    ]

    require(
        not target_columns,
        "Future target columns found in inference data.",
    )

    print(
        "Current operational feature version: AVAILABLE"
    )

    print(
        f"Inference observations: {len(inference)}"
    )

    print(
        f"Inference columns: {len(inference.columns)}"
    )

    print(
        "Inference date and target isolation: PASSED"
    )

    print(
        "Full feature provenance validation: "
        "DEFERRED TO EXECUTION"
    )

    return True


# ============================================================
# Shadow archive and provenance availability
# ============================================================

def inspect_shadow_archives(
    forecast_session,
):

    archives = discover_date_directories(
        SHADOW_DIR
    )

    provenance = discover_date_directories(
        PROVENANCE_DIR
    )

    pending_preservation = []

    for session, directory in sorted(
        archives.items()
    ):

        required = [
            directory / "shadow_forecasts.csv",
            directory / "shadow_forecasts.parquet",
            directory / "shadow_manifest.json",
        ]

        require(
            all(path.is_file() for path in required),
            f"Incomplete shadow archive: {session}",
        )

        if session not in provenance:

            pending_preservation.append(
                session
            )

            print(
                f"Shadow archive {session}: "
                "PROVENANCE REQUIRED"
            )

        else:

            receipt = (
                provenance[session]
                / "provenance_manifest.json"
            )

            require(
                receipt.is_file(),
                f"Incomplete provenance receipt: {session}",
            )

            print(
                f"Shadow archive {session}: "
                "PROVENANCE AVAILABLE"
            )

    orphaned = set(provenance) - set(archives)

    require(
        not orphaned,
        f"Provenance without original archive: {orphaned}",
    )

    forecast_exists = (
        forecast_session in archives
    )

    print(f"Archived shadow sessions: {len(archives)}")

    print(
        "Existing provenance snapshots: "
        f"{len(provenance)}"
    )

    print(
        "Archives requiring preservation: "
        f"{len(pending_preservation)}"
    )

    print(
        "Next-session forecast already archived: "
        f"{forecast_exists}"
    )

    print(
        "Full provenance verification: "
        "DEFERRED TO EXECUTION"
    )

    return (
        forecast_exists,
        pending_preservation,
    )


# ============================================================
# Determine next pipeline action
# ============================================================

def determine_action(
    latest,
    expected,
    missing,
    feature_exists,
    forecast_exists,
    pending_preservation,
):

    if latest < expected:

        if not missing.empty:

            return "BLOCKED_MISSING_SOURCE_DATA"

        if pending_preservation:

            return "PRESERVE_PROVENANCE_BEFORE_UPDATE"

        return "MARKET_UPDATE_REQUIRED"

    if pending_preservation:

        return "PRESERVE_FORECAST_PROVENANCE"

    if not feature_exists:

        return "FEATURE_GENERATION_REQUIRED"

    if not forecast_exists:

        return "SHADOW_FORECAST_REQUIRED"

    return "CURRENT_VERSION_ALREADY_AVAILABLE"


# ============================================================
# Main
# ============================================================

def main():

    heading("DAILY MARKET UPDATE PREFLIGHT")

    current_time = datetime.now(
        MARKET_TIMEZONE
    )

    expected = normalize_date(
        get_expected_completed_session(
            current_time
        )
    )

    forecast_session = normalize_date(
        next_trading_session(expected)
    )

    print(
        f"Assessment time: {current_time.isoformat()}"
    )

    print(
        f"Expected completed market session: {expected}"
    )

    print(f"Next forecast session: {forecast_session}")

    print("Execution mode: READ ONLY")

    heading("ORIGINAL MARKET DATA")

    anchor, original_hash = (
        inspect_original_market()
    )

    require(
        expected >= anchor,
        "Expected market date predates original anchor.",
    )

    heading("OPERATIONAL MARKET VERSIONS")

    versions, latest = inspect_market_versions(
        anchor,
        expected,
    )

    heading("RAW SOURCE AVAILABILITY")

    extracted, archived = (
        discover_raw_sources()
    )

    heading("MARKET SOURCE SCHEDULE")

    schedule, missing, new_sessions = (
        assess_required_sources(
            anchor,
            latest,
            expected,
            extracted,
            archived,
        )
    )

    heading("OPERATIONAL FEATURE AVAILABILITY")

    feature_exists = inspect_feature_version(
        expected
    )

    require(
        not feature_exists
        or expected in versions,
        "Feature version exists without corresponding market version.",
    )

    heading("SHADOW FORECAST AND PROVENANCE")

    (
        forecast_exists,
        pending_preservation,
    ) = inspect_shadow_archives(
        forecast_session
    )

    heading("DAILY PIPELINE ACTION")

    action = determine_action(
        latest,
        expected,
        missing,
        feature_exists,
        forecast_exists,
        pending_preservation,
    )

    print(f"Required action: {action}")

    if action == "BLOCKED_MISSING_SOURCE_DATA":

        print("\nMissing source files:")

        for record in missing.itertuples(
            index=False
        ):

            print(
                f"- {record.trading_date}: "
                f"{record.group}"
            )

    elif action == "CURRENT_VERSION_ALREADY_AVAILABLE":

        print(
            "Current market version already exists."
        )

        print(
            "Current operational inference version "
            "already exists."
        )

        print(
            "Next-session shadow forecast already "
            "archived."
        )

        print(
            "Forecast regeneration is unnecessary."
        )

    heading("ORIGINAL SOURCE INTEGRITY")

    require(
        file_sha256(ORIGINAL_MARKET_PATH)
        == original_hash,
        "Original market dataset changed.",
    )

    print("Original market dataset: UNCHANGED")

    heading("FINAL SUMMARY")

    print(f"Research anchor: {anchor}")

    print(f"Expected completed session: {expected}")

    print(f"Latest available market session: {latest}")

    print(
        f"New market sessions required: {len(new_sessions)}"
    )

    print(
        f"Missing source groups: {len(missing)}"
    )

    print(
        f"Operational feature version available: {feature_exists}"
    )

    print(f"Next forecast session: {forecast_session}")

    print(
        f"Shadow forecast already archived: {forecast_exists}"
    )

    print(
        "Provenance snapshots required: "
        f"{len(pending_preservation)}"
    )

    print(f"Required action: {action}")

    print("Market data updated: NO")
    print("Features regenerated: NO")
    print("Forecast regenerated: NO")
    print("Model retraining: NOT PERFORMED")
    print("Held-out evaluation: NOT RERUN")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(
        "\nDAILY MARKET UPDATE PREFLIGHT: COMPLETE"
    )


if __name__ == "__main__":
    main()