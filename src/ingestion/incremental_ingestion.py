from __future__ import annotations

import argparse
import hashlib
import json
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingestion.source_reconciliation import (
    load_configured_mapping,
    locate_source_files,
    load_intraday_sources,
    aggregate_daily_candles,
)

from src.trading_calendar import is_trading_session


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

STAGING_DIR = (
    PROCESSED_DIR
    / "staging"
    / "global_datafeeds"
)

UNIVERSE_DIR = (
    PROCESSED_DIR
    / "universe"
)

EQUITY_MAPPING_PATH = (
    UNIVERSE_DIR
    / "configured_equity_mapping.csv"
)

INDEX_MAPPING_PATH = (
    UNIVERSE_DIR
    / "required_index_mapping.csv"
)

MARKET_DATA_PATH = (
    PROCESSED_DIR
    / "consolidated"
    / "daily_market_data.parquet"
)

INGESTION_VERSION = 1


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
        ),
        encoding="utf-8",
    )


# ============================================================
# Batch identity
# ============================================================

def build_batch_identity(
    trading_date,
    sources,
    mapping,
):

    source_records = [
        {
            "filename": path.name,
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sources
    ]

    source_records.sort(
        key=lambda item: item["filename"]
    )

    mapping_records = (
        mapping.sort_values(
            [
                "instrument_group",
                "canonical_symbol",
            ]
        ).to_dict(orient="records")
    )

    identity = {
        "ingestion_version": INGESTION_VERSION,
        "trading_date": trading_date,
        "sources": source_records,
        "mapping": mapping_records,
        "universe_scope": "research_pilot",
    }

    payload = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    batch_id = hashlib.sha256(
        payload
    ).hexdigest()

    return batch_id, identity


# ============================================================
# Daily candidate validation
# ============================================================

def validate_daily_candidates(
    daily,
    mapping,
    trading_date,
):

    require(
        len(daily) == len(mapping),
        "Unexpected daily candidate count.",
    )

    require(
        not daily.duplicated(
            [
                "canonical_symbol",
                "trading_date",
            ]
        ).any(),
        "Duplicate daily candidates.",
    )

    require(
        set(daily["canonical_symbol"])
        == set(mapping["canonical_symbol"]),
        "Daily instrument universe mismatch.",
    )

    require(
        daily["trading_date"].eq(
            trading_date
        ).all(),
        "Daily candidate trading date mismatch.",
    )

    require(
        daily["intraday_records"].gt(0).all(),
        "Daily candidate without intraday observations.",
    )

    prices = [
        "provider_open",
        "provider_high",
        "provider_low",
        "provider_close",
    ]

    require(
        daily[prices].notna().all().all(),
        "Missing daily candidate prices.",
    )

    require(
        daily[prices].gt(0).all().all(),
        "Nonpositive daily candidate prices.",
    )

    require(
        (
            daily["provider_high"]
            >= daily[
                [
                    "provider_open",
                    "provider_close",
                    "provider_low",
                ]
            ].max(axis=1)
        ).all(),
        "Invalid candidate daily high.",
    )

    require(
        (
            daily["provider_low"]
            <= daily[
                [
                    "provider_open",
                    "provider_close",
                    "provider_high",
                ]
            ].min(axis=1)
        ).all(),
        "Invalid candidate daily low.",
    )

    require(
        daily["provider_volume_sum"].ge(0).all(),
        "Negative candidate volume.",
    )

    require(
        not daily["production_ingestion_approved"].any(),
        "Unverified daily candles approved.",
    )

    print("Daily candidate uniqueness: PASSED")
    print("Daily universe coverage: PASSED")
    print("Daily chronology: PASSED")
    print("Daily OHLC consistency: PASSED")
    print("Volume structural validation: PASSED")
    print("Production ingestion isolation: PASSED")


# ============================================================
# Existing staging batch integrity
# ============================================================

def verify_existing_batch(
    batch_dir,
    batch_id,
    identity,
    mapping,
):

    manifest_path = batch_dir / "ingestion_manifest.json"

    parquet_path = batch_dir / "daily_candidates.parquet"

    require(
        manifest_path.is_file(),
        "Existing batch is missing its manifest.",
    )

    require(
        parquet_path.is_file(),
        "Existing batch is missing its Parquet file.",
    )

    manifest = load_json(
        manifest_path
    )

    require(
        manifest["batch_id"] == batch_id,
        "Existing batch identifier mismatch.",
    )

    require(
        manifest["identity"] == identity,
        "Existing batch source identity mismatch.",
    )

    require(
        manifest["daily_candidates_sha256"]
        == file_sha256(parquet_path),
        "Existing candidate file integrity failure.",
    )

    require(
        manifest["production_ingestion_approved"] is False,
        "Unexpected production ingestion approval.",
    )

    daily = pd.read_parquet(
        parquet_path
    )

    require(
        len(daily) == manifest["daily_records"],
        "Existing batch record count mismatch.",
    )

    validate_daily_candidates(
        daily,
        mapping,
        identity["trading_date"],
    )

    print("Existing batch integrity: PASSED")

    return manifest


# ============================================================
# Batch creation
# ============================================================

def create_staging_batch(
    batch_dir,
    batch_id,
    identity,
    sources,
    mapping,
    protected_hashes,
):

    trading_date = identity[
        "trading_date"
    ]

    intraday = load_intraday_sources(
        sources,
        mapping,
        trading_date,
    )

    daily = aggregate_daily_candles(
        intraday
    )

    daily["ingestion_batch_id"] = batch_id

    daily["source"] = "global_datafeeds"

    daily["universe_scope"] = "research_pilot"

    daily["candidate_status"] = (
        "staged_pending_quality_approval"
    )

    daily["price_basis_verified"] = False

    daily["volume_semantics_verified"] = False

    daily["session_completeness_verified"] = False

    daily["production_ingestion_approved"] = False

    validate_daily_candidates(
        daily,
        mapping,
        trading_date,
    )

    batch_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".staging_",
        dir=batch_dir.parent,
    ) as temporary_root:

        temporary_dir = (
            Path(temporary_root)
            / "batch"
        )

        temporary_dir.mkdir()

        parquet_path = (
            temporary_dir
            / "daily_candidates.parquet"
        )

        daily.to_parquet(
            parquet_path,
            index=False,
            compression="zstd",
        )

        reloaded = pd.read_parquet(
            parquet_path
        )

        pd.testing.assert_frame_equal(
            daily,
            reloaded,
            check_dtype=False,
            check_exact=True,
        )

        print("Daily Parquet round-trip: PASSED")

        manifest = {
            "batch_id": batch_id,
            "identity": identity,
            "created_at_utc": (
                datetime.now(
                    timezone.utc
                ).isoformat()
            ),
            "status": (
                "staged_pending_quality_approval"
            ),
            "intraday_records": len(intraday),
            "daily_records": len(daily),
            "equity_records": int(
                daily["instrument_group"]
                .eq("security")
                .sum()
            ),
            "index_records": int(
                daily["instrument_group"]
                .eq("index")
                .sum()
            ),
            "daily_candidates_sha256": (
                file_sha256(parquet_path)
            ),
            "price_basis_verified": False,
            "volume_semantics_verified": False,
            "session_completeness_verified": False,
            "production_ingestion_approved": False,
            "consolidated_dataset_updated": False,
            "live_forecasting_enabled": False,
        }

        save_json(
            manifest,
            temporary_dir / "ingestion_manifest.json",
        )

        for path, original_hash in (
            protected_hashes.items()
        ):

            require(
                file_sha256(path) == original_hash,
                f"Source changed during ingestion: {path}",
            )

        require(
            not batch_dir.exists(),
            "Staging batch already exists.",
        )

        temporary_dir.rename(
            batch_dir
        )

    print("Staging batch publication: PASSED")
    print("Staging source preservation: PASSED")

    return manifest


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Incrementally stage Global Datafeeds "
            "daily market candidates."
        )
    )

    parser.add_argument(
        "--trading-date",
        required=True,
    )

    args = parser.parse_args()

    trading_date = pd.Timestamp(
        args.trading_date
    ).strftime("%Y-%m-%d")

    require(
        is_trading_session(
            pd.Timestamp(trading_date)
        ),
        "Requested date is not a trading session.",
    )

    heading("INCREMENTAL GLOBAL DATAFEEDS INGESTION")

    print(f"Trading session: {trading_date}")
    print("Universe scope: RESEARCH PILOT")
    print("Ingestion mode: STAGING ONLY")

    heading("SOURCE DISCOVERY")

    mapping = load_configured_mapping()

    sources = locate_source_files(
        trading_date
    )

    protected_paths = [
        MARKET_DATA_PATH,
        EQUITY_MAPPING_PATH,
        INDEX_MAPPING_PATH,
        *sources,
    ]

    protected_hashes = {
        path: file_sha256(path)
        for path in protected_paths
    }

    heading("INGESTION BATCH IDENTITY")

    batch_id, identity = build_batch_identity(
        trading_date,
        sources,
        mapping,
    )

    batch_dir = (
        STAGING_DIR
        / trading_date
        / batch_id
    )

    # Verify that the sources did not change while
    # the batch identity was being constructed.

    for path, original_hash in protected_hashes.items():

        require(
            file_sha256(path) == original_hash,
            f"Protected source changed: {path}",
        )

    print(f"Batch identifier: {batch_id}")
    print(f"Source files: {len(sources)}")

    heading("INCREMENTAL STAGING")

    if batch_dir.exists():

        manifest = verify_existing_batch(
            batch_dir,
            batch_id,
            identity,
            mapping,
        )

        created = False

        print("Batch already exists: VERIFIED")
        print("Duplicate staging batch: PREVENTED")

    else:

        manifest = create_staging_batch(
            batch_dir,
            batch_id,
            identity,
            sources,
            mapping,
            protected_hashes,
        )

        manifest = verify_existing_batch(
            batch_dir,
            batch_id,
            identity,
            mapping,
        )

        created = True

        print("New staging batch: CREATED")

    heading("ORIGINAL DATASET INTEGRITY")

    for path, original_hash in protected_hashes.items():

        require(
            file_sha256(path) == original_hash,
            f"Protected source modified: {path}",
        )

    print("Original Global Datafeeds files: UNCHANGED")
    print("Original market dataset: UNCHANGED")
    print("Original mapping files: UNCHANGED")

    heading("FINAL SUMMARY")

    print(f"Trading session: {trading_date}")

    print(
        "New staging batch: "
        f"{'YES' if created else 'NO'}"
    )

    print(
        "Intraday records: "
        f"{manifest['intraday_records']:,}"
    )

    print(
        "Daily candidates: "
        f"{manifest['daily_records']}"
    )

    print(
        "Equity candidates: "
        f"{manifest['equity_records']}"
    )

    print(
        "Index candidates: "
        f"{manifest['index_records']}"
    )

    print("Batch integrity: PASSED")
    print("Duplicate prevention: ENABLED")
    print("Price basis verification: PENDING")
    print("Session completeness verification: PENDING")
    print("Production ingestion approval: NOT GRANTED")
    print("Consolidated dataset updated: NO")
    print("Live forecasting: DISABLED")

    print(f"Staging batch: {batch_dir}")

    print(
        "\nINCREMENTAL DATA INGESTION: PASSED"
    )


if __name__ == "__main__":
    main()