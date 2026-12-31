from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingestion.source_reconciliation import (
    locate_source_files,
    load_configured_mapping,
)

from src.ingestion.incremental_ingestion import (
    build_batch_identity,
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

OUTPUT_DIR = (
    PROCESSED_DIR
    / "pipeline_runs"
)

QUALITY_DIR = (
    PROCESSED_DIR
    / "data_quality"
    / "global_datafeeds"
)

PROTECTED_PATHS = [
    PROJECT_ROOT
    / "config"
    / "universe.json",

    PROJECT_ROOT
    / "config"
    / "active_universe.json",

    PROCESSED_DIR
    / "consolidated"
    / "daily_market_data.parquet",

    PROCESSED_DIR
    / "features"
    / "daily_features_full.parquet",

    PROCESSED_DIR
    / "model_data"
    / "latest_features.parquet",

    PROCESSED_DIR
    / "model_data"
    / "training_dataset.parquet",

    PROJECT_ROOT
    / "models"
    / "final_evaluation"
    / "final_model_bundle.joblib",

    PROCESSED_DIR
    / "model_data"
    / "final_evaluation"
    / "final_evaluation_lock.json",

    PROCESSED_DIR
    / "forecasts"
    / "tracking"
    / "forecast_registry.sqlite3",
]

STAGE_TIMEOUT_SECONDS = 300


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

    require(
        path.is_file(),
        f"Protected file does not exist: {path}",
    )

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def load_json(path):

    require(
        path.is_file(),
        f"Required report missing: {path}",
    )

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


# ============================================================
# Original source protection
# ============================================================

def capture_protected_hashes():

    hashes = {
        path: file_sha256(path)
        for path in PROTECTED_PATHS
    }

    print(
        "Protected project files: "
        f"{len(hashes)}"
    )

    return hashes


def verify_protected_hashes(original_hashes):

    for path, expected_hash in original_hashes.items():

        require(
            file_sha256(path) == expected_hash,
            f"Protected project file changed: {path}",
        )

    print("Protected project files: UNCHANGED")

    return True


# ============================================================
# Pipeline stage execution
# ============================================================

def run_stage(
    stage_name,
    module_name,
    arguments=None,
):

    if arguments is None:

        arguments = []

    heading(
        f"PIPELINE STAGE: {stage_name}"
    )

    command = [
        sys.executable,
        "-m",
        module_name,
        *arguments,
    ]

    started_at = utc_now()

    try:

        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
            timeout=STAGE_TIMEOUT_SECONDS,
        )

    except subprocess.TimeoutExpired:

        print(f"Stage timed out: {stage_name}")

        return {
            "stage": stage_name,
            "module": module_name,
            "status": "FAILED",
            "reason": "stage_timeout",
            "started_at_utc": started_at,
            "finished_at_utc": utc_now(),
        }

    stage_result = {
        "stage": stage_name,
        "module": module_name,
        "return_code": result.returncode,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "status": (
            "PASSED"
            if result.returncode == 0
            else "FAILED"
        ),
    }

    print(
        f"Pipeline stage {stage_name}: "
        f"{stage_result['status']}"
    )

    return stage_result


# ============================================================
# Input source availability
# ============================================================

def assess_source_availability(trading_date):

    try:

        sources = locate_source_files(
            trading_date
        )

    except RuntimeError as error:

        return {
            "status": "BLOCKED",
            "reason": str(error),
            "sources": [],
        }

    source_records = [
        {
            "path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "filename": path.name,
            "sha256": file_sha256(path),
        }
        for path in sources
    ]

    return {
        "status": "PASSED",
        "reason": None,
        "sources": source_records,
    }


# ============================================================
# Quality gate inspection
# ============================================================

def load_current_quality_gate(trading_date):

    mapping = load_configured_mapping()

    sources = locate_source_files(
        trading_date
    )

    batch_id, identity = build_batch_identity(
        trading_date,
        sources,
        mapping,
    )

    manifest_path = (
        QUALITY_DIR
        / trading_date
        / batch_id
        / "quality_manifest.json"
    )

    quality = load_json(
        manifest_path
    )

    require(
        quality["batch_id"] == batch_id,
        "Quality report batch identity mismatch.",
    )

    require(
        quality["trading_date"] == trading_date,
        "Quality report session mismatch.",
    )

    require(
        quality["assessed_records"] == len(mapping),
        "Quality report instrument count mismatch.",
    )

    required_approval_fields = [
        "corporate_action_verified",
        "price_basis_verified",
        "session_completeness_verified",
        "volume_semantics_verified",
        "instrument_identity_verified",
    ]

    blockers = [
        field
        for field in required_approval_fields
        if quality.get(field) is not True
    ]

    require(
        quality["promotion_approved_records"] == 0,
        "Unexpected production-approved records.",
    )

    require(
        quality["promotion_status"] == "BLOCKED",
        "Unexpected quality gate promotion status.",
    )

    return {
        "batch_id": batch_id,
        "quality_manifest": str(
            manifest_path.relative_to(PROJECT_ROOT)
        ),
        "assessed_records": quality[
            "assessed_records"
        ],
        "quality_status_counts": quality[
            "quality_status_counts"
        ],
        "promotion_status": "BLOCKED",
        "approval_blockers": blockers,
    }


# ============================================================
# Unexecuted downstream stages
# ============================================================

def skipped_downstream_stages(reason):

    return [
        {
            "stage": stage,
            "status": "NOT_EXECUTED",
            "reason": reason,
        }
        for stage in [
            "consolidated_market_update",
            "database_update",
            "feature_refresh",
            "inference_refresh",
            "forecast_generation",
            "forecast_publication",
        ]
    ]


# ============================================================
# Pipeline report
# ============================================================

def save_pipeline_report(
    report,
    original_hashes,
):

    heading("PROTECTED SOURCE VERIFICATION")

    try:

        verify_protected_hashes(
            original_hashes
        )

        report[
            "protected_sources_unchanged"
        ] = True

    except RuntimeError as error:

        report[
            "protected_sources_unchanged"
        ] = False

        report["pipeline_status"] = "FAILED"

        report[
            "source_integrity_error"
        ] = str(error)

    report["finished_at_utc"] = utc_now()

    report["protected_source_hashes"] = {
        str(path.relative_to(PROJECT_ROOT)): digest
        for path, digest in original_hashes.items()
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        OUTPUT_DIR
        / (
            "historical_pipeline_"
            f"{report['trading_date']}.json"
        )
    )

    save_json(
        report,
        report_path,
    )

    heading("FINAL PIPELINE SUMMARY")

    print(
        "Trading session: "
        f"{report['trading_date']}"
    )

    print(
        "Pipeline execution status: "
        f"{report['pipeline_status']}"
    )

    for stage in report["stages"]:

        print(
            f"{stage['stage']}: "
            f"{stage['status']}"
        )

    print("Production promotion: BLOCKED")
    print("Live forecasting: DISABLED")
    print("Model retraining: NOT PERFORMED")
    print("Held-out evaluation: NOT RERUN")

    print(
        "Protected sources unchanged: "
        f"{report['protected_sources_unchanged']}"
    )

    print(
        f"Pipeline report: {report_path}"
    )

    return report_path


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the historical daily ingestion "
            "pipeline in staging-only mode."
        )
    )

    parser.add_argument(
        "--trading-date",
        required=True,
    )

    parser.add_argument(
        "--historical-snapshot",
        action="store_true",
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

    heading("AUTOMATED DAILY PIPELINE ORCHESTRATION")

    print(f"Trading session: {trading_date}")
    print("Execution mode: HISTORICAL STAGING ONLY")
    print("Live execution: DISABLED")

    original_hashes = capture_protected_hashes()

    report = {
        "started_at_utc": utc_now(),
        "trading_date": trading_date,
        "execution_mode": "historical_staging_only",
        "pipeline_status": "RUNNING",
        "production_promotion_approved": False,
        "live_forecasting_enabled": False,
        "model_retraining_performed": False,
        "held_out_evaluation_rerun": False,
        "stages": [],
    }

    heading("SOURCE FILE PREFLIGHT")

    availability = assess_source_availability(
        trading_date
    )

    report["source_availability"] = (
        availability
    )

    report["stages"].append(
        {
            "stage": "source_file_preflight",
            "status": availability["status"],
            "reason": availability["reason"],
        }
    )

    # --------------------------------------------------------
    # Missing or conflicting source files
    # --------------------------------------------------------

    if availability["status"] != "PASSED":

        print(
            "Pipeline blocked: "
            f"{availability['reason']}"
        )

        report["pipeline_status"] = (
            "BLOCKED_MISSING_OR_CONFLICTING_SOURCE"
        )

        report["stages"].extend(
            {
                "stage": name,
                "status": "NOT_EXECUTED",
                "reason": "source_preflight_blocked",
            }
            for name in [
                "universe_registry",
                "symbol_mapping",
                "incremental_ingestion",
                "data_quality_gate",
            ]
        )

        report["stages"].extend(
            skipped_downstream_stages(
                "source_preflight_blocked"
            )
        )

        save_pipeline_report(
            report,
            original_hashes,
        )

        require(
            report["pipeline_status"] != "FAILED",
            "Protected source verification failed.",
        )

        print(
            "\nDAILY PIPELINE: "
            "CORRECTLY BLOCKED BY SOURCE PREFLIGHT"
        )

        return

    # Retain source file hashes throughout execution.

    for source in availability["sources"]:

        path = PROJECT_ROOT / source["path"]

        original_hashes[path] = source["sha256"]

    print("Required source files: AVAILABLE")
    print("Source provenance captured: PASSED")

    # --------------------------------------------------------
    # Execute staging pipeline
    # --------------------------------------------------------

    stages = [
        (
            "universe_registry",
            "src.ingestion.universe_registry",
            [],
        ),
        (
            "symbol_mapping",
            "src.ingestion.symbol_mapping",
            [],
        ),
        (
            "incremental_ingestion",
            "src.ingestion.incremental_ingestion",
            ["--trading-date", trading_date],
        ),
        (
            "data_quality_gate",
            "src.ingestion.data_quality_gate",
            ["--trading-date", trading_date],
        ),
    ]

    for position, stage in enumerate(stages):

        stage_name, module_name, arguments = stage

        result = run_stage(
            stage_name,
            module_name,
            arguments,
        )

        report["stages"].append(result)

        if result["status"] != "PASSED":

            report["pipeline_status"] = "FAILED"

            report["stages"].extend(
                {
                    "stage": remaining[0],
                    "status": "NOT_EXECUTED",
                    "reason": "upstream_stage_failed",
                }
                for remaining in stages[position + 1:]
            )

            report["stages"].extend(
                skipped_downstream_stages(
                    "upstream_stage_failed"
                )
            )

            save_pipeline_report(
                report,
                original_hashes,
            )

            raise RuntimeError(
                f"Pipeline stage failed: {stage_name}"
            )

    # --------------------------------------------------------
    # Production promotion protection
    # --------------------------------------------------------

    heading("PRODUCTION PROMOTION GATE")

    quality = load_current_quality_gate(
        trading_date
    )

    report["quality_gate"] = quality

    print(
        "Assessed market records: "
        f"{quality['assessed_records']}"
    )

    for blocker in quality["approval_blockers"]:

        print(f"Unverified requirement: {blocker}")

    print("Production promotion: BLOCKED")

    report["stages"].append(
        {
            "stage": "production_promotion_gate",
            "status": "BLOCKED",
            "reason": "production_validation_incomplete",
        }
    )

    report["stages"].extend(
        skipped_downstream_stages(
            "production_promotion_not_approved"
        )
    )

    report["pipeline_status"] = (
        "STAGING_COMPLETE_PROMOTION_BLOCKED"
    )

    save_pipeline_report(
        report,
        original_hashes,
    )

    require(
        report["pipeline_status"] != "FAILED",
        "Protected source verification failed.",
    )

    print(
        "\nAUTOMATED HISTORICAL DAILY PIPELINE: PASSED"
    )


if __name__ == "__main__":
    main()