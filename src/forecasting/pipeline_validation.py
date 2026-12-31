from __future__ import annotations

import hashlib
import json
import sqlite3

from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.forecast_tracking import (
    load_snapshot,
    validate_snapshot,
    verify_archive,
    load_market_data,
    reconcile_archive,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_DATA_DIR = PROCESSED_DIR / "model_data"

FORECAST_DIR = PROCESSED_DIR / "forecasts"

TRACKING_DIR = FORECAST_DIR / "tracking"

READINESS_DIR = FORECAST_DIR / "readiness"

FINAL_EVALUATION_DIR = MODEL_DATA_DIR / "final_evaluation"

MODEL_BUNDLE_PATH = (
    PROJECT_ROOT
    / "models"
    / "final_evaluation"
    / "final_model_bundle.joblib"
)

EVALUATION_LOCK_PATH = (
    FINAL_EVALUATION_DIR
    / "final_evaluation_lock.json"
)

EVALUATION_MANIFEST_PATH = (
    FINAL_EVALUATION_DIR
    / "final_evaluation_manifest.json"
)

MARKET_DATA_PATH = (
    PROCESSED_DIR
    / "consolidated"
    / "daily_market_data.parquet"
)

FEATURE_DATA_PATH = (
    PROCESSED_DIR
    / "features"
    / "daily_features_full.parquet"
)

INFERENCE_PATH = (
    MODEL_DATA_DIR
    / "latest_features.parquet"
)

DATABASE_PATH = (
    TRACKING_DIR
    / "forecast_registry.sqlite3"
)

RECONCILIATION_PATH = (
    TRACKING_DIR
    / "latest_reconciliation.csv"
)

TRACKING_SUMMARY_PATH = (
    TRACKING_DIR
    / "tracking_summary.json"
)

READINESS_PATH = (
    READINESS_DIR
    / "latest_readiness.json"
)

OUTPUT_DIR = FORECAST_DIR / "validation"

PRICE_NAMES = ["open", "high", "low", "close"]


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


def load_json(path):

    require(
        path.is_file(),
        f"Missing required file: {path}",
    )

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        return json.load(handle)


def file_sha256(path):

    require(
        path.is_file(),
        f"Missing required file: {path}",
    )

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


# ============================================================
# Frozen model integrity
# ============================================================

def validate_frozen_model():

    evaluation = load_json(
        EVALUATION_MANIFEST_PATH
    )

    bundle_hash = file_sha256(
        MODEL_BUNDLE_PATH
    )

    lock_hash = file_sha256(
        EVALUATION_LOCK_PATH
    )

    require(
        evaluation["model_bundle_sha256"]
        == bundle_hash,
        "Frozen model bundle hash mismatch.",
    )

    require(
        evaluation["configuration_lock_sha256"]
        == lock_hash,
        "Frozen configuration lock hash mismatch.",
    )

    require(
        evaluation["test_evaluated"] is True,
        "Final held-out evaluation is incomplete.",
    )

    require(
        evaluation["production_model_approved"] is False,
        "Unexpected production model approval.",
    )

    print("Frozen model bundle: VERIFIED")
    print("Configuration lock: VERIFIED")
    print("Held-out evaluation status: VERIFIED")
    print("Production approval restriction: PASSED")

    return bundle_hash


# ============================================================
# Inference dataset integrity
# ============================================================

def validate_inference(snapshot):

    inference = pd.read_parquet(
        INFERENCE_PATH
    )

    forecasts = snapshot["frame"]

    require(
        len(inference) == len(forecasts),
        "Inference and forecast counts differ.",
    )

    require(
        not inference["ticker"].duplicated().any(),
        "Duplicate inference tickers.",
    )

    require(
        not any(
            column.startswith("target_")
            for column in inference.columns
        ),
        "Future targets found in inference data.",
    )

    require(
        set(inference["ticker"])
        == set(forecasts["ticker"]),
        "Inference and forecast universes differ.",
    )

    inference_dates = pd.to_datetime(
        inference["trading_date"]
    ).dt.strftime("%Y-%m-%d")

    forecast_dates = pd.to_datetime(
        forecasts["data_as_of"]
    ).dt.strftime("%Y-%m-%d")

    require(
        inference_dates.nunique() == 1,
        "Multiple inference snapshot dates.",
    )

    require(
        inference_dates.iloc[0]
        == forecast_dates.iloc[0],
        "Inference and forecast dates differ.",
    )

    matched = forecasts.merge(
        inference[["ticker", "close"]],
        on="ticker",
        validate="one_to_one",
    )

    np.testing.assert_allclose(
        matched["reference_close"],
        matched["close"],
        atol=1e-6,
        rtol=1e-8,
    )

    print("Inference record coverage: PASSED")
    print("Inference stock universe: PASSED")
    print("Inference chronology: PASSED")
    print("Future target exclusion: PASSED")
    print("Forecast reference prices: PASSED")

    return inference


# ============================================================
# Readiness protection
# ============================================================

def validate_readiness(snapshot):

    current = load_json(
        READINESS_PATH
    )

    require(
        current["simulated_assessment"] is False,
        "Current readiness report is simulated.",
    )

    require(
        current["live_forecasting_enabled"] is False,
        "Live forecasting unexpectedly enabled.",
    )

    require(
        current["official_live_feed_verified"] is False,
        "Unexpected official live-feed approval.",
    )

    require(
        current["production_model_approved"] is False,
        "Unexpected production approval.",
    )

    snapshot_date = pd.Timestamp(
        snapshot["manifest"]["data_as_of"]
    )

    simulated_path = (
        READINESS_DIR
        / (
            "simulated_readiness_"
            f"{snapshot_date:%Y%m%d}"
            "_190000.json"
        )
    )

    simulated = load_json(simulated_path)

    require(
        simulated["simulated_assessment"] is True,
        "Historical readiness report is not simulated.",
    )

    require(
        simulated["data_ready"] is True,
        "Historical readiness simulation failed.",
    )

    require(
        simulated["status"] == "DATA_READINESS_PASSED",
        "Invalid simulated readiness status.",
    )

    require(
        simulated["live_forecasting_enabled"] is False,
        "Simulation unexpectedly enabled live forecasting.",
    )

    require(
        pd.Timestamp(simulated["snapshot_date"])
        == snapshot_date,
        "Simulated readiness snapshot date mismatch.",
    )

    if current["data_ready"] is False:

        require(
            current["status"] == "BLOCKED",
            "Unready data was not blocked.",
        )

        require(
            bool(current["blockers"]),
            "Blocked readiness report has no reasons.",
        )

    else:

        require(
            current["status"] == "DATA_READINESS_PASSED",
            "Invalid current readiness status.",
        )

    print(
        "Current readiness status: "
        f"{current['status']}"
    )

    print("Current readiness report: VERIFIED")
    print("Simulated readiness report: VERIFIED")
    print("Live forecasting isolation: PASSED")

    return current


# ============================================================
# Archive protection tests
# ============================================================

def expect_integrity_error(
    connection,
    statement,
    description,
):

    try:

        connection.execute(statement)

    except sqlite3.IntegrityError:

        connection.rollback()

        print(f"{description}: PASSED")

        return

    connection.rollback()

    raise RuntimeError(
        f"{description}: FAILED"
    )


def validate_archive_protection(connection):

    # Use an isolated in-memory copy.
    # The original forecast archive is never modified.

    test_connection = sqlite3.connect(
        ":memory:"
    )

    try:

        connection.backup(test_connection)

        original_count = test_connection.execute(
            """
            SELECT COUNT(*)
            FROM forecast_archive
            """
        ).fetchone()[0]

        require(
            original_count > 0,
            "Archive protection test requires records.",
        )

        expect_integrity_error(
            test_connection,
            """
            INSERT INTO forecast_archive
            SELECT *
            FROM forecast_archive
            LIMIT 1
            """,
            "Duplicate insertion protection",
        )

        expect_integrity_error(
            test_connection,
            """
            UPDATE forecast_archive
            SET record_count = record_count + 1
            """,
            "Archive update protection",
        )

        expect_integrity_error(
            test_connection,
            """
            DELETE FROM forecast_archive
            """,
            "Archive deletion protection",
        )

        final_count = test_connection.execute(
            """
            SELECT COUNT(*)
            FROM forecast_archive
            """
        ).fetchone()[0]

        require(
            original_count == final_count,
            "Archive protection changed record count.",
        )

        print("Isolated archive integrity test: PASSED")

    finally:

        test_connection.close()


# ============================================================
# Archive and reconciliation integrity
# ============================================================

def validate_tracking(snapshot):

    require(
        DATABASE_PATH.is_file(),
        "Forecast archive is missing.",
    )

    database_uri = (
        DATABASE_PATH.resolve().as_uri()
        + "?mode=ro"
    )

    with sqlite3.connect(
        database_uri,
        uri=True,
    ) as connection:

        snapshot_count, forecast_count = (
            verify_archive(connection)
        )

        archived = connection.execute(
            """
            SELECT
                record_count,
                prospective_eligible
            FROM forecast_archive
            WHERE snapshot_id = ?
            """,
            (snapshot["snapshot_id"],),
        ).fetchone()

        require(
            archived is not None,
            "Current forecast is not archived.",
        )

        require(
            archived[0]
            == len(snapshot["frame"]),
            "Current archive record count mismatch.",
        )

        require(
            archived[1] == 0,
            "Historical forecast marked as prospective.",
        )

        print("Current forecast archive membership: PASSED")

        validate_archive_protection(
            connection
        )

        market = load_market_data()

        expected = reconcile_archive(
            connection,
            market,
        )

    stored = pd.read_csv(
        RECONCILIATION_PATH
    )

    key_columns = [
        "snapshot_id",
        "ticker",
        "data_as_of",
        "forecast_session",
    ]

    comparison_columns = (
        key_columns
        + [
            "reference_close",
            "market_reference_close",
        ]
        + [
            f"{method}_{target}"
            for method in [
                "benchmark",
                "experimental",
                "actual",
            ]
            for target in PRICE_NAMES
        ]
        + [
            "reconciliation_status",
            "prospective_eligible",
            "performance_metrics_eligible",
            "price_basis_verified",
        ]
    )

    expected = expected[
        comparison_columns
    ].sort_values(
        key_columns
    ).reset_index(drop=True)

    stored = stored[
        comparison_columns
    ].sort_values(
        key_columns
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected,
        stored,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-8,
    )

    require(
        len(stored) == forecast_count,
        "Tracking record count mismatch.",
    )

    require(
        not stored["prospective_eligible"].any(),
        "Historical forecasts entered prospective evaluation.",
    )

    require(
        not stored["performance_metrics_eligible"].any(),
        "Historical forecasts entered performance evaluation.",
    )

    summary = load_json(
        TRACKING_SUMMARY_PATH
    )

    require(
        summary["archived_snapshots"]
        == snapshot_count,
        "Tracking snapshot summary mismatch.",
    )

    require(
        summary["archived_forecasts"]
        == forecast_count,
        "Tracking forecast summary mismatch.",
    )

    require(
        summary["prospective_forecasts"] == 0,
        "Unexpected prospective forecasts.",
    )

    require(
        summary["performance_eligible_forecasts"] == 0,
        "Unexpected performance-eligible forecasts.",
    )

    require(
        summary["market_source_sha256"]
        == file_sha256(MARKET_DATA_PATH),
        "Tracking market source hash mismatch.",
    )

    print("Reconciliation reproducibility: PASSED")
    print("Tracking report consistency: PASSED")
    print("Historical performance exclusion: PASSED")

    return snapshot_count, forecast_count


# ============================================================
# Main
# ============================================================

def main():

    heading(
        "END-TO-END FORECASTING PIPELINE VALIDATION"
    )

    snapshot = load_snapshot()

    protected_paths = [
        MODEL_BUNDLE_PATH,
        EVALUATION_LOCK_PATH,
        EVALUATION_MANIFEST_PATH,
        MARKET_DATA_PATH,
        FEATURE_DATA_PATH,
        INFERENCE_PATH,
        DATABASE_PATH,
        RECONCILIATION_PATH,
        TRACKING_SUMMARY_PATH,
        READINESS_PATH,
        *snapshot["source_paths"],
    ]

    original_hashes = {
        path: file_sha256(path)
        for path in protected_paths
    }

    heading("FROZEN MODEL VALIDATION")

    bundle_hash = validate_frozen_model()

    heading("FORECAST SNAPSHOT VALIDATION")

    metadata = validate_snapshot(snapshot)

    require(
        metadata["bundle_hash"] == bundle_hash,
        "Forecast uses a different model bundle.",
    )

    print("Forecast model provenance: PASSED")

    heading("INFERENCE DATASET VALIDATION")

    inference = validate_inference(snapshot)

    heading("DATA READINESS VALIDATION")

    readiness = validate_readiness(snapshot)

    heading("FORECAST TRACKING VALIDATION")

    snapshot_count, forecast_count = (
        validate_tracking(snapshot)
    )

    heading("ORIGINAL SOURCE INTEGRITY")

    for path, original_hash in original_hashes.items():

        require(
            file_sha256(path) == original_hash,
            f"Protected source modified: {path}",
        )

    print(
        "Protected source files: "
        f"{len(protected_paths)}"
    )

    print("Original market dataset: UNCHANGED")
    print("Original feature dataset: UNCHANGED")
    print("Original inference dataset: UNCHANGED")
    print("Frozen model bundle: UNCHANGED")
    print("Original forecast files: UNCHANGED")
    print("Forecast archive: UNCHANGED")

    heading("SAVING VALIDATION REPORT")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "status": "PASSED",
        "validation_type": (
            "historical_forecasting_integration"
        ),
        "generated_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "stocks": len(inference),
        "data_as_of": metadata["data_as_of"],
        "forecast_session": metadata[
            "forecast_session"
        ],
        "model_bundle_sha256": bundle_hash,
        "archived_snapshots": snapshot_count,
        "archived_forecasts": forecast_count,
        "prospective_forecasts": 0,
        "current_readiness_status": readiness[
            "status"
        ],
        "live_forecasting_enabled": False,
        "production_model_approved": False,
        "model_retraining_performed": False,
        "held_out_evaluation_rerun": False,
        "original_sources_unchanged": True,
        "validation_checks": {
            "frozen_model_integrity": True,
            "forecast_snapshot_integrity": True,
            "inference_alignment": True,
            "readiness_protection": True,
            "archive_integrity": True,
            "duplicate_protection": True,
            "update_protection": True,
            "delete_protection": True,
            "reconciliation_reproducibility": True,
            "historical_evaluation_isolation": True,
        },
        "source_hashes": {
            str(path.relative_to(PROJECT_ROOT)): digest
            for path, digest in original_hashes.items()
        },
    }

    report_path = (
        OUTPUT_DIR
        / "pipeline_validation_report.json"
    )

    temporary_path = report_path.with_suffix(
        ".tmp.json"
    )

    temporary_path.write_text(
        json.dumps(
            report,
            indent=4,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(report_path)

    print(
        "pipeline_validation_report.json: saved"
    )

    heading("FINAL SUMMARY")

    print(f"Stocks validated: {len(inference)}")
    print(f"Archived snapshots: {snapshot_count}")
    print(f"Archived forecasts: {forecast_count}")
    print("Prospective forecasts: 0")
    print("Frozen model integrity: PASSED")
    print("Inference alignment: PASSED")
    print("Data readiness protection: PASSED")
    print("Forecast archive protection: PASSED")
    print("Reconciliation reproducibility: PASSED")
    print("Historical forecast isolation: PASSED")
    print("Original sources: UNCHANGED")
    print("Model retraining: NOT PERFORMED")
    print("Held-out evaluation: NOT RERUN")
    print("Live forecasting: DISABLED")
    print("Production approval: NOT GRANTED")

    print(f"Validation report: {report_path}")

    print(
        "\nEND-TO-END FORECASTING PIPELINE: PASSED"
    )


if __name__ == "__main__":
    main()