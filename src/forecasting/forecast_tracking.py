from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from src.trading_calendar import next_trading_session


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FORECAST_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "forecasts"
)

SNAPSHOT_DIR = FORECAST_DIR / "historical_snapshots"

TRACKING_DIR = FORECAST_DIR / "tracking"

DATABASE_PATH = TRACKING_DIR / "forecast_registry.sqlite3"

MARKET_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consolidated"
    / "daily_market_data.parquet"
)

PRICE_NAMES = ["open", "high", "low", "close"]

DIRECTION_NAMES = ["bearish", "sideways", "bullish"]

REQUIRED_COLUMNS = [
    "ticker",
    "data_as_of",
    "forecast_session",
    "generated_at_utc",
    "reference_close",
    "forecast_mode",
    "forecast_status",
    "model_bundle_sha256",
    "experimental_ai_approved",
    "prediction_intervals_approved",
]

REQUIRED_COLUMNS += [
    f"{method}_{target}"
    for method in ["benchmark", "experimental"]
    for target in PRICE_NAMES
]

REQUIRED_COLUMNS += [
    f"{method}_probability_{direction}"
    for method in ["benchmark", "experimental"]
    for direction in DIRECTION_NAMES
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


def sha256_bytes(content):

    return hashlib.sha256(content).hexdigest()


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def utc_now():

    return datetime.now(timezone.utc).isoformat()


def date_string(value):

    return pd.Timestamp(value).strftime("%Y-%m-%d")


def unique_value(frame, column):

    values = frame[column].unique()

    require(
        len(values) == 1,
        f"Multiple values found in {column}.",
    )

    return values[0]


def atomic_csv(frame, path):

    temporary_path = path.with_suffix(".tmp.csv")

    frame.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)


# ============================================================
# Source forecast loading
# ============================================================

def locate_snapshot(snapshot_date=None):

    if snapshot_date:

        snapshot_date = date_string(snapshot_date)

        parquet_path = (
            SNAPSHOT_DIR
            / f"forecast_snapshot_{snapshot_date}.parquet"
        )

    else:

        candidates = sorted(
            SNAPSHOT_DIR.glob(
                "forecast_snapshot_*.parquet"
            )
        )

        require(
            len(candidates) > 0,
            "No historical forecast snapshots found.",
        )

        parquet_path = candidates[-1]

    json_path = parquet_path.with_suffix(".json")
    csv_path = parquet_path.with_suffix(".csv")

    for path in [
        parquet_path,
        json_path,
        csv_path,
    ]:

        require(
            path.is_file(),
            f"Missing forecast file: {path}",
        )

    return parquet_path, json_path, csv_path


def load_snapshot(snapshot_date=None):

    parquet_path, json_path, csv_path = (
        locate_snapshot(snapshot_date)
    )

    parquet_bytes = parquet_path.read_bytes()
    manifest_bytes = json_path.read_bytes()
    csv_bytes = csv_path.read_bytes()

    frame = pd.read_parquet(
        BytesIO(parquet_bytes)
    )

    manifest = json.loads(
        manifest_bytes.decode("utf-8-sig")
    )

    hashes = {
        "parquet_sha256": sha256_bytes(parquet_bytes),
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "csv_sha256": sha256_bytes(csv_bytes),
    }

    combined_hashes = (
        hashes["parquet_sha256"]
        + hashes["manifest_sha256"]
        + hashes["csv_sha256"]
    )

    snapshot_id = sha256_bytes(
        combined_hashes.encode("ascii")
    )

    return {
        "snapshot_id": snapshot_id,
        "frame": frame,
        "manifest": manifest,
        "parquet_bytes": parquet_bytes,
        "manifest_bytes": manifest_bytes,
        "csv_bytes": csv_bytes,
        "hashes": hashes,
        "source_paths": [
            parquet_path,
            json_path,
            csv_path,
        ],
    }


# ============================================================
# Snapshot validation
# ============================================================

def validate_snapshot(snapshot):

    frame = snapshot["frame"]
    manifest = snapshot["manifest"]

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in frame.columns
    ]

    require(
        not missing_columns,
        f"Missing forecast columns: {missing_columns}",
    )

    require(
        not frame.empty,
        "Forecast snapshot is empty.",
    )

    require(
        not frame[REQUIRED_COLUMNS].isna().any().any(),
        "Missing values in required forecast columns.",
    )

    require(
        not frame["ticker"].duplicated().any(),
        "Duplicate forecast tickers.",
    )

    require(
        not any(
            column.startswith("target_")
            for column in frame.columns
        ),
        "Future target columns found in forecast snapshot.",
    )

    data_as_of = date_string(
        unique_value(frame, "data_as_of")
    )

    forecast_session = date_string(
        unique_value(frame, "forecast_session")
    )

    expected_session = date_string(
        next_trading_session(
            pd.Timestamp(data_as_of)
        )
    )

    require(
        forecast_session == expected_session,
        "Forecast session does not follow the data session.",
    )

    require(
        unique_value(frame, "forecast_mode")
        == "historical_snapshot",
        "Only historical snapshot mode is supported.",
    )

    require(
        not frame["experimental_ai_approved"].any(),
        "Experimental AI approval must remain false.",
    )

    require(
        not frame["prediction_intervals_approved"].any(),
        "Prediction interval approval must remain false.",
    )

    require(
        manifest.get("prospective_forecast") is False,
        "Historical snapshot must not be prospective.",
    )

    require(
        manifest.get("live_data_verified") is False,
        "Unexpected live-data verification status.",
    )

    require(
        date_string(manifest["data_as_of"]) == data_as_of,
        "Manifest data date mismatch.",
    )

    require(
        date_string(manifest["forecast_session"])
        == forecast_session,
        "Manifest forecast session mismatch.",
    )

    require(
        int(manifest["records"]) == len(frame),
        "Manifest record count mismatch.",
    )

    bundle_hash = str(
        unique_value(frame, "model_bundle_sha256")
    )

    require(
        bundle_hash == manifest["model_bundle_sha256"],
        "Model bundle hash mismatch.",
    )

    generation_time = pd.to_datetime(
        frame["generated_at_utc"],
        utc=True,
        errors="raise",
    )

    require(
        generation_time.nunique() == 1,
        "Multiple forecast generation timestamps.",
    )

    require(
        generation_time.max()
        <= pd.Timestamp.now(tz="UTC"),
        "Forecast generation timestamp is in the future.",
    )

    close = frame["reference_close"].to_numpy(
        dtype=float
    )

    require(
        np.isfinite(close).all()
        and (close > 0).all(),
        "Invalid reference closing prices.",
    )

    for method in ["benchmark", "experimental"]:

        price_columns = [
            f"{method}_{target}"
            for target in PRICE_NAMES
        ]

        prices = frame[price_columns].to_numpy(
            dtype=float
        )

        require(
            np.isfinite(prices).all(),
            f"{method}: non-finite forecasts.",
        )

        require(
            (prices > 0).all(),
            f"{method}: nonpositive forecasts.",
        )

        predicted_open = prices[:, 0]
        predicted_high = prices[:, 1]
        predicted_low = prices[:, 2]
        predicted_close = prices[:, 3]

        require(
            (
                predicted_high
                >= np.maximum(
                    predicted_open,
                    predicted_close,
                )
            ).all(),
            f"{method}: invalid predicted high.",
        )

        require(
            (
                predicted_low
                <= np.minimum(
                    predicted_open,
                    predicted_close,
                )
            ).all(),
            f"{method}: invalid predicted low.",
        )

        probability_columns = [
            f"{method}_probability_{direction}"
            for direction in DIRECTION_NAMES
        ]

        probabilities = frame[
            probability_columns
        ].to_numpy(dtype=float)

        require(
            np.isfinite(probabilities).all(),
            f"{method}: invalid probabilities.",
        )

        require(
            (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all(),
            f"{method}: probabilities outside [0, 1].",
        )

        require(
            np.allclose(
                probabilities.sum(axis=1),
                1.0,
                atol=1e-6,
                rtol=0,
            ),
            f"{method}: probabilities do not sum to one.",
        )

    print("Forecast schema validation: PASSED")
    print("Forecast uniqueness: PASSED")
    print("Trading session alignment: PASSED")
    print("Manifest reconciliation: PASSED")
    print("OHLC consistency: PASSED")
    print("Probability consistency: PASSED")
    print("Historical evaluation isolation: PASSED")

    return {
        "data_as_of": data_as_of,
        "forecast_session": forecast_session,
        "generated_at_utc": generation_time.iloc[0].isoformat(),
        "bundle_hash": bundle_hash,
        "records": len(frame),
    }


# ============================================================
# Forecast archive
# ============================================================

def initialize_database(connection):

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS forecast_archive (
            snapshot_id TEXT PRIMARY KEY,
            data_as_of TEXT NOT NULL,
            forecast_session TEXT NOT NULL,
            generated_at_utc TEXT NOT NULL,
            registered_at_utc TEXT NOT NULL,
            model_bundle_sha256 TEXT NOT NULL,
            forecast_mode TEXT NOT NULL,
            record_count INTEGER NOT NULL,
            prospective_eligible INTEGER NOT NULL
                CHECK (prospective_eligible = 0),
            parquet_sha256 TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            csv_sha256 TEXT NOT NULL,
            parquet_content BLOB NOT NULL,
            manifest_content BLOB NOT NULL,
            csv_content BLOB NOT NULL
        )
        """
    )

    connection.execute(
        """
        CREATE TRIGGER IF NOT EXISTS
            prevent_forecast_update
        BEFORE UPDATE ON forecast_archive
        BEGIN
            SELECT RAISE(
                ABORT,
                'Archived forecasts cannot be modified'
            );
        END
        """
    )

    connection.execute(
        """
        CREATE TRIGGER IF NOT EXISTS
            prevent_forecast_delete
        BEFORE DELETE ON forecast_archive
        BEGIN
            SELECT RAISE(
                ABORT,
                'Archived forecasts cannot be deleted'
            );
        END
        """
    )

    connection.commit()


def register_snapshot(connection, snapshot, metadata):

    snapshot_id = snapshot["snapshot_id"]

    existing = connection.execute(
        """
        SELECT snapshot_id
        FROM forecast_archive
        WHERE snapshot_id = ?
        """,
        (snapshot_id,),
    ).fetchone()

    if existing is not None:

        print("Forecast already registered.")
        print("Duplicate archive entry: PREVENTED")

        return False

    hashes = snapshot["hashes"]

    with connection:

        connection.execute(
            """
            INSERT INTO forecast_archive (
                snapshot_id,
                data_as_of,
                forecast_session,
                generated_at_utc,
                registered_at_utc,
                model_bundle_sha256,
                forecast_mode,
                record_count,
                prospective_eligible,
                parquet_sha256,
                manifest_sha256,
                csv_sha256,
                parquet_content,
                manifest_content,
                csv_content
            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?
            )
            """,
            (
                snapshot_id,
                metadata["data_as_of"],
                metadata["forecast_session"],
                metadata["generated_at_utc"],
                utc_now(),
                metadata["bundle_hash"],
                "historical_snapshot",
                metadata["records"],
                0,
                hashes["parquet_sha256"],
                hashes["manifest_sha256"],
                hashes["csv_sha256"],
                snapshot["parquet_bytes"],
                snapshot["manifest_bytes"],
                snapshot["csv_bytes"],
            ),
        )

    print("Forecast snapshot: REGISTERED")
    print("Original forecast files: PRESERVED")

    return True


def verify_archive(connection):

    rows = connection.execute(
        """
        SELECT
            snapshot_id,
            record_count,
            prospective_eligible,
            parquet_sha256,
            manifest_sha256,
            csv_sha256,
            parquet_content,
            manifest_content,
            csv_content
        FROM forecast_archive
        """
    ).fetchall()

    total_records = 0

    for row in rows:

        (
            snapshot_id,
            record_count,
            prospective_eligible,
            parquet_hash,
            manifest_hash,
            csv_hash,
            parquet_content,
            manifest_content,
            csv_content,
        ) = row

        require(
            sha256_bytes(parquet_content) == parquet_hash,
            "Archived Parquet integrity failure.",
        )

        require(
            sha256_bytes(manifest_content) == manifest_hash,
            "Archived manifest integrity failure.",
        )

        require(
            sha256_bytes(csv_content) == csv_hash,
            "Archived CSV integrity failure.",
        )

        expected_id = sha256_bytes(
            (
                parquet_hash
                + manifest_hash
                + csv_hash
            ).encode("ascii")
        )

        require(
            expected_id == snapshot_id,
            "Archived snapshot identifier mismatch.",
        )

        require(
            prospective_eligible == 0,
            "Historical forecast marked as prospective.",
        )

        frame = pd.read_parquet(
            BytesIO(parquet_content)
        )

        require(
            len(frame) == record_count,
            "Archived record count mismatch.",
        )

        total_records += record_count

    print("Archive file integrity: PASSED")
    print("Archive record integrity: PASSED")
    print("Prospective exclusion: PASSED")

    return len(rows), total_records


# ============================================================
# Market data loading
# ============================================================

def load_market_data():

    require(
        MARKET_DATA_PATH.is_file(),
        f"Market dataset not found: {MARKET_DATA_PATH}",
    )

    market = pd.read_parquet(MARKET_DATA_PATH)

    required = [
        "ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
    ]

    missing = [
        column
        for column in required
        if column not in market.columns
    ]

    require(
        not missing,
        f"Missing market columns: {missing}",
    )

    market = market.copy()

    market["trading_date"] = pd.to_datetime(
        market["trading_date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    require(
        not market.duplicated(
            subset=["ticker", "trading_date"]
        ).any(),
        "Duplicate market observations.",
    )

    print(
        "Latest available market date: "
        f"{market['trading_date'].max()}"
    )

    print("Market key integrity: PASSED")

    return market


# ============================================================
# Actual market reconciliation
# ============================================================

def reconcile_forecast(frame, market, snapshot_id):

    output = frame[
        [
            "ticker",
            "data_as_of",
            "forecast_session",
            "reference_close",
        ]
        + [
            f"{method}_{target}"
            for method in ["benchmark", "experimental"]
            for target in PRICE_NAMES
        ]
    ].copy()

    output["data_as_of"] = pd.to_datetime(
        output["data_as_of"]
    ).dt.strftime("%Y-%m-%d")

    output["forecast_session"] = pd.to_datetime(
        output["forecast_session"]
    ).dt.strftime("%Y-%m-%d")

    reference = market[
        ["ticker", "trading_date", "close"]
    ].rename(
        columns={
            "trading_date": "data_as_of",
            "close": "market_reference_close",
        }
    )

    output = output.merge(
        reference,
        on=["ticker", "data_as_of"],
        how="left",
        validate="one_to_one",
    )

    actual = market[
        ["ticker", "trading_date"] + PRICE_NAMES
    ].rename(
        columns={
            "trading_date": "forecast_session",
            **{
                target: f"actual_{target}"
                for target in PRICE_NAMES
            },
        }
    )

    output = output.merge(
        actual,
        on=["ticker", "forecast_session"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    actual_available = output["_merge"].eq("both")

    reference_available = (
        output["market_reference_close"].notna()
    )

    reference_matches = (
        reference_available
        & np.isclose(
            output["reference_close"],
            output["market_reference_close"],
            atol=1e-6,
            rtol=1e-8,
        )
    )

    actual_prices = output[
        [f"actual_{target}" for target in PRICE_NAMES]
    ].to_numpy(dtype=float)

    valid_actual_prices = (
        np.isfinite(actual_prices).all(axis=1)
        & (actual_prices > 0).all(axis=1)
        & (
            actual_prices[:, 1]
            >= np.maximum(
                actual_prices[:, 0],
                actual_prices[:, 3],
            )
        )
        & (
            actual_prices[:, 2]
            <= np.minimum(
                actual_prices[:, 0],
                actual_prices[:, 3],
            )
        )
    )

    output["reconciliation_status"] = np.select(
        [
            ~reference_matches,
            ~actual_available,
            ~valid_actual_prices,
        ],
        [
            "reference_price_mismatch",
            "awaiting_market_data",
            "invalid_actual_market_data",
        ],
        default="actuals_available_basis_unverified",
    )

    output["snapshot_id"] = snapshot_id

    output["forecast_mode"] = "historical_snapshot"

    output["prospective_eligible"] = False

    output["performance_metrics_eligible"] = False

    output["price_basis_verified"] = False

    output["reconciled_at_utc"] = utc_now()

    output = output.drop(columns="_merge")

    require(
        len(output) == len(frame),
        "Reconciliation changed forecast record count.",
    )

    require(
        not output["prospective_eligible"].any(),
        "Historical forecasts entered prospective evaluation.",
    )

    return output


def reconcile_archive(connection, market):

    archived = connection.execute(
        """
        SELECT
            snapshot_id,
            parquet_content
        FROM forecast_archive
        ORDER BY data_as_of, generated_at_utc
        """
    ).fetchall()

    reconciliations = []

    for snapshot_id, content in archived:

        frame = pd.read_parquet(
            BytesIO(content)
        )

        result = reconcile_forecast(
            frame,
            market,
            snapshot_id,
        )

        reconciliations.append(result)

    require(
        bool(reconciliations),
        "Forecast archive is empty.",
    )

    return pd.concat(
        reconciliations,
        ignore_index=True,
    )


# ============================================================
# Reconciliation self-tests
# ============================================================

def run_reconciliation_self_tests():

    forecast = pd.DataFrame(
        {
            "ticker": ["TEST"],
            "data_as_of": ["2026-12-18"],
            "forecast_session": ["2026-12-21"],
            "reference_close": [100.0],
            **{
                f"{method}_{target}": [100.0]
                for method in [
                    "benchmark",
                    "experimental",
                ]
                for target in PRICE_NAMES
            },
        }
    )

    market = pd.DataFrame(
        {
            "ticker": ["TEST"],
            "trading_date": ["2026-12-18"],
            "open": [99.0],
            "high": [101.0],
            "low": [98.0],
            "close": [100.0],
        }
    )

    pending = reconcile_forecast(
        forecast,
        market,
        "self_test",
    )

    require(
        pending["reconciliation_status"].iloc[0]
        == "awaiting_market_data",
        "Pending market reconciliation self-test failed.",
    )

    actual = pd.DataFrame(
        {
            "ticker": ["TEST"],
            "trading_date": ["2026-12-21"],
            "open": [101.0],
            "high": [104.0],
            "low": [100.0],
            "close": [103.0],
        }
    )

    complete_market = pd.concat(
        [market, actual],
        ignore_index=True,
    )

    matched = reconcile_forecast(
        forecast,
        complete_market,
        "self_test",
    )

    require(
        matched["reconciliation_status"].iloc[0]
        == "actuals_available_basis_unverified",
        "Actual market reconciliation self-test failed.",
    )

    require(
        matched["actual_close"].iloc[0] == 103.0,
        "Actual price matching self-test failed.",
    )

    require(
        not matched["performance_metrics_eligible"].any(),
        "Historical evaluation exclusion self-test failed.",
    )

    incorrect_reference = market.copy()

    incorrect_reference["close"] = 99.0

    rejected = reconcile_forecast(
        forecast,
        incorrect_reference,
        "self_test",
    )

    require(
        rejected["reconciliation_status"].iloc[0]
        == "reference_price_mismatch",
        "Reference price protection self-test failed.",
    )

    print("Pending market data detection: PASSED")
    print("Available actual price matching: PASSED")
    print("Reference price protection: PASSED")
    print("Historical performance exclusion: PASSED")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Archive and reconcile historical forecasts."
        )
    )

    parser.add_argument(
        "--snapshot-date",
        default=None,
        help="Snapshot date in YYYY-MM-DD format.",
    )

    args = parser.parse_args()

    heading("FORECAST TRACKING AND RECONCILIATION")

    TRACKING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    heading("SOURCE FORECAST VALIDATION")

    snapshot = load_snapshot(
        args.snapshot_date
    )

    metadata = validate_snapshot(snapshot)

    source_hashes = {
        path: file_sha256(path)
        for path in snapshot["source_paths"]
    }

    market_hash = file_sha256(
        MARKET_DATA_PATH
    )

    print(f"Stocks forecast: {metadata['records']}")
    print(f"Data as of: {metadata['data_as_of']}")

    print(
        "Forecast session: "
        f"{metadata['forecast_session']}"
    )

    print("Forecast classification: HISTORICAL DEMONSTRATION")

    heading("RECONCILIATION SELF-TESTS")

    run_reconciliation_self_tests()

    heading("FORECAST ARCHIVE")

    with sqlite3.connect(DATABASE_PATH) as connection:

        initialize_database(connection)

        register_snapshot(
            connection,
            snapshot,
            metadata,
        )

        snapshot_count, forecast_count = (
            verify_archive(connection)
        )

        heading("ACTUAL MARKET RECONCILIATION")

        market = load_market_data()

        reconciled = reconcile_archive(
            connection,
            market,
        )

    require(
        len(reconciled) == forecast_count,
        "Archive reconciliation count mismatch.",
    )

    status_counts = (
        reconciled["reconciliation_status"]
        .value_counts()
        .to_dict()
    )

    heading("RECONCILIATION STATUS")

    display_columns = [
        "ticker",
        "data_as_of",
        "forecast_session",
        "benchmark_close",
        "experimental_close",
        "actual_close",
        "reconciliation_status",
    ]

    print(
        reconciled[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    for path, original_hash in source_hashes.items():

        require(
            file_sha256(path) == original_hash,
            f"Source forecast modified: {path}",
        )

    require(
        file_sha256(MARKET_DATA_PATH) == market_hash,
        "Original market dataset modified.",
    )

    heading("SAVING TRACKING RESULTS")

    reconciliation_path = (
        TRACKING_DIR
        / "latest_reconciliation.csv"
    )

    atomic_csv(
        reconciled,
        reconciliation_path,
    )

    report = {
        "generated_at_utc": utc_now(),
        "archived_snapshots": snapshot_count,
        "archived_forecasts": forecast_count,
        "reconciliation_status_counts": {
            key: int(value)
            for key, value in status_counts.items()
        },
        "prospective_forecasts": 0,
        "performance_eligible_forecasts": 0,
        "historical_forecasts_excluded": forecast_count,
        "production_model_approved": False,
        "market_source_sha256": market_hash,
        "original_datasets_unchanged": True,
    }

    report_path = (
        TRACKING_DIR
        / "tracking_summary.json"
    )

    temporary_report = report_path.with_suffix(
        ".tmp.json"
    )

    temporary_report.write_text(
        json.dumps(
            report,
            indent=4,
        ),
        encoding="utf-8",
    )

    temporary_report.replace(report_path)

    print("latest_reconciliation.csv: saved")
    print("tracking_summary.json: saved")

    heading("FINAL SUMMARY")

    print(f"Archived snapshots: {snapshot_count:,}")
    print(f"Archived forecasts: {forecast_count:,}")

    print(
        "Awaiting actual market data: "
        f"{status_counts.get('awaiting_market_data', 0):,}"
    )

    print(
        "Actuals available, basis unverified: "
        f"{status_counts.get('actuals_available_basis_unverified', 0):,}"
    )

    print("Prospective forecasts: 0")
    print("Performance eligible forecasts: 0")
    print("Duplicate archive protection: ENABLED")
    print("Archive update protection: ENABLED")
    print("Archive delete protection: ENABLED")
    print("Original datasets: UNCHANGED")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")

    print(f"Forecast registry: {DATABASE_PATH}")

    print(
        "\nFORECAST TRACKING AND RECONCILIATION: PASSED"
    )


if __name__ == "__main__":
    main()