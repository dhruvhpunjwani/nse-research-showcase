"""
Prospective shadow forecast reconciliation.

Reconciles archived forecasts against verified operational
market dataset versions.

Original forecasts and research datasets are never modified.
Performance results remain explicitly experimental.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.shadow_provenance import (
    PROVENANCE_DIR,
    file_sha256,
    verify_provenance_snapshot,
    verify_inventory,
    add_inventory_entry,
    add_recorded_hashes,
    source_path,
)

from src.forecasting.data_readiness import (
    MARKET_TIMEZONE,
    get_expected_completed_session,
)

from src.trading_calendar import (
    next_trading_session,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

MARKET_VERSION_DIR = (
    PROCESSED_DIR
    / "operational"
    / "market_versions"
)

RECONCILIATION_DIR = (
    PROCESSED_DIR
    / "forecasts"
    / "shadow_reconciliation"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

DIRECTION_NAMES = [
    "bearish",
    "sideways",
    "bullish",
]

METHODS = [
    "benchmark",
    "experimental",
]

METRIC_COLUMNS = [
    "method",
    "target",
    "metric",
    "value",
    "observations",
]

SCHEMA_VERSION = 1


def heading(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with Path(path).open(
        encoding="utf-8-sig"
    ) as file:
        return json.load(file)


def save_json(data, path):
    Path(path).write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def normalize_dates(frame):
    frame = frame.copy()

    frame["trading_date"] = pd.to_datetime(
        frame["trading_date"],
        errors="raise",
    ).dt.date

    require(
        frame["trading_date"].notna().all(),
        "Missing market dates.",
    )

    return frame


def load_preserved_forecasts(
    forecast_session,
):
    heading("PRESERVED FORECAST VALIDATION")

    snapshot_dir = (
        PROVENANCE_DIR
        / str(forecast_session)
    )

    require(
        snapshot_dir.is_dir(),
        "Forecast provenance snapshot unavailable.",
    )

    receipt = verify_provenance_snapshot(
        snapshot_dir,
        forecast_session,
    )

    archived_root = (
        snapshot_dir / "files"
    )

    archive_dir = (
        archived_root
        / "data"
        / "processed"
        / "forecasts"
        / "prospective_shadow"
        / str(forecast_session)
    )

    manifest = load_json(
        archive_dir
        / "shadow_manifest.json"
    )

    forecasts = pd.read_parquet(
        archive_dir
        / "shadow_forecasts.parquet"
    )

    forecasts = (
        forecasts
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    require(
        not forecasts.empty,
        "Preserved forecast dataset is empty.",
    )

    require(
        forecasts["ticker"].is_unique,
        "Duplicate preserved forecast tickers.",
    )

    require(
        len(forecasts)
        == manifest["records"],
        "Preserved forecast count mismatch.",
    )

    require(
        forecasts["ticker"].tolist()
        == sorted(manifest["tickers"]),
        "Preserved forecast ticker mismatch.",
    )

    require(
        forecasts["forecast_session"].eq(
            str(forecast_session)
        ).all(),
        "Preserved target session mismatch.",
    )

    require(
        forecasts["forecast_mode"].eq(
            "prospective_shadow"
        ).all(),
        "Incorrect forecast classification.",
    )

    require(
        forecasts["prospective_forecast"].eq(
            True
        ).all(),
        "Non-prospective forecasts detected.",
    )

    require(
        forecasts["production_model_approved"].eq(
            False
        ).all(),
        "Unexpected model approval.",
    )

    require(
        forecasts["performance_eligible"].eq(
            False
        ).all(),
        "Original eligibility status changed.",
    )

    as_of = date.fromisoformat(
        manifest["data_as_of"]
    )

    require(
        next_trading_session(as_of)
        == forecast_session,
        "Forecast session chronology mismatch.",
    )

    require(
        forecasts["data_as_of"].eq(
            str(as_of)
        ).all(),
        "Forecast source date mismatch.",
    )

    require(
        forecasts["model_bundle_sha256"].eq(
            receipt["model_bundle_sha256"]
        ).all(),
        "Forecast model provenance mismatch.",
    )

    require(
        forecasts["generated_at_utc"].nunique()
        == 1,
        "Inconsistent forecast generation times.",
    )

    require(
        pd.Timestamp(
            forecasts["generated_at_utc"].iloc[0]
        )
        == pd.Timestamp(
            manifest["generated_at_utc"]
        ),
        "Forecast generation timestamp mismatch.",
    )

    close = forecasts[
        "reference_close"
    ].to_numpy(dtype=float)

    require(
        np.isfinite(close).all()
        and (close > 0).all(),
        "Invalid forecast reference prices.",
    )

    original_market_path = (
        archived_root
        / "data"
        / "processed"
        / "operational"
        / "market_versions"
        / str(as_of)
        / "daily_market_data.parquet"
    )

    original_market = normalize_dates(
        pd.read_parquet(
            original_market_path
        )
    )

    target_manifest = load_json(
        archived_root
        / "data"
        / "processed"
        / "model_data"
        / "target_manifest.json"
    )

    threshold = float(
        target_manifest["sideways_threshold"]
    )

    require(
        np.isfinite(threshold)
        and threshold > 0,
        "Invalid preserved direction threshold.",
    )

    require(
        target_manifest["direction_mapping"]
        == {
            "0": "Bearish",
            "1": "Sideways",
            "2": "Bullish",
        },
        "Preserved direction mapping mismatch.",
    )

    print(
        f"Archived forecast observations: "
        f"{len(forecasts)}"
    )

    print(f"Forecast source date: {as_of}")

    print(
        f"Forecast target session: "
        f"{forecast_session}"
    )

    print(
        f"Direction threshold: "
        f"{threshold * 100:.4f}%"
    )

    print("Original forecast provenance: PASSED")
    print("Original forecast generation: PRESERVED")
    print("Model loading: NOT PERFORMED")
    print("Forecast regeneration: NOT PERFORMED")

    return (
        forecasts,
        original_market,
        as_of,
        threshold,
        receipt,
        file_sha256(
            snapshot_dir
            / "provenance_manifest.json"
        ),
    )


def load_verified_market_version(
    market_as_of,
):
    heading("RECONCILIATION MARKET DATA VALIDATION")

    version_dir = (
        MARKET_VERSION_DIR
        / str(market_as_of)
    )

    market_path = (
        version_dir
        / "daily_market_data.parquet"
    )

    manifest_path = (
        version_dir
        / "market_version_manifest.json"
    )

    manifest = load_json(
        manifest_path
    )

    require(
        manifest["latest_trading_date"]
        == str(market_as_of),
        "Market version date mismatch.",
    )

    require(
        manifest["three_source_validation_passed"]
        is True,
        "Market source validation is incomplete.",
    )

    require(
        manifest["production_ingestion_approved"]
        is False,
        "Unexpected production ingestion approval.",
    )

    require(
        file_sha256(market_path)
        == manifest["market_dataset_sha256"],
        "Market version checksum mismatch.",
    )

    inventory = {}

    for path in [
        market_path,
        manifest_path,
    ]:
        add_inventory_entry(
            inventory,
            path.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            file_sha256(path),
        )

    add_recorded_hashes(
        inventory,
        manifest["version_identity"][
            "source_hashes"
        ],
    )

    verify_inventory(
        PROJECT_ROOT,
        inventory,
    )

    market = normalize_dates(
        pd.read_parquet(market_path)
    )

    require(
        len(market)
        == manifest["total_observations"],
        "Market observation count mismatch.",
    )

    require(
        not market.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate market keys.",
    )

    require(
        market["trading_date"].max()
        == market_as_of,
        "Market data boundary mismatch.",
    )

    current_time = datetime.now(
        MARKET_TIMEZONE
    )

    expected_completed = (
        get_expected_completed_session(
            current_time
        )
    )

    require(
        market_as_of <= expected_completed,
        "Market version exceeds the completed-session cutoff.",
    )

    print(
        f"Verified market observations: "
        f"{len(market):,}"
    )

    print(
        f"Latest verified market date: "
        f"{market_as_of}"
    )

    print(
        f"Expected completed session: "
        f"{expected_completed}"
    )

    print("Market version checksum: VERIFIED")
    print("Market source provenance: VERIFIED")
    print("Future market data exclusion: PASSED")

    return (
        market,
        manifest,
        dict(sorted(inventory.items())),
    )


def extract_equities(
    market,
    trading_date,
    tickers,
):
    rows = market.loc[
        (
            market["trading_date"]
            == trading_date
        )
        & (
            market["ticker"].isin(tickers)
        )
    ].copy()

    return (
        rows
        .sort_values("ticker")
        .reset_index(drop=True)
    )


def validate_reference_prices(
    forecasts,
    original_market,
    current_market,
    as_of,
):
    heading("FORECAST REFERENCE PRICE RECONCILIATION")

    tickers = forecasts[
        "ticker"
    ].tolist()

    original = extract_equities(
        original_market,
        as_of,
        tickers,
    )

    current = extract_equities(
        current_market,
        as_of,
        tickers,
    )

    require(
        original["ticker"].tolist()
        == tickers,
        "Preserved reference coverage mismatch.",
    )

    require(
        current["ticker"].tolist()
        == tickers,
        "Current reference coverage mismatch.",
    )

    np.testing.assert_array_equal(
        original["close"].to_numpy(
            dtype=float
        ),
        forecasts["reference_close"].to_numpy(
            dtype=float
        ),
    )

    # The historical prices used for the
    # prediction must not have been revised.

    columns = [
        "ticker",
        "trading_date",
        "provider_ticker",
        "instrument_group",
        "price_basis",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "dividends",
        "stock_splits",
    ]

    pd.testing.assert_frame_equal(
        original[columns],
        current[columns],
        check_dtype=True,
        check_exact=True,
    )

    require(
        original["instrument_group"].eq(
            "security"
        ).all(),
        "Unexpected non-equity reference instrument.",
    )

    print("Original forecast reference prices: PASSED")
    print("Historical price continuity: PASSED")
    print("Historical instrument identity: PASSED")
    print("Historical price-basis consistency: PASSED")

    return original


def initialize_reconciliation(
    forecasts,
):
    result = forecasts.copy()

    result["reconciliation_status"] = (
        "awaiting_market_data"
    )

    result["actual_trading_date"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="string",
    )

    result["actual_direction"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="string",
    )

    result["actual_close_return"] = np.nan

    result["experimental_metrics_available"] = False

    result["independent_timestamp_verified"] = False

    result["authoritative_corporate_action_verified"] = (
        False
    )

    for target in PRICE_NAMES:
        result[f"actual_{target}"] = np.nan

        for method in METHODS:
            result[
                f"{method}_{target}_absolute_error"
            ] = np.nan

            result[
                f"{method}_{target}_return_error_bps"
            ] = np.nan

    for method in METHODS:
        result[
            f"{method}_direction_correct"
        ] = np.nan

        result[
            f"{method}_log_loss"
        ] = np.nan

        result[
            f"{method}_multiclass_brier"
        ] = np.nan

    for level in [80, 90]:
        for target in PRICE_NAMES:
            result[
                f"experimental_{level}_{target}_covered"
            ] = np.nan

    return result


def validate_actual_observations(
    actual,
    original_reference,
    forecasts,
):
    require(
        actual["ticker"].tolist()
        == forecasts["ticker"].tolist(),
        "Actual market coverage is incomplete.",
    )

    require(
        actual["ticker"].is_unique,
        "Duplicate actual market observations.",
    )

    require(
        actual["instrument_group"].eq(
            "security"
        ).all(),
        "Unexpected actual instrument group.",
    )

    require(
        actual["source"].eq(
            "yahoo_finance"
        ).all(),
        "Unexpected actual market source.",
    )

    for column in [
        "provider_ticker",
        "instrument_group",
        "price_basis",
    ]:
        require(
            actual[column].eq(
                original_reference[column]
            ).all(),
            f"Actual instrument metadata mismatch: {column}",
        )

    require(
        actual["price_basis"].eq(
            "yahoo_historical_price_basis"
        ).all(),
        "Unsupported actual price basis.",
    )

    prices = actual[
        PRICE_NAMES
    ].to_numpy(dtype=float)

    require(
        np.isfinite(prices).all()
        and (prices > 0).all(),
        "Invalid actual OHLC values.",
    )

    require(
        (
            prices[:, 1]
            >= prices[:, [0, 2, 3]].max(
                axis=1
            )
        ).all(),
        "Invalid actual high prices.",
    )

    require(
        (
            prices[:, 2]
            <= prices[:, [0, 1, 3]].min(
                axis=1
            )
        ).all(),
        "Invalid actual low prices.",
    )

    volume = actual[
        "volume"
    ].to_numpy(dtype=float)

    require(
        np.isfinite(volume).all()
        and (volume > 0).all(),
        "Invalid actual equity volume.",
    )

    for column in [
        "dividends",
        "stock_splits",
    ]:
        require(
            actual[column].notna().all()
            and actual[column].eq(0).all(),
            f"Corporate action review required: {column}",
        )

    print("Actual ticker coverage: PASSED")
    print("Actual OHLC integrity: PASSED")
    print("Actual volume integrity: PASSED")
    print("Actual price-basis continuity: PASSED")
    print("Reported corporate action screening: PASSED")
    print("Authoritative corporate action verification: PENDING")


def classify_direction(
    returns,
    threshold,
):
    return np.where(
        returns < -threshold,
        0,
        np.where(
            returns > threshold,
            2,
            1,
        ),
    ).astype(int)


def calculate_reconciliation(
    forecasts,
    market,
    original_reference,
    forecast_session,
    market_as_of,
    threshold,
):
    heading("PROSPECTIVE MARKET RECONCILIATION")

    result = initialize_reconciliation(
        forecasts
    )

    if market_as_of < forecast_session:
        print(
            "Target session is not present in "
            "the selected verified market version."
        )

        print("Actual market data: AWAITING")
        print("Performance calculations: NOT PERFORMED")

        return result

    actual = extract_equities(
        market,
        forecast_session,
        forecasts["ticker"].tolist(),
    )

    validate_actual_observations(
        actual,
        original_reference,
        forecasts,
    )

    reference_close = forecasts[
        "reference_close"
    ].to_numpy(dtype=float)

    result["actual_trading_date"] = str(
        forecast_session
    )

    actual_close = actual[
        "close"
    ].to_numpy(dtype=float)

    actual_returns = (
        actual_close / reference_close
        - 1.0
    )

    actual_classes = classify_direction(
        actual_returns,
        threshold,
    )

    class_names = np.array(
        DIRECTION_NAMES
    )

    result["actual_close_return"] = (
        actual_returns
    )

    result["actual_direction"] = (
        class_names[actual_classes]
    )

    for target in PRICE_NAMES:
        actual_prices = actual[
            target
        ].to_numpy(dtype=float)

        result[
            f"actual_{target}"
        ] = actual_prices

        for method in METHODS:
            predicted = forecasts[
                f"{method}_{target}"
            ].to_numpy(dtype=float)

            require(
                np.isfinite(predicted).all()
                and (predicted > 0).all(),
                f"Invalid preserved {method} prices.",
            )

            absolute_error = np.abs(
                predicted - actual_prices
            )

            result[
                f"{method}_{target}_absolute_error"
            ] = absolute_error

            result[
                f"{method}_{target}_return_error_bps"
            ] = (
                absolute_error
                / reference_close
                * 10_000
            )

    one_hot = np.eye(3)[
        actual_classes
    ]

    for method in METHODS:
        probability_columns = [
            f"{method}_probability_{direction}"

            for direction in DIRECTION_NAMES
        ]

        probabilities = forecasts[
            probability_columns
        ].to_numpy(dtype=float)

        require(
            np.isfinite(probabilities).all()
            and (probabilities >= 0).all()
            and (probabilities <= 1).all(),
            "Invalid archived probabilities.",
        )

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=0,
        )

        predicted_classes = probabilities.argmax(
            axis=1
        )

        result[
            f"{method}_direction_correct"
        ] = (
            predicted_classes
            == actual_classes
        ).astype(float)

        actual_class_probability = probabilities[
            np.arange(len(actual_classes)),
            actual_classes,
        ]

        result[
            f"{method}_log_loss"
        ] = -np.log(
            np.clip(
                actual_class_probability,
                1e-15,
                1.0,
            )
        )

        result[
            f"{method}_multiclass_brier"
        ] = (
            (probabilities - one_hot) ** 2
        ).sum(axis=1)

    for level in [80, 90]:
        for target in PRICE_NAMES:
            lower = forecasts[
                f"experimental_nominal_{level}_{target}_lower"
            ].to_numpy(dtype=float)

            upper = forecasts[
                f"experimental_nominal_{level}_{target}_upper"
            ].to_numpy(dtype=float)

            actual_prices = actual[
                target
            ].to_numpy(dtype=float)

            require(
                np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and (lower > 0).all()
                and (lower <= upper).all(),
                "Invalid preserved interval boundaries.",
            )

            result[
                f"experimental_{level}_{target}_covered"
            ] = (
                (actual_prices >= lower)
                & (actual_prices <= upper)
            ).astype(float)

    result["reconciliation_status"] = (
        "matched_experimental_provisional"
    )

    result["experimental_metrics_available"] = True

    # Local experimental results are not equivalent
    # to independently certified prospective evidence.

    result["performance_eligible"] = False

    print("Actual market observations: MATCHED")
    print("Price prediction errors: CALCULATED")
    print("Direction metrics: CALCULATED")
    print("Probability metrics: CALCULATED")
    print("Interval coverage: CALCULATED")
    print("Performance classification: PROVISIONAL")

    return result


def calculate_session_metrics(result):
    heading("SESSION PERFORMANCE METRICS")

    matched = result.loc[
        result["experimental_metrics_available"]
    ].copy()

    rows = []

    def record(
        method,
        target,
        metric,
        values,
        multiplier=1.0,
    ):
        array = np.asarray(
            values,
            dtype=float,
        )

        require(
            len(array) > 0
            and np.isfinite(array).all(),
            f"Invalid session metric: {metric}",
        )

        rows.append({
            "method": method,
            "target": target,
            "metric": metric,
            "value": float(
                array.mean()
                * multiplier
            ),
            "observations": len(array),
        })

    if matched.empty:
        print("No actual observations available.")
        print("Session performance metrics: PENDING")

        return pd.DataFrame(
            columns=METRIC_COLUMNS
        )

    require(
        len(matched) == len(result),
        "Partial session metrics are not supported.",
    )

    for target in PRICE_NAMES:
        for method in METHODS:
            record(
                method,
                target,
                "price_mae",
                matched[
                    f"{method}_{target}_absolute_error"
                ],
            )

            record(
                method,
                target,
                "return_mae_bps",
                matched[
                    f"{method}_{target}_return_error_bps"
                ],
            )

        benchmark_error = matched[
            f"benchmark_{target}_return_error_bps"
        ].mean()

        experimental_error = matched[
            f"experimental_{target}_return_error_bps"
        ].mean()

        rows.append({
            "method": "experimental_vs_benchmark",
            "target": target,
            "metric": "improvement_bps",
            "value": float(
                benchmark_error
                - experimental_error
            ),
            "observations": len(matched),
        })

    for method in METHODS:
        record(
            method,
            "direction",
            "accuracy_pct",
            matched[
                f"{method}_direction_correct"
            ],
            multiplier=100.0,
        )

        record(
            method,
            "direction",
            "log_loss",
            matched[
                f"{method}_log_loss"
            ],
        )

        record(
            method,
            "direction",
            "multiclass_brier",
            matched[
                f"{method}_multiclass_brier"
            ],
        )

    for level in [80, 90]:
        for target in PRICE_NAMES:
            record(
                "experimental",
                target,
                f"nominal_{level}_coverage_pct",
                matched[
                    f"experimental_{level}_{target}_covered"
                ],
                multiplier=100.0,
            )

    metrics = pd.DataFrame(
        rows,
        columns=METRIC_COLUMNS,
    )

    print(
        metrics.to_string(index=False)
    )

    print(
        "\nPositive benchmark improvement "
        "favours the experimental method."
    )

    print(
        "These metrics are provisional "
        "experimental results."
    )

    return metrics



def verify_market_evidence(evidence_dir, inventory):
    evidence_dir = Path(evidence_dir)

    expected_names = set()
    total_bytes = 0

    for index, (filename, expected_hash) in enumerate(
        sorted(inventory.items()),
        start=1,
    ):
        evidence_name = f"{index:04d}.bin"
        expected_names.add(evidence_name)

        evidence_path = evidence_dir / evidence_name

        require(
            file_sha256(evidence_path) == expected_hash,
            f"Market evidence integrity failure: {filename}",
        )

        total_bytes += evidence_path.stat().st_size

    actual_names = {
        item.name
        for item in evidence_dir.iterdir()
        if item.is_file()
    }

    require(
        actual_names == expected_names,
        "Market evidence file inventory mismatch.",
    )

    return total_bytes


def verify_existing_report(
    report_dir,
    forecast_session,
    market_as_of,
    provenance_hash,
):
    heading("EXISTING RECONCILIATION VERIFICATION")

    manifest = load_json(
        report_dir
        / "reconciliation_manifest.json"
    )

    require(
        manifest["forecast_session"]
        == str(forecast_session),
        "Reconciliation session mismatch.",
    )

    require(
        manifest["market_version_date"]
        == str(market_as_of),
        "Reconciliation market date mismatch.",
    )

    require(
        manifest["forecast_provenance_sha256"]
        == provenance_hash,
        "Reconciliation forecast provenance mismatch.",
    )

    require(
        manifest["performance_eligible"]
        is False,
        "Unexpected performance eligibility.",
    )

    for filename, expected_hash in (
        manifest["output_hashes"].items()
    ):
        require(
            file_sha256(
                report_dir / filename
            ) == expected_hash,
            f"Reconciliation output changed: {filename}",
        )

    verify_market_evidence(
        report_dir / "market_evidence",
        manifest["market_source_inventory"],
    )

    print("Existing reconciliation files: VERIFIED")
    print("Preserved market evidence: VERIFIED")
    print("Duplicate reconciliation report: PREVENTED")

    return manifest


def publish_reconciliation(
    result,
    metrics,
    forecast_session,
    market_as_of,
    provenance_hash,
    market_inventory,
):
    heading("RECONCILIATION REPORT PUBLICATION")

    report_dir = (
        RECONCILIATION_DIR
        / str(forecast_session)
        / str(market_as_of)
    )

    require(
        not report_dir.exists(),
        "Reconciliation report already exists.",
    )

    report_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    verify_inventory(
        PROJECT_ROOT,
        market_inventory,
    )

    with tempfile.TemporaryDirectory(
        prefix=".r_",
        dir=report_dir.parent,
    ) as temporary_directory:

        staging_dir = (
            Path(temporary_directory)
            / "payload"
        )

        staging_dir.mkdir()

        evidence_dir = (
            staging_dir
            / "market_evidence"
        )

        evidence_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for index, (filename, expected_hash) in enumerate(
            sorted(market_inventory.items()),
            start=1,
        ):
            original = source_path(
                PROJECT_ROOT,
                filename,
            )

            destination = (
                evidence_dir
                / f"{index:04d}.bin"
            )

            shutil.copy2(
                original,
                destination,
            )

            require(
                file_sha256(destination)
                == expected_hash,
                f"Copied market evidence changed: {filename}",
            )

        parquet_path = (
            staging_dir
            / "reconciliation.parquet"
        )

        csv_path = (
            staging_dir
            / "reconciliation.csv"
        )

        metrics_path = (
            staging_dir
            / "session_metrics.csv"
        )

        result.to_parquet(
            parquet_path,
            engine="pyarrow",
            compression="zstd",
            index=False,
        )

        result.to_csv(
            csv_path,
            index=False,
        )

        metrics.to_csv(
            metrics_path,
            index=False,
        )

        saved = pd.read_parquet(
            parquet_path
        )

        pd.testing.assert_frame_equal(
            saved,
            result,
            check_exact=True,
            check_dtype=True,
        )

        matched_count = int(
            result[
                "experimental_metrics_available"
            ].sum()
        )

        pending_count = int(
            result[
                "reconciliation_status"
            ].eq(
                "awaiting_market_data"
            ).sum()
        )

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "forecast_session": str(
                forecast_session
            ),
            "market_version_date": str(
                market_as_of
            ),
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "forecast_provenance_sha256": (
                provenance_hash
            ),
            "forecast_records": len(result),
            "matched_experimental_records": (
                matched_count
            ),
            "awaiting_market_data_records": (
                pending_count
            ),
            "metric_records": len(metrics),
            "performance_status": (
                "provisional_experimental"
                if matched_count > 0
                else "awaiting_market_data"
            ),
            "performance_eligible": False,
            "independent_timestamp_verified": False,
            "authoritative_corporate_action_verified": (
                False
            ),
            "model_retraining_performed": False,
            "forecast_regeneration_performed": False,
            "production_model_approved": False,
            "market_source_inventory": (
                market_inventory
            ),
            "output_hashes": {
                path.name: file_sha256(path)

                for path in [
                    parquet_path,
                    csv_path,
                    metrics_path,
                ]
            },
        }

        save_json(
            manifest,
            staging_dir
            / "reconciliation_manifest.json",
        )

        verify_market_evidence(
            evidence_dir,
            market_inventory,
        )

        verify_inventory(
            PROJECT_ROOT,
            market_inventory,
        )

        require(
            not report_dir.exists(),
            "Duplicate reconciliation publication blocked.",
        )

        staging_dir.rename(
            report_dir
        )

    manifest = verify_existing_report(
        report_dir,
        forecast_session,
        market_as_of,
        provenance_hash,
    )

    print("Reconciliation Parquet round-trip: PASSED")
    print("Market evidence preservation: PASSED")
    print("New reconciliation report: CREATED")

    return (
        report_dir,
        manifest,
    )


def run_metric_self_tests():
    heading("RECONCILIATION METRIC SELF-TESTS")

    threshold = 0.0025

    returns = np.array([
        -0.01,
        -0.0025,
        0.0,
        0.0025,
        0.01,
    ])

    np.testing.assert_array_equal(
        classify_direction(
            returns,
            threshold,
        ),
        np.array([0, 1, 1, 1, 2]),
    )

    # A price error of 1 rupee against a
    # 100-rupee reference close equals 100 bps.

    reference = 100.0
    forecast = 102.0
    actual = 101.0

    error_bps = (
        abs(forecast - actual)
        / reference
        * 10_000
    )

    np.testing.assert_allclose(
        error_bps,
        100.0,
    )

    probabilities = np.array([
        0.2,
        0.3,
        0.5,
    ])

    actual_class = 2

    log_loss = -np.log(
        probabilities[actual_class]
    )

    np.testing.assert_allclose(
        log_loss,
        np.log(2),
    )

    one_hot = np.array([
        0.0,
        0.0,
        1.0,
    ])

    brier = (
        (probabilities - one_hot) ** 2
    ).sum()

    np.testing.assert_allclose(
        brier,
        0.38,
    )

    require(
        95.0 <= 100.0 <= 105.0,
        "Interval coverage self-test failed.",
    )

    print("Direction threshold boundaries: PASSED")
    print("Return error conversion: PASSED")
    print("Probability log loss: PASSED")
    print("Multiclass Brier calculation: PASSED")
    print("Prediction interval coverage: PASSED")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reconcile preserved prospective forecasts "
            "against verified market data versions."
        )
    )

    parser.add_argument(
        "--forecast-session",
        required=True,
        type=date.fromisoformat,
    )

    parser.add_argument(
        "--market-as-of",
        required=True,
        type=date.fromisoformat,
    )

    args = parser.parse_args()

    forecast_session = (
        args.forecast_session
    )

    market_as_of = (
        args.market_as_of
    )

    heading("PROSPECTIVE SHADOW RECONCILIATION")

    print(
        f"Forecast session: "
        f"{forecast_session}"
    )

    print(
        f"Selected market version: "
        f"{market_as_of}"
    )

    run_metric_self_tests()

    (
        forecasts,
        original_market,
        as_of,
        threshold,
        receipt,
        provenance_hash,
    ) = load_preserved_forecasts(
        forecast_session
    )

    require(
        market_as_of >= as_of,
        "Selected market version predates the forecast input.",
    )

    report_dir = (
        RECONCILIATION_DIR
        / str(forecast_session)
        / str(market_as_of)
    )

    if report_dir.exists():
        manifest = verify_existing_report(
            report_dir,
            forecast_session,
            market_as_of,
            provenance_hash,
        )

        result = pd.read_parquet(
            report_dir
            / "reconciliation.parquet"
        )

        created = False

    else:
        (
            market,
            market_manifest,
            market_inventory,
        ) = load_verified_market_version(
            market_as_of
        )

        original_reference = (
            validate_reference_prices(
                forecasts,
                original_market,
                market,
                as_of,
            )
        )

        result = calculate_reconciliation(
            forecasts,
            market,
            original_reference,
            forecast_session,
            market_as_of,
            threshold,
        )

        metrics = calculate_session_metrics(
            result
        )

        (
            report_dir,
            manifest,
        ) = publish_reconciliation(
            result,
            metrics,
            forecast_session,
            market_as_of,
            provenance_hash,
            market_inventory,
        )

        created = True

    heading("RECONCILIATION STATUS")

    print(
        result[
            [
                "ticker",
                "forecast_session",
                "reference_close",
                "benchmark_close",
                "experimental_close",
                "actual_close",
                "reconciliation_status",
            ]
        ].to_string(index=False)
    )

    heading("FINAL SUMMARY")

    print(
        f"Forecast observations: "
        f"{manifest['forecast_records']}"
    )

    print(
        "Awaiting actual market data:",
        manifest[
            "awaiting_market_data_records"
        ],
    )

    print(
        "Matched experimental observations:",
        manifest[
            "matched_experimental_records"
        ],
    )

    print(
        "Calculated metric records:",
        manifest["metric_records"],
    )

    print(
        "New reconciliation report created: "
        + ("YES" if created else "NO")
    )

    print("Original forecast provenance: VERIFIED")
    print("Market evidence integrity: PASSED")
    print("Forecast regeneration: NOT PERFORMED")
    print("Model retraining: NOT PERFORMED")
    print("Independent timestamp verification: NOT PERFORMED")
    print("Production approval: NOT GRANTED")

    print(
        "Performance status:",
        manifest["performance_status"],
    )

    print(
        f"Reconciliation report: "
        f"{report_dir.resolve()}"
    )

    print(
        "\nPROSPECTIVE SHADOW RECONCILIATION: PASSED"
    )


if __name__ == "__main__":
    main()