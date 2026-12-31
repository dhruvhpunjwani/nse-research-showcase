"""
Cumulative prospective shadow performance monitoring.

Aggregates verified reconciliation reports without counting
individual forecast observations more than once.

Pending forecasts are excluded from performance metrics.

All reported performance remains provisional and experimental.
"""

from __future__ import annotations

import hashlib
import json
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.shadow_provenance import (
    PROVENANCE_DIR,
    SHADOW_ARCHIVE_DIR,
    file_sha256,
)

from src.forecasting.shadow_reconciliation import (
    RECONCILIATION_DIR,
    load_preserved_forecasts,
    verify_existing_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "forecasts"
    / "shadow_performance"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

METHODS = [
    "benchmark",
    "experimental",
]

METRIC_COLUMNS = [
    "model_bundle_sha256",
    "scope",
    "group",
    "method",
    "target",
    "metric",
    "value",
    "observations",
    "trading_sessions",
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


def relative_path(path):
    return Path(path).resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()


def discover_forecast_sessions():
    require(
        PROVENANCE_DIR.is_dir(),
        "No prospective provenance directory found.",
    )

    sessions = []

    for path in PROVENANCE_DIR.iterdir():
        if not path.is_dir():
            continue

        try:
            session = date.fromisoformat(
                path.name
            )
        except ValueError:
            continue

        sessions.append(session)

    require(
        bool(sessions),
        "No preserved prospective forecasts found.",
    )

    require(
        len(sessions) == len(set(sessions)),
        "Duplicate preserved forecast sessions.",
    )

    if SHADOW_ARCHIVE_DIR.exists():
        for path in SHADOW_ARCHIVE_DIR.iterdir():
            if not path.is_dir():
                continue

            try:
                session = date.fromisoformat(
                    path.name
                )
            except ValueError:
                continue

            require(
                session in sessions,
                "Unpreserved prospective forecast: "
                f"{session}. Preserve its provenance first.",
            )

    return sorted(sessions)


def discover_reconciliation_reports(
    forecast_session,
):
    session_dir = (
        RECONCILIATION_DIR
        / str(forecast_session)
    )

    if not session_dir.exists():
        return []

    reports = []

    for path in session_dir.iterdir():
        if not path.is_dir():
            continue

        try:
            market_date = date.fromisoformat(
                path.name
            )
        except ValueError:
            continue

        manifest_path = (
            path
            / "reconciliation_manifest.json"
        )

        require(
            manifest_path.is_file(),
            f"Incomplete reconciliation report: {path}",
        )

        reports.append(
            (market_date, path)
        )

    return sorted(
        reports,
        key=lambda item: item[0],
    )


def load_verified_report(
    forecast_session,
    market_date,
    report_dir,
    provenance_hash,
    forecasts,
):
    manifest = verify_existing_report(
        report_dir,
        forecast_session,
        market_date,
        provenance_hash,
    )

    frame = pd.read_parquet(
        report_dir
        / "reconciliation.parquet"
    )

    frame = (
        frame
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    require(
        len(frame) == len(forecasts),
        "Reconciliation record count mismatch.",
    )

    require(
        frame["ticker"].is_unique,
        "Duplicate reconciliation tickers.",
    )

    missing = (
        set(forecasts.columns)
        - set(frame.columns)
    )

    require(
        not missing,
        f"Missing forecast fields: {missing}",
    )

    # Every original prediction and forecast
    # metadata field must remain unchanged.

    pd.testing.assert_frame_equal(
        frame[forecasts.columns],
        forecasts,
        check_dtype=True,
        check_exact=True,
    )

    require(
        frame["forecast_session"].eq(
            str(forecast_session)
        ).all(),
        "Reconciliation forecast session mismatch.",
    )

    require(
        frame["prospective_forecast"].eq(
            True
        ).all(),
        "Historical forecast detected.",
    )

    require(
        frame["performance_eligible"].eq(
            False
        ).all(),
        "Unexpected certified performance eligibility.",
    )

    matched = int(
        frame[
            "experimental_metrics_available"
        ].sum()
    )

    pending = int(
        frame[
            "reconciliation_status"
        ].eq(
            "awaiting_market_data"
        ).sum()
    )

    require(
        matched + pending == len(frame),
        "Unsupported reconciliation status.",
    )

    require(
        matched in [0, len(frame)],
        "Partial reconciliation is not supported.",
    )

    require(
        matched
        == manifest["matched_experimental_records"],
        "Matched observation count mismatch.",
    )

    require(
        pending
        == manifest["awaiting_market_data_records"],
        "Pending observation count mismatch.",
    )

    if matched:
        require(
            market_date >= forecast_session,
            "Future actual market information detected.",
        )

        require(
            frame["reconciliation_status"].eq(
                "matched_experimental_provisional"
            ).all(),
            "Incorrect matched classification.",
        )

        require(
            frame["actual_trading_date"].eq(
                str(forecast_session)
            ).all(),
            "Actual trading date mismatch.",
        )

        require(
            frame["actual_direction"].isin([
                "bearish",
                "sideways",
                "bullish",
            ]).all(),
            "Invalid actual direction labels.",
        )

        actual_columns = [
            f"actual_{target}"
            for target in PRICE_NAMES
        ]

        actual_prices = frame[
            actual_columns
        ].to_numpy(dtype=float)

        require(
            np.isfinite(actual_prices).all()
            and (actual_prices > 0).all(),
            "Invalid actual market prices.",
        )

        require(
            manifest["performance_status"]
            == "provisional_experimental",
            "Incorrect performance classification.",
        )

    else:
        require(
            market_date < forecast_session,
            "Pending report contains a later market version.",
        )

        require(
            frame[
                [
                    f"actual_{target}"
                    for target in PRICE_NAMES
                ]
            ].isna().all().all(),
            "Pending forecasts contain actual prices.",
        )

        require(
            manifest["metric_records"] == 0,
            "Pending forecasts contain performance metrics.",
        )

    return {
        "market_date": market_date,
        "report_dir": report_dir,
        "manifest": manifest,
        "frame": frame,
        "matched_records": matched,
        "pending_records": pending,
        "manifest_sha256": file_sha256(
            report_dir
            / "reconciliation_manifest.json"
        ),
    }


def select_canonical_report(reports):
    if not reports:
        return None

    reports = sorted(
        reports,
        key=lambda item: item["market_date"],
    )

    matched_reports = [
        report
        for report in reports
        if report["matched_records"] > 0
    ]

    if not matched_reports:
        # Keep the newest pending report.

        return reports[-1]

    # Use the earliest verified matched report.
    # Subsequent market versions must reproduce
    # its actual values and performance results.

    selected = matched_reports[0]

    for report in matched_reports[1:]:
        pd.testing.assert_frame_equal(
            report["frame"],
            selected["frame"],
            check_dtype=True,
            check_exact=True,
        )

    return selected


def collect_performance_inputs():
    heading("PROSPECTIVE FORECAST INVENTORY")

    sessions = discover_forecast_sessions()

    print(
        f"Preserved forecast sessions: {len(sessions)}"
    )

    session_rows = []
    report_rows = []
    matched_frames = []
    source_hashes = {}

    empty_template = None

    for forecast_session in sessions:
        heading(
            f"FORECAST SESSION: {forecast_session}"
        )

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

        provenance_path = (
            PROVENANCE_DIR
            / str(forecast_session)
            / "provenance_manifest.json"
        )

        source_hashes[
            relative_path(provenance_path)
        ] = provenance_hash

        bundle_hash = receipt[
            "model_bundle_sha256"
        ]

        discovered = (
            discover_reconciliation_reports(
                forecast_session
            )
        )

        reports = []

        for market_date, report_dir in discovered:
            report = load_verified_report(
                forecast_session,
                market_date,
                report_dir,
                provenance_hash,
                forecasts,
            )

            reports.append(report)

            source_hashes[
                relative_path(
                    report_dir
                    / "reconciliation_manifest.json"
                )
            ] = report["manifest_sha256"]

            if empty_template is None:
                empty_template = (
                    report["frame"]
                    .iloc[:0]
                    .copy()
                )

        selected = select_canonical_report(
            reports
        )

        if selected is None:
            status = (
                "awaiting_reconciliation"
            )

            matched_count = 0

            pending_count = len(forecasts)

            selected_market_date = None

        elif selected["matched_records"] == 0:
            status = (
                "awaiting_market_data"
            )

            matched_count = 0

            pending_count = len(forecasts)

            selected_market_date = str(
                selected["market_date"]
            )

        else:
            status = (
                "matched_experimental_provisional"
            )

            matched_count = selected[
                "matched_records"
            ]

            pending_count = 0

            selected_market_date = str(
                selected["market_date"]
            )

            matched_frames.append(
                selected["frame"].copy()
            )

        for report in reports:
            report_rows.append({
                "forecast_session": str(
                    forecast_session
                ),
                "market_version_date": str(
                    report["market_date"]
                ),
                "matched_records": (
                    report["matched_records"]
                ),
                "pending_records": (
                    report["pending_records"]
                ),
                "selected_for_monitoring": (
                    report is selected
                ),
                "manifest_sha256": (
                    report["manifest_sha256"]
                ),
                "report_path": relative_path(
                    report["report_dir"]
                ),
            })

        session_rows.append({
            "forecast_session": str(
                forecast_session
            ),
            "data_as_of": str(as_of),
            "model_bundle_sha256": bundle_hash,
            "forecast_records": len(forecasts),
            "matched_experimental_records": (
                matched_count
            ),
            "pending_records": pending_count,
            "reconciliation_reports": len(reports),
            "selected_market_version": (
                selected_market_date
            ),
            "status": status,
        })

        print(
            f"Verified reconciliation reports: "
            f"{len(reports)}"
        )

        print(
            f"Selected market version: "
            f"{selected_market_date}"
        )

        print(f"Monitoring status: {status}")

    session_status = pd.DataFrame(
        session_rows
    )

    report_inventory = pd.DataFrame(
        report_rows,
        columns=[
            "forecast_session",
            "market_version_date",
            "matched_records",
            "pending_records",
            "selected_for_monitoring",
            "manifest_sha256",
            "report_path",
        ],
    )

    if matched_frames:
        matched = pd.concat(
            matched_frames,
            ignore_index=True,
        )

        matched = (
            matched
            .sort_values([
                "forecast_session",
                "ticker",
            ])
            .reset_index(drop=True)
        )

    elif empty_template is not None:
        matched = empty_template

    else:
        matched = pd.DataFrame(
            columns=[
                "ticker",
                "forecast_session",
                "model_bundle_sha256",
                "experimental_metrics_available",
            ]
        )

    require(
        not matched.duplicated([
            "ticker",
            "forecast_session",
        ]).any(),
        "Duplicate prospective observations detected.",
    )

    expected_matched = int(
        session_status[
            "matched_experimental_records"
        ].sum()
    )

    require(
        len(matched) == expected_matched,
        "Cumulative matched record count mismatch.",
    )

    if not matched.empty:
        require(
            matched[
                "experimental_metrics_available"
            ].eq(True).all(),
            "Pending observations entered performance data.",
        )

    print("\nCUMULATIVE INPUT VALIDATION")
    print("Forecast provenance integrity: PASSED")
    print("Reconciliation report integrity: PASSED")
    print("Canonical session selection: PASSED")
    print("Duplicate observation protection: PASSED")
    print("Pending observation exclusion: PASSED")

    return (
        session_status,
        report_inventory,
        matched,
        dict(sorted(source_hashes.items())),
    )


def calculate_group_metrics(
    frame,
    bundle_hash,
    scope,
    group,
):
    require(
        not frame.empty,
        "Cannot calculate metrics on an empty group.",
    )

    observations = len(frame)

    session_count = int(
        frame["forecast_session"].nunique()
    )

    rows = []

    def record(
        method,
        target,
        metric,
        value,
    ):
        value = float(value)

        require(
            np.isfinite(value),
            f"Invalid aggregate metric: {metric}",
        )

        rows.append({
            "model_bundle_sha256": bundle_hash,
            "scope": scope,
            "group": str(group),
            "method": method,
            "target": target,
            "metric": metric,
            "value": value,
            "observations": observations,
            "trading_sessions": session_count,
        })

    def mean(column):
        values = frame[
            column
        ].to_numpy(dtype=float)

        require(
            np.isfinite(values).all(),
            f"Missing performance values: {column}",
        )

        return float(
            values.mean()
        )

    for target in PRICE_NAMES:
        for method in METHODS:
            record(
                method,
                target,
                "price_mae",
                mean(
                    f"{method}_{target}_absolute_error"
                ),
            )

            record(
                method,
                target,
                "return_mae_bps",
                mean(
                    f"{method}_{target}_return_error_bps"
                ),
            )

        benchmark = mean(
            f"benchmark_{target}_return_error_bps"
        )

        experimental = mean(
            f"experimental_{target}_return_error_bps"
        )

        improvement = (
            benchmark - experimental
        )

        record(
            "experimental_vs_benchmark",
            target,
            "improvement_bps",
            improvement,
        )

        if benchmark > 0:
            record(
                "experimental_vs_benchmark",
                target,
                "improvement_pct",
                improvement / benchmark * 100,
            )

    for method in METHODS:
        record(
            method,
            "direction",
            "accuracy_pct",
            mean(
                f"{method}_direction_correct"
            ) * 100,
        )

        record(
            method,
            "direction",
            "log_loss",
            mean(
                f"{method}_log_loss"
            ),
        )

        record(
            method,
            "direction",
            "multiclass_brier",
            mean(
                f"{method}_multiclass_brier"
            ),
        )

    for level in [80, 90]:
        for target in PRICE_NAMES:
            coverage = mean(
                f"experimental_{level}_{target}_covered"
            ) * 100

            record(
                "experimental",
                target,
                f"nominal_{level}_coverage_pct",
                coverage,
            )

            record(
                "experimental",
                target,
                f"nominal_{level}_coverage_gap_pct",
                coverage - level,
            )

    return rows


def calculate_performance_tables(matched):
    heading("CUMULATIVE PERFORMANCE CALCULATION")

    pooled_rows = []
    ticker_rows = []
    session_rows = []

    if matched.empty:
        print(
            "No reconciled experimental observations."
        )

        print(
            "Cumulative performance metrics: PENDING"
        )

    else:
        # Keep distinct model-bundle versions separate.
        # Do not combine observations from models with
        # different frozen configurations.

        for bundle_hash, model_frame in matched.groupby(
            "model_bundle_sha256",
            sort=True,
        ):
            pooled_rows.extend(
                calculate_group_metrics(
                    model_frame,
                    bundle_hash,
                    "pooled",
                    "all",
                )
            )

            for ticker, ticker_frame in model_frame.groupby(
                "ticker",
                sort=True,
            ):
                ticker_rows.extend(
                    calculate_group_metrics(
                        ticker_frame,
                        bundle_hash,
                        "ticker",
                        ticker,
                    )
                )

            for session, session_frame in model_frame.groupby(
                "forecast_session",
                sort=True,
            ):
                session_rows.extend(
                    calculate_group_metrics(
                        session_frame,
                        bundle_hash,
                        "session",
                        session,
                    )
                )

        print(
            f"Matched observations: {len(matched)}"
        )

        print(
            "Matched trading sessions:",
            matched["forecast_session"].nunique(),
        )

        print(
            "Distinct model versions:",
            matched[
                "model_bundle_sha256"
            ].nunique(),
        )

        print("Observation-weighted aggregation: PASSED")
        print("Model version separation: PASSED")
        print("Ticker-level aggregation: PASSED")
        print("Session-level aggregation: PASSED")

    return (
        pd.DataFrame(
            pooled_rows,
            columns=METRIC_COLUMNS,
        ),
        pd.DataFrame(
            ticker_rows,
            columns=METRIC_COLUMNS,
        ),
        pd.DataFrame(
            session_rows,
            columns=METRIC_COLUMNS,
        ),
    )


def run_self_tests():
    heading("PERFORMANCE MONITORING SELF-TESTS")

    first = {
        "market_date": date(2026, 12, 28),
        "matched_records": 0,
    }

    second = {
        "market_date": date(2026, 12, 29),
        "matched_records": 0,
    }

    require(
        select_canonical_report(
            [first, second]
        ) is second,
        "Latest pending report selection failed.",
    )

    require(
        select_canonical_report([]) is None,
        "Missing report handling failed.",
    )

    sample_frame = pd.DataFrame({
        "ticker": ["TEST"],
        "actual_close": [100.0],
    })

    matched_first = {
        "market_date": date(2026, 12, 30),
        "matched_records": 1,
        "frame": sample_frame,
    }

    matched_second = {
        "market_date": date(2026, 12, 31),
        "matched_records": 1,
        "frame": sample_frame.copy(),
    }

    require(
        select_canonical_report([
            first,
            matched_second,
            matched_first,
        ]) is matched_first,
        "Canonical matched report selection failed.",
    )

    conflicting = {
        "market_date": date(2027, 1, 1),
        "matched_records": 1,
        "frame": pd.DataFrame({
            "ticker": ["TEST"],
            "actual_close": [101.0],
        }),
    }

    conflict_detected = False

    try:
        select_canonical_report([
            matched_first,
            conflicting,
        ])
    except AssertionError:
        conflict_detected = True

    require(
        conflict_detected,
        "Conflicting actual observations not detected.",
    )

    # Synthetic observations only.
    # They are never saved or included in
    # cumulative performance results.

    synthetic = pd.DataFrame({
        "forecast_session": [
            "2026-12-28",
            "2026-12-28",
            "2026-12-29",
        ],
    })

    for target in PRICE_NAMES:
        for method in METHODS:
            synthetic[
                f"{method}_{target}_absolute_error"
            ] = [1.0, 1.0, 10.0]

            synthetic[
                f"{method}_{target}_return_error_bps"
            ] = [10.0, 10.0, 100.0]

        for level in [80, 90]:
            synthetic[
                f"experimental_{level}_{target}_covered"
            ] = [1.0, 1.0, 0.0]

    for method in METHODS:
        synthetic[
            f"{method}_direction_correct"
        ] = [1.0, 0.0, 1.0]

        synthetic[
            f"{method}_log_loss"
        ] = [0.5, 1.0, 1.5]

        synthetic[
            f"{method}_multiclass_brier"
        ] = [0.2, 0.4, 0.6]

    metrics = pd.DataFrame(
        calculate_group_metrics(
            synthetic,
            "synthetic_test",
            "pooled",
            "all",
        )
    )

    metric = metrics.loc[
        (
            metrics["method"]
            == "benchmark"
        )
        & (
            metrics["target"]
            == "open"
        )
        & (
            metrics["metric"]
            == "return_mae_bps"
        )
    ].iloc[0]

    # Weighted by each observation:
    # (10 + 10 + 100) / 3 = 40.

    np.testing.assert_allclose(
        metric["value"],
        40.0,
    )

    require(
        metric["observations"] == 3,
        "Observation count self-test failed.",
    )

    require(
        metric["trading_sessions"] == 2,
        "Session count self-test failed.",
    )

    print("Missing reconciliation handling: PASSED")
    print("Latest pending report selection: PASSED")
    print("Earliest matched report selection: PASSED")
    print("Conflicting actual value detection: PASSED")
    print("Observation-weighted aggregation: PASSED")
    print("Synthetic observation isolation: PASSED")


def verify_source_hashes(source_hashes):
    for filename, expected_hash in (
        source_hashes.items()
    ):
        require(
            file_sha256(
                PROJECT_ROOT / filename
            ) == expected_hash,
            f"Monitoring source changed: {filename}",
        )


def calculate_version_identity(source_hashes):
    identity = {
        "schema_version": SCHEMA_VERSION,
        "monitoring_module_sha256": file_sha256(
            Path(__file__)
        ),
        "source_hashes": source_hashes,
    }

    serialized = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    version_id = hashlib.sha256(
        serialized
    ).hexdigest()[:16]

    return identity, version_id


def verify_existing_version(
    version_dir,
    identity,
):
    manifest = load_json(
        version_dir
        / "performance_manifest.json"
    )

    require(
        manifest["version_identity"]
        == identity,
        "Existing monitoring identity mismatch.",
    )

    for filename, expected_hash in (
        manifest["output_hashes"].items()
    ):
        require(
            file_sha256(
                version_dir / filename
            ) == expected_hash,
            f"Performance output changed: {filename}",
        )

    print("Existing monitoring version: VERIFIED")

    return manifest


def publish_performance_version(
    session_status,
    report_inventory,
    matched,
    pooled,
    ticker_metrics,
    session_metrics,
    source_hashes,
):
    heading("PERFORMANCE MONITORING PUBLICATION")

    identity, version_id = (
        calculate_version_identity(
            source_hashes
        )
    )

    version_dir = (
        OUTPUT_DIR
        / version_id
    )

    verify_source_hashes(
        source_hashes
    )

    if version_dir.exists():
        manifest = verify_existing_version(
            version_dir,
            identity,
        )

        print(
            "Duplicate monitoring version: PREVENTED"
        )

        return (
            version_dir,
            manifest,
            False,
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".p_",
        dir=OUTPUT_DIR,
    ) as temporary_directory:

        staging = (
            Path(temporary_directory)
            / "payload"
        )

        staging.mkdir()

        csv_outputs = {
            "session_status.csv": session_status,
            "report_inventory.csv": report_inventory,
            "pooled_metrics.csv": pooled,
            "ticker_metrics.csv": ticker_metrics,
            "session_metrics.csv": session_metrics,
        }

        for filename, frame in (
            csv_outputs.items()
        ):
            frame.to_csv(
                staging / filename,
                index=False,
            )

        matched_path = (
            staging
            / "matched_observations.parquet"
        )

        matched.to_parquet(
            matched_path,
            engine="pyarrow",
            compression="zstd",
            index=False,
        )

        reloaded = pd.read_parquet(
            matched_path
        )

        pd.testing.assert_frame_equal(
            matched,
            reloaded,
            check_dtype=True,
            check_exact=True,
        )

        output_names = [
            *csv_outputs.keys(),
            matched_path.name,
        ]

        manifest = {
            "version_identity": identity,
            "monitoring_version": version_id,
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "forecast_sessions": len(
                session_status
            ),
            "forecast_observations": int(
                session_status[
                    "forecast_records"
                ].sum()
            ),
            "matched_experimental_observations": len(
                matched
            ),
            "pending_observations": int(
                session_status[
                    "pending_records"
                ].sum()
            ),
            "reconciled_trading_sessions": int(
                matched[
                    "forecast_session"
                ].nunique()
            ),
            "model_bundle_versions": int(
                session_status[
                    "model_bundle_sha256"
                ].nunique()
            ),
            "reconciliation_reports": len(
                report_inventory
            ),
            "pooled_metric_records": len(
                pooled
            ),
            "ticker_metric_records": len(
                ticker_metrics
            ),
            "session_metric_records": len(
                session_metrics
            ),
            "performance_status": (
                "provisional_experimental"
                if not matched.empty
                else "awaiting_actual_market_data"
            ),
            "pending_observations_excluded": True,
            "duplicate_observations_prevented": True,
            "model_versions_evaluated_separately": True,
            "performance_eligible": False,
            "independent_timestamp_verified": False,
            "authoritative_corporate_action_verified": (
                False
            ),
            "production_model_approved": False,
            "output_hashes": {
                filename: file_sha256(
                    staging / filename
                )

                for filename in output_names
            },
        }

        save_json(
            manifest,
            staging
            / "performance_manifest.json",
        )

        verify_source_hashes(
            source_hashes
        )

        require(
            not version_dir.exists(),
            "Monitoring version already exists.",
        )

        staging.rename(version_dir)

    verify_existing_version(
        version_dir,
        identity,
    )

    print("Matched observation round-trip: PASSED")
    print("New monitoring version: CREATED")

    return (
        version_dir,
        manifest,
        True,
    )


def main():
    heading("CUMULATIVE SHADOW PERFORMANCE MONITORING")

    print("Execution scope: PROVISIONAL EXPERIMENTAL")

    run_self_tests()

    (
        session_status,
        report_inventory,
        matched,
        source_hashes,
    ) = collect_performance_inputs()

    (
        pooled,
        ticker_metrics,
        session_metrics,
    ) = calculate_performance_tables(
        matched
    )

    (
        version_dir,
        manifest,
        created,
    ) = publish_performance_version(
        session_status,
        report_inventory,
        matched,
        pooled,
        ticker_metrics,
        session_metrics,
        source_hashes,
    )

    heading("PROSPECTIVE SESSION STATUS")

    print(
        session_status[
            [
                "forecast_session",
                "forecast_records",
                "matched_experimental_records",
                "pending_records",
                "status",
            ]
        ].to_string(index=False)
    )

    if not pooled.empty:
        heading("POOLED PROSPECTIVE METRICS")

        print(
            pooled[
                [
                    "method",
                    "target",
                    "metric",
                    "value",
                    "observations",
                    "trading_sessions",
                ]
            ].to_string(index=False)
        )

    heading("FINAL SUMMARY")

    print(
        "Forecast sessions:",
        manifest["forecast_sessions"],
    )

    print(
        "Forecast observations:",
        manifest["forecast_observations"],
    )

    print(
        "Matched experimental observations:",
        manifest[
            "matched_experimental_observations"
        ],
    )

    print(
        "Pending observations:",
        manifest["pending_observations"],
    )

    print(
        "Reconciled trading sessions:",
        manifest[
            "reconciled_trading_sessions"
        ],
    )

    print(
        "Pooled metric records:",
        manifest["pooled_metric_records"],
    )

    print(
        "Ticker metric records:",
        manifest["ticker_metric_records"],
    )

    print(
        "Session metric records:",
        manifest["session_metric_records"],
    )

    print(
        "New monitoring version created: "
        + ("YES" if created else "NO")
    )

    print("Pending observation exclusion: PASSED")
    print("Duplicate observation prevention: PASSED")
    print("Model version separation: PASSED")
    print("Original forecasts: NOT MODIFIED")
    print("Original reconciliations: NOT MODIFIED")
    print("Independent performance certification: NOT PERFORMED")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")

    print(
        "Performance status:",
        manifest["performance_status"],
    )

    print(
        f"Monitoring output: "
        f"{version_dir.resolve()}"
    )

    print(
        "\nSHADOW PERFORMANCE MONITORING: PASSED"
    )


if __name__ == "__main__":
    main()