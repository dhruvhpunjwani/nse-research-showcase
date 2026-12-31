
from __future__ import annotations

import argparse
import re
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.on_demand_reconciliation import (
    PROCESSED,
    PRICE_FIELDS,
    heading,
    require,
    file_sha256,
    read_json,
    write_json,
    version_id,
    verify_hashes,
    validate_candle,
    load_acquisition,
)

from src.ingestion.history_recovery_review import (
    OUTPUT_DIR as RECOVERY_DIR,
    verify_review,
)

from src.ingestion.corporate_action_validation import (
    OUTPUT_DIR as CORPORATE_ACTION_DIR,
    verify_existing_version,
)

from src.ingestion.daily_pipeline import (
    capture_protected_hashes,
    verify_protected_hashes,
)


# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = (
    PROCESSED
    / "operational"
    / "corrected_stock_history"
)

REQUIRED_HISTORY_COLUMNS = {
    "ticker",
    "provider_ticker",
    "trading_date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
    "instrument_group",
    "source",
    "price_basis",
    "expected_trading_session",
}

RECOVERY_METADATA_COLUMNS = [
    "is_recovered",
    "recovery_reason",
    "official_isin",
    "official_source_file",
    "official_source_sha256",
    "adjusted_close_status",
]


# ============================================================
# General utilities
# ============================================================

def validate_version(value):

    require(
        bool(re.fullmatch(r"[a-f0-9]{16}", value)),
        f"Invalid version identifier: {value}",
    )


def protect_manifest(
    directory,
    filename,
    protected_hashes,
):

    path = directory / filename

    manifest = read_json(path)

    protected_hashes[str(path)] = file_sha256(path)

    for artifact, checksum in manifest[
        "output_hashes"
    ].items():

        protected_hashes[
            str(directory / artifact)
        ] = checksum

    return manifest


# ============================================================
# Validate all recovery dependencies
# ============================================================

def load_recovery_dependencies(
    symbol,
    acquisition_version,
    corporate_version,
    protected_hashes,
):

    validate_version(corporate_version)

    corporate_path = (
        CORPORATE_ACTION_DIR
        / symbol
        / corporate_version
    )

    corporate_manifest = protect_manifest(
        corporate_path,
        "corporate_action_manifest.json",
        protected_hashes,
    )

    corporate_identity = corporate_manifest[
        "version_identity"
    ]

    require(
        version_id(corporate_identity)
        == corporate_version,
        "Corporate action identity checksum mismatch.",
    )

    require(
        corporate_identity["symbol"] == symbol,
        "Corporate action symbol mismatch.",
    )

    require(
        corporate_identity["acquisition_version"]
        == acquisition_version,
        "Corporate action acquisition mismatch.",
    )

    verify_existing_version(
        corporate_path,
        corporate_identity,
    )

    require(
        corporate_manifest[
            "reported_events_match_official_export"
        ] is True,
        "Corporate action correspondence has not passed.",
    )

    require(
        corporate_manifest[
            "recovery_windows_clear_of_reported_actions"
        ] is True,
        "Corporate action recovery windows require review.",
    )

    protected_hashes.update(
        corporate_identity["input_hashes"]
    )

    recovery_version = corporate_identity[
        "recovery_version"
    ]

    validate_version(recovery_version)

    recovery_path = (
        RECOVERY_DIR / symbol / recovery_version
    )

    recovery_manifest = protect_manifest(
        recovery_path,
        "recovery_manifest.json",
        protected_hashes,
    )

    recovery_identity = recovery_manifest[
        "version_identity"
    ]

    require(
        version_id(recovery_identity)
        == recovery_version,
        "Recovery identity checksum mismatch.",
    )

    require(
        recovery_identity["symbol"] == symbol,
        "Recovery symbol mismatch.",
    )

    require(
        recovery_identity["acquisition_version"]
        == acquisition_version,
        "Recovery acquisition mismatch.",
    )

    verify_review(
        recovery_path,
        recovery_identity,
    )

    protected_hashes.update(
        recovery_identity["input_hashes"]
    )

    protected_hashes.update(
        recovery_manifest["official_source_hashes"]
    )

    verify_hashes(protected_hashes)

    candidates = pd.read_csv(
        recovery_path / "recovery_candidates.csv"
    )

    evidence = pd.read_csv(
        recovery_path / "reference_evidence.csv"
    )

    windows = pd.read_csv(
        corporate_path / "recovery_event_review.csv"
    )

    exclusions = pd.read_csv(
        recovery_path / "calendar_exclusions.csv"
    )

    print("Corporate action evidence: VERIFIED")
    print("Recovery evidence: VERIFIED")
    print("Historical input checksums: VERIFIED")

    return (
        recovery_version,
        candidates,
        evidence,
        windows,
        exclusions,
    )


# ============================================================
# Correction plan validation
# ============================================================

def validate_correction_plan(
    identity,
    history,
    missing,
    unexpected,
    zero_volume,
    candidates,
    evidence,
    windows,
    exclusions,
):

    target_sessions = set(missing) | set(zero_volume)

    require(
        not candidates["target_session"].duplicated().any(),
        "Duplicate recovery candidates.",
    )

    require(
        set(candidates["target_session"])
        == target_sessions,
        "Recovery candidate coverage mismatch.",
    )

    require(
        candidates["anchor_checks_passed"].eq(True).all(),
        "Recovery anchor compatibility not established.",
    )

    require(
        candidates["historical_correction_applied"]
        .eq(False).all(),
        "Unexpected existing correction state.",
    )

    require(
        candidates["official_isin"].eq(
            identity["expected_official_isin"]
        ).all(),
        "Recovery candidate ISIN mismatch.",
    )

    require(
        not windows["target_session"].duplicated().any(),
        "Duplicate corporate action recovery windows.",
    )

    require(
        set(windows["target_session"])
        == target_sessions,
        "Corporate action recovery coverage mismatch.",
    )

    require(
        windows["review_status"].eq(
            "no_reported_corporate_actions"
        ).all(),
        "Corporate action window unresolved.",
    )

    require(
        set(exclusions["trading_date"])
        == set(unexpected),
        "Calendar exclusion coverage mismatch.",
    )

    require(
        not exclusions["trading_date"].duplicated().any(),
        "Duplicate calendar exclusion.",
    )

    require(
        exclusions["exclusion_recommended"].eq(True).all(),
        "Unreviewed calendar exclusion.",
    )

    require(
        exclusions["exclusion_applied"].eq(False).all(),
        "Unexpected calendar exclusion state.",
    )

    for session in unexpected:

        row = history.loc[
            history["trading_date"].eq(session)
        ]

        require(
            len(row) == 1,
            f"Unexpected session row unavailable: {session}",
        )

        row = row.iloc[0]

        prices = [
            float(row[field])
            for field in PRICE_FIELDS
        ]

        require(
            float(row["volume"]) == 0
            and max(prices) == min(prices)
            and float(row["dividends"]) == 0
            and float(row["stock_splits"]) == 0,
            f"Calendar exclusion requires manual review: {session}",
        )

    target_evidence = evidence.loc[
        evidence["session_role"].eq("target")
    ].copy()

    require(
        not target_evidence["target_session"]
        .duplicated().any(),
        "Duplicate official target evidence.",
    )

    require(
        set(target_evidence["target_session"])
        == target_sessions,
        "Official target evidence coverage mismatch.",
    )

    for _, candidate in candidates.iterrows():

        session = candidate["target_session"]

        reference = target_evidence.loc[
            target_evidence["target_session"].eq(
                session
            )
        ].iloc[0]

        require(
            reference["trading_date"] == session,
            "Official target date mismatch.",
        )

        require(
            reference["official_isin"]
            == identity["expected_official_isin"],
            "Official target ISIN mismatch.",
        )

        expected_type = (
            "missing_session"
            if session in missing
            else "zero_volume_session"
        )

        require(
            candidate["anomaly_type"] == expected_type,
            "Recovery anomaly classification mismatch.",
        )

        for field in PRICE_FIELDS + ["volume"]:

            column = f"official_{field}"

            require(
                np.isclose(
                    float(candidate[column]),
                    float(reference[column]),
                    rtol=0,
                    atol=1e-8,
                ),
                f"Official recovery value mismatch: {session}",
            )

        validate_candle(
            [
                reference[f"official_{field}"]
                for field in PRICE_FIELDS
            ]
        )

        volume = float(reference["official_volume"])

        require(
            np.isfinite(volume)
            and volume > 0
            and volume.is_integer(),
            "Invalid official recovery volume.",
        )

    print("Recovery candidate coverage: PASSED")
    print("Official recovery values: VERIFIED")
    print("Corporate action window protection: PASSED")
    print("Calendar exclusion protection: PASSED")

    return target_evidence


# ============================================================
# Build corrected historical dataset
# ============================================================

def build_corrected_history(
    history,
    identity,
    missing,
    unexpected,
    zero_volume,
    evidence,
):

    heading("EXPERIMENTAL HISTORICAL CORRECTION")

    require(
        REQUIRED_HISTORY_COLUMNS.issubset(history.columns),
        "Unexpected historical input schema: "
        f"{sorted(REQUIRED_HISTORY_COLUMNS - set(history.columns))}",
    )

    extra_columns = (
        set(history.columns) - REQUIRED_HISTORY_COLUMNS
    )

    require(
        not extra_columns,
        "Additional historical columns require explicit "
        f"recovery handling: {sorted(extra_columns)}",
    )

    original = history.copy(deep=True)

    targets = set(missing) | set(zero_volume)

    removed_sessions = set(zero_volume) | set(unexpected)

    corrected = original.loc[
        ~original["trading_date"].isin(removed_sessions)
    ].copy()

    corrected["is_recovered"] = False
    corrected["recovery_reason"] = ""
    corrected["official_isin"] = ""
    corrected["official_source_file"] = ""
    corrected["official_source_sha256"] = ""

    corrected["adjusted_close_status"] = np.where(
        corrected["adj_close"].notna(),
        "original_provider_value",
        "original_provider_missing",
    )

    replacements = []
    audit = []

    for session in sorted(targets):

        reference = evidence.loc[
            evidence["target_session"].eq(session)
        ].iloc[0]

        existing = original.loc[
            original["trading_date"].eq(session)
        ]

        if session in missing:

            require(
                existing.empty,
                "Missing-session correction already exists.",
            )

            reason = "missing_expected_session"

        else:

            require(
                len(existing) == 1,
                "Zero-volume source observation unavailable.",
            )

            require(
                float(existing["volume"].iloc[0]) == 0,
                "Nonzero-volume replacement prohibited.",
            )

            require(
                float(existing["dividends"].iloc[0]) == 0
                and float(existing["stock_splits"].iloc[0]) == 0,
                "Existing action values require review.",
            )

            reason = "replace_zero_volume_observation"

        source_name = (
            "nse_legacy_bhavcopy"
            if reference["reference_format"]
            == "legacy_bhavcopy"
            else "nse_udiff_bhavcopy"
        )

        replacement = {
            "ticker": identity["symbol"],
            "provider_ticker": identity["symbol"],
            "trading_date": session,
            "open": float(reference["official_open"]),
            "high": float(reference["official_high"]),
            "low": float(reference["official_low"]),
            "close": float(reference["official_close"]),
            "adj_close": np.nan,
            "volume": int(reference["official_volume"]),
            "dividends": 0.0,
            "stock_splits": 0.0,
            "instrument_group": "security",
            "source": source_name,
            "price_basis":
                "nse_raw_local_anchor_compatible",
            "expected_trading_session": True,
            "is_recovered": True,
            "recovery_reason": reason,
            "official_isin": reference["official_isin"],
            "official_source_file":
                reference["official_source_file"],
            "official_source_sha256":
                reference["official_source_sha256"],
            "adjusted_close_status":
                "unavailable_not_imputed",
        }

        require(
            set(replacement) == set(corrected.columns),
            "Replacement row schema mismatch.",
        )

        replacements.append(replacement)

        event = {
            "trading_date": session,
            "operation": (
                "insert_missing_session"
                if session in missing
                else "replace_zero_volume_session"
            ),
            "original_observation_present":
                not existing.empty,
            "official_isin": reference["official_isin"],
            "source_sha256":
                reference["official_source_sha256"],
        }

        for field in PRICE_FIELDS + [
            "volume",
            "adj_close",
        ]:

            event[f"original_{field}"] = (
                existing[field].iloc[0]
                if not existing.empty
                else np.nan
            )

            event[f"corrected_{field}"] = (
                replacement[field]
            )

        audit.append(event)

        print(
            f"{session}: {reason} | "
            f"close={replacement['close']:.2f} | "
            f"volume={replacement['volume']:,}"
        )

    for session in sorted(unexpected):

        row = original.loc[
            original["trading_date"].eq(session)
        ].iloc[0]

        event = {
            "trading_date": session,
            "operation": "exclude_nontrading_session",
            "original_observation_present": True,
            "official_isin": "",
            "source_sha256": "",
        }

        for field in PRICE_FIELDS + [
            "volume",
            "adj_close",
        ]:

            event[f"original_{field}"] = row[field]

            event[f"corrected_{field}"] = np.nan

        audit.append(event)

        print(f"{session}: nontrading session excluded")

    if replacements:

        corrected = pd.concat(
            [
                corrected,
                pd.DataFrame(
                    replacements,
                    columns=corrected.columns,
                ),
            ],
            ignore_index=True,
        )

    corrected = corrected.sort_values(
        "trading_date"
    ).reset_index(drop=True)

    corrected["trading_date"] = pd.to_datetime(
        corrected["trading_date"],
        errors="raise",
    ).astype("datetime64[ms]")

    return corrected, pd.DataFrame(audit)


# ============================================================
# Corrected dataset validation
# ============================================================

def validate_corrected_history(
    original,
    corrected,
    expected,
    missing,
    unexpected,
    zero_volume,
):

    heading("CORRECTED HISTORY QUALITY VALIDATION")

    targets = set(missing) | set(zero_volume)

    corrected_dates = corrected[
        "trading_date"
    ].dt.strftime("%Y-%m-%d")

    require(
        set(corrected_dates) == expected,
        "Corrected trading calendar coverage incomplete.",
    )

    require(
        not corrected_dates.duplicated().any(),
        "Duplicate corrected historical sessions.",
    )

    require(
        corrected_dates.is_monotonic_increasing,
        "Corrected history chronology invalid.",
    )

    require(
        len(corrected) == len(expected),
        "Corrected historical row count mismatch.",
    )

    require(
        corrected["expected_trading_session"]
        .eq(True).all(),
        "Unexpected session retained.",
    )

    print("Complete trading calendar coverage: PASSED")
    print("Duplicate session protection: PASSED")
    print("Historical chronology: PASSED")

    prices = corrected[PRICE_FIELDS].to_numpy(
        dtype=float
    )

    require(
        np.isfinite(prices).all()
        and (prices > 0).all(),
        "Invalid corrected OHLC values.",
    )

    for row in prices:

        validate_candle(row)

    volumes = corrected["volume"].to_numpy(
        dtype=float
    )

    require(
        np.isfinite(volumes).all()
        and (volumes > 0).all()
        and np.equal(volumes, np.floor(volumes)).all(),
        "Invalid corrected trading volumes.",
    )

    print("OHLC structural integrity: PASSED")
    print("Positive trading volumes: PASSED")

    recovered = corrected.loc[
        corrected["is_recovered"]
    ]

    require(
        set(
            recovered["trading_date"]
            .dt.strftime("%Y-%m-%d")
        ) == targets,
        "Recovered observation identity mismatch.",
    )

    require(
        recovered["adj_close"].isna().all(),
        "Unverified adjusted close was imputed.",
    )

    require(
        recovered["adjusted_close_status"].eq(
            "unavailable_not_imputed"
        ).all(),
        "Adjusted-close provenance mismatch.",
    )

    print("Recovered observation provenance: PASSED")
    print("Adjusted close imputation prevention: PASSED")

    unaffected = original.loc[
        ~original["trading_date"].isin(
            targets | set(unexpected)
        )
    ].copy()

    unaffected_corrected = corrected.loc[
        ~corrected["is_recovered"],
        original.columns,
    ].copy()

    unaffected_corrected["trading_date"] = (
        unaffected_corrected["trading_date"]
        .dt.strftime("%Y-%m-%d")
    )

    unaffected = unaffected.sort_values(
        "trading_date"
    ).reset_index(drop=True)

    unaffected_corrected = (
        unaffected_corrected
        .sort_values("trading_date")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        unaffected,
        unaffected_corrected,
        check_dtype=False,
        check_exact=True,
    )

    print(
        "Unaffected historical observations preserved: "
        f"{len(unaffected):,}"
    )

    require(
        corrected.loc[
            corrected["dividends"].gt(0),
            "dividends",
        ].sum()
        == original.loc[
            original["dividends"].gt(0),
            "dividends",
        ].sum(),
        "Historical dividends changed.",
    )

    print("Historical dividend preservation: PASSED")

    return len(unaffected)


# ============================================================
# Verify existing corrected dataset
# ============================================================

def verify_corrected_version(directory, identity):

    manifest = read_json(
        directory / "correction_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Corrected history identity mismatch.",
    )

    require(
        manifest["version_id"] == directory.name,
        "Corrected history version mismatch.",
    )

    require(
        set(manifest["output_hashes"]) == {
            "corrected_history.parquet",
            "correction_log.csv",
        },
        "Unexpected corrected history artifact inventory.",
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            file_sha256(directory / filename) == checksum,
            f"Corrected artifact integrity failure: {filename}",
        )

    require(
        manifest["production_forecast_eligible"] is False,
        "Unexpected production forecast eligibility.",
    )

    print("Corrected history version: VERIFIED")

    return manifest


# ============================================================
# Main execution
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--symbol",
        required=True,
    )

    parser.add_argument(
        "--acquisition-version",
        required=True,
    )

    parser.add_argument(
        "--corporate-action-version",
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    symbol = args.symbol.strip().upper()

    heading("EXPERIMENTAL STOCK HISTORY CORRECTION")

    print(f"Stock: {symbol}")

    print(
        "Execution mode: "
        + ("EXECUTE" if args.execute else "DRY RUN")
    )

    (
        acquisition_identity,
        history,
        protected_hashes,
        expected,
        missing,
        unexpected,
        zero_volume,
    ) = load_acquisition(
        symbol,
        args.acquisition_version,
    )

    heading("RECOVERY DEPENDENCY VALIDATION")

    (
        recovery_version,
        candidates,
        evidence,
        windows,
        exclusions,
    ) = load_recovery_dependencies(
        symbol,
        args.acquisition_version,
        args.corporate_action_version,
        protected_hashes,
    )

    heading("CORRECTION PLAN VALIDATION")

    target_evidence = validate_correction_plan(
        acquisition_identity,
        history,
        missing,
        unexpected,
        zero_volume,
        candidates,
        evidence,
        windows,
        exclusions,
    )

    corrected, audit = build_corrected_history(
        history,
        acquisition_identity,
        missing,
        unexpected,
        zero_volume,
        target_evidence,
    )

    unaffected_count = validate_corrected_history(
        history,
        corrected,
        expected,
        missing,
        unexpected,
        zero_volume,
    )

    identity = {
        "schema_version": 1,
        "symbol": symbol,
        "acquisition_version":
            args.acquisition_version,
        "recovery_version":
            recovery_version,
        "corporate_action_version":
            args.corporate_action_version,
        "input_hashes": protected_hashes,
        "missing_session_insertions": missing,
        "zero_volume_replacements": zero_volume,
        "calendar_exclusions": unexpected,
        "recovered_adjusted_close_policy":
            "missing_not_imputed",
        "publication_scope":
            "experimental_corrected_ohlcv",
    }

    identifier = version_id(identity)

    directory = OUTPUT_DIR / symbol / identifier

    heading("CORRECTED HISTORY SUMMARY")

    summary = {
        "original_observations": len(history),
        "corrected_observations": len(corrected),
        "expected_trading_sessions": len(expected),
        "missing_sessions_inserted": len(missing),
        "zero_volume_sessions_replaced": len(zero_volume),
        "unexpected_sessions_excluded": len(unexpected),
        "recovered_observations": int(
            corrected["is_recovered"].sum()
        ),
        "unaffected_observations": unaffected_count,
        "remaining_zero_volume_sessions": int(
            corrected["volume"].eq(0).sum()
        ),
        "missing_adjusted_close_values": int(
            corrected["adj_close"].isna().sum()
        ),
    }

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"Corrected history version: {identifier}")
    print(f"Output directory: {directory}")

    if directory.exists():

        verify_corrected_version(
            directory,
            identity,
        )

        verify_hashes(protected_hashes)

        print("Duplicate corrected history: PREVENTED")

        print("\nCORRECTED STOCK HISTORY: ALREADY AVAILABLE")

        return

    if not args.execute:

        verify_hashes(protected_hashes)

        print("Corrections tested in memory: YES")
        print("Corrected dataset published: NO")
        print("Original historical acquisition: UNCHANGED")

        print("\nHISTORICAL CORRECTION DRY RUN: COMPLETE")

        return

    project_hashes = capture_protected_hashes()

    heading("VERSIONED CORRECTED DATASET PUBLICATION")

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="hc_",
        dir=directory.parent,
    ) as temporary:

        staging = Path(temporary) / "publish"

        staging.mkdir()

        history_path = (
            staging / "corrected_history.parquet"
        )

        audit_path = staging / "correction_log.csv"

        corrected.to_parquet(
            history_path,
            index=False,
        )

        audit.to_csv(
            audit_path,
            index=False,
        )

        restored = pd.read_parquet(history_path)

        pd.testing.assert_frame_equal(
            corrected,
            restored,
            check_dtype=True,
            check_exact=True,
        )

        print("Corrected Parquet round-trip: PASSED")

        manifest = {
            "version_identity": identity,
            "version_id": identifier,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "summary": summary,
            "output_hashes": {
                "corrected_history.parquet":
                    file_sha256(history_path),
                "correction_log.csv":
                    file_sha256(audit_path),
            },
            "ohlcv_structural_validation_passed": True,
            "trading_calendar_coverage_complete": True,
            "reported_corporate_actions_reconciled": True,
            "full_historical_price_basis_verified": False,
            "independent_action_export_completeness_verified":
                False,
            "historical_corrections_applied": True,
            "adjusted_close_values_imputed": False,
            "feature_readiness_verified": False,
            "model_validation_completed": False,
            "production_forecast_eligible": False,
            "live_forecasting_enabled": False,
        }

        write_json(
            staging / "correction_manifest.json",
            manifest,
        )

        verify_hashes(protected_hashes)
        verify_protected_hashes(project_hashes)

        require(
            not directory.exists(),
            "Corrected history destination already exists.",
        )

        staging.rename(directory)

    verify_corrected_version(
        directory,
        identity,
    )

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    heading("FINAL SUMMARY")

    print(f"Stock corrected: {symbol}")
    print(f"Historical observations: {len(corrected):,}")
    print(f"Expected trading sessions: {len(expected):,}")
    print("Trading calendar completeness: PASSED")
    print("OHLCV structural validation: PASSED")

    print(
        "Recovered observations: "
        f"{summary['recovered_observations']}"
    )

    print(
        "Remaining zero-volume observations: "
        f"{summary['remaining_zero_volume_sessions']}"
    )

    print("Adjusted close fabrication: NOT PERFORMED")
    print("Original acquisition: UNCHANGED")
    print("Original research datasets: UNCHANGED")
    print("Feature readiness: PENDING")
    print("Model validation: PENDING")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(f"Corrected history directory: {directory}")

    print("\nEXPERIMENTAL STOCK HISTORY CORRECTION: PASSED")


if __name__ == "__main__":

    main()
