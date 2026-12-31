"""Versioned experimental zero-recovery pathway.

Existing reconciliation and correction validators remain mandatory.
No missing or zero-volume expected session may enter this pathway.
No synthetic observations or recovery references are published.
"""
from __future__ import annotations

import argparse
import tempfile
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd

from src.ingestion import on_demand_reconciliation as reconciliation
from src.ingestion import history_recovery_review as recovery
from src.ingestion import history_correction as correction
from src.ingestion import corporate_action_validation as corporate
from src.ingestion.daily_pipeline import (
    capture_protected_hashes,
    verify_protected_hashes,
)
from src.ingestion.on_demand_reconciliation import (
    heading, require, read_json, write_json, file_sha256,
    version_id, verify_hashes,
)

POLICY = "zero_expected_session_recovery_v1"

PRICE_FIELDS = reconciliation.PRICE_FIELDS

CANDIDATE_COLUMNS = [
    "target_session", "anomaly_type", "previous_anchor",
    "following_anchor", "official_isin",
    *[f"official_{field}" for field in PRICE_FIELDS + ["volume"]],
    "anchor_checks_passed", "review_status",
    "automatic_recovery_approved", "historical_correction_applied",
]

EVIDENCE_COLUMNS = [
    "target_session", "trading_date", "session_role", "symbol",
    "official_isin", "official_series",
    *[f"official_{field}" for field in PRICE_FIELDS + ["volume"]],
    "official_source_file", "official_source_sha256",
    "reference_format", "yahoo_max_difference_bps",
    "yahoo_volume_match", "anchor_compatible",
]

EXCLUSION_COLUMNS = [
    "symbol", "trading_date", "reason",
    "exclusion_recommended", "exclusion_applied",
]

AUDIT_COLUMNS = [
    "trading_date", "operation", "original_observation_present",
    "official_isin", "source_sha256",
    *[f"{prefix}_{field}"
      for field in PRICE_FIELDS + ["volume", "adj_close"]
      for prefix in ["original", "corrected"]],
]


def guard_no_recoveries(missing, zero_volume):
    require(
        not missing and not zero_volume,
        "Clean-history branch cannot handle missing or zero-volume "
        "expected sessions. Use historical recovery review.",
    )


def empty_review_frames(symbol, unexpected):
    """Typed schemas, no fictional recovery observations."""
    candidates = pd.DataFrame(columns=CANDIDATE_COLUMNS)
    evidence = pd.DataFrame(columns=EVIDENCE_COLUMNS)
    exclusions = pd.DataFrame(
        [
            {
                "symbol": symbol,
                "trading_date": session,
                "reason": "not_expected_trading_session",
                "exclusion_recommended": True,
                "exclusion_applied": False,
            }
            for session in sorted(unexpected)
        ],
        columns=EXCLUSION_COLUMNS,
    )
    return candidates, evidence, exclusions


def protect_manifest(directory, filename, manifest, hashes):
    path = directory / filename
    hashes[str(path)] = file_sha256(path)
    for name, digest in manifest["output_hashes"].items():
        require(Path(name).name == name, "Invalid artifact filename.")
        hashes[str(directory / name)] = digest
    verify_hashes(hashes)


def verify_reconciliation(symbol, acquisition_version, identifier,
                          acquisition_identity, hashes):
    correction.validate_version(identifier)
    directory = reconciliation.OUTPUT_DIR / symbol / identifier
    manifest = read_json(directory / "reconciliation_manifest.json")
    identity = manifest["version_identity"]
    require(version_id(identity) == identifier, "Reconciliation identity mismatch.")
    require(identity["symbol"] == symbol, "Reconciliation symbol mismatch.")
    require(identity["acquisition_version"] == acquisition_version,
            "Reconciliation acquisition mismatch.")
    require(identity["acquisition_identity"] == acquisition_identity,
            "Reconciliation source identity mismatch.")
    require(manifest["official_reference_checks_completed"] is True,
            "Official comparison not completed.")
    reconciliation.verify_existing(directory, identity)
    hashes.update(identity["input_hashes"])
    hashes.update(manifest["official_source_hashes"])
    protect_manifest(directory, "reconciliation_manifest.json", manifest, hashes)

    summary = manifest["summary"]
    count = int(summary["overlap_sessions"])
    require(count > 0, "No three-source overlap available.")
    require(int(summary["three_source_matches"]) == count,
            "Unresolved three-source mismatch.")
    require(int(summary["official_isin_matches"]) ==
            int(summary["reference_sessions"]), "Official identity mismatch.")
    require(int(summary["reference_sessions"]) == count,
            "Unresolved non-overlap reference rows.")
    require(int(summary["official_recovery_candidates"]) == 0,
            "Unresolved recovery candidates.")
    reference = pd.read_csv(directory / "reference_comparison.csv")
    require(len(reference) == count, "Reference count mismatch.")
    require(reference["trading_date"].is_unique, "Duplicate reference date.")
    require(set(reference["trading_date"]) == set(identity["overlap_sessions"]),
            "Reference coverage mismatch.")
    require(reference["official_isin"].eq(
        acquisition_identity["expected_official_isin"]).all(),
        "Reference security identity mismatch.")
    require(reference["three_source_match"].eq(True).all(),
            "Reference comparison failed.")
    require(reference["review_status"].eq(
        "three_source_correspondence_passed").all(),
        "Unresolved reference review.")
    return manifest


def make_review(args, project_hashes):
    (source, history, hashes, expected, missing, unexpected, zero_volume) = (
        reconciliation.load_acquisition(args.symbol, args.acquisition_version)
    )
    guard_no_recoveries(missing, zero_volume)
    manifest = verify_reconciliation(
        args.symbol, args.acquisition_version, args.reconciliation_version,
        source, hashes,
    )
    hashes[str(Path(__file__).resolve())] = file_sha256(__file__)

    candidates, evidence, exclusions = empty_review_frames(args.symbol, unexpected)
    windows = corporate.check_recovery_windows(
        {"version_identity": {"review_plan": []}},
        pd.DataFrame(), pd.DataFrame(),
    )
    # The existing correction gate independently rejects any unexpected
    # session that is not a flat, zero-volume, no-action placeholder.
    correction.validate_correction_plan(
        source, history, missing, unexpected, zero_volume,
        candidates, evidence, windows, exclusions,
    )

    identity = {
        "schema_version": 2,
        "symbol": args.symbol,
        "acquisition_version": args.acquisition_version,
        "reconciliation_version": args.reconciliation_version,
        "review_plan": [],
        "unexpected_sessions": unexpected,
        "input_hashes": hashes,
        "price_tolerance_bps": reconciliation.PRICE_TOLERANCE_BPS,
        "volume_tolerance_ratio": reconciliation.VOLUME_TOLERANCE_RATIO,
        "recovery_policy": POLICY,
    }
    identifier = version_id(identity)
    directory = recovery.OUTPUT_DIR / args.symbol / identifier
    verify_hashes(hashes)
    verify_protected_hashes(project_hashes)
    print(f"Clean recovery review version: {identifier}")
    print(f"Recovery candidates: 0; calendar exclusion candidates: {len(unexpected)}")

    if directory.exists():
        recovery.verify_review(directory, identity)
        print("CLEAN RECOVERY REVIEW: ALREADY AVAILABLE")
        return
    if not args.execute:
        print("CLEAN RECOVERY REVIEW DRY RUN: PASSED")
        return

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cr_", dir=directory.parent) as tmp:
        staging = Path(tmp) / "publish"
        staging.mkdir()
        outputs = {
            "reference_evidence.csv": evidence,
            "recovery_candidates.csv": candidates,
            "calendar_exclusions.csv": exclusions,
        }
        digests = {}
        for filename, frame in outputs.items():
            path = staging / filename
            frame.to_csv(path, index=False)
            loaded = pd.read_csv(path)
            require(list(loaded.columns) == list(frame.columns) and
                    len(loaded) == len(frame), "Review CSV schema mismatch.")
            digests[filename] = file_sha256(path)
        receipt = {
            "version_identity": identity,
            "version_id": identifier,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "recovery_candidates": 0,
                "official_reference_sessions": 0,
                "anchor_compatible_candidates": 0,
                "calendar_exclusion_candidates": len(unexpected),
            },
            "official_source_hashes": manifest["official_source_hashes"],
            "output_hashes": digests,
            "expected_session_recovery_required": False,
            "corporate_action_authority_verified": False,
            "full_historical_price_basis_verified": False,
            "automatic_recovery_approved": False,
            "historical_corrections_applied": False,
            "production_forecast_eligible": False,
            "live_forecasting_enabled": False,
        }
        write_json(staging / "recovery_manifest.json", receipt)
        verify_hashes(hashes)
        verify_protected_hashes(project_hashes)
        require(not directory.exists(), "Recovery version already exists.")
        staging.rename(directory)
    recovery.verify_review(directory, identity)
    verify_hashes(hashes)
    print("CLEAN RECOVERY REVIEW: PASSED")


def make_correction(args, project_hashes):
    (source, history, hashes, expected, missing, unexpected, zero_volume) = (
        reconciliation.load_acquisition(args.symbol, args.acquisition_version)
    )
    guard_no_recoveries(missing, zero_volume)
    (recovery_version, candidates, evidence, windows, exclusions) = (
        correction.load_recovery_dependencies(
            args.symbol, args.acquisition_version,
            args.corporate_action_version, hashes,
        )
    )
    target_evidence = correction.validate_correction_plan(
        source, history, missing, unexpected, zero_volume,
        candidates, evidence, windows, exclusions,
    )
    corrected, audit = correction.build_corrected_history(
        history, source, missing, unexpected, zero_volume, target_evidence,
    )
    unaffected = correction.validate_corrected_history(
        history, corrected, expected, missing, unexpected, zero_volume,
    )
    require(not corrected["is_recovered"].any(), "Unexpected recovered values.")
    if audit.empty:
        audit = pd.DataFrame(columns=AUDIT_COLUMNS)
    else:
        require(set(audit.columns) == set(AUDIT_COLUMNS), "Audit schema mismatch.")
        audit = audit[AUDIT_COLUMNS]
        require(audit["operation"].eq("exclude_nontrading_session").all(),
                "Unexpected correction operation.")
    require(len(audit) == len(unexpected), "Calendar audit count mismatch.")
    hashes[str(Path(__file__).resolve())] = file_sha256(__file__)

    identity = {
        "schema_version": 2,
        "symbol": args.symbol,
        "acquisition_version": args.acquisition_version,
        "recovery_version": recovery_version,
        "corporate_action_version": args.corporate_action_version,
        "input_hashes": hashes,
        "missing_session_insertions": [],
        "zero_volume_replacements": [],
        "calendar_exclusions": unexpected,
        "recovered_adjusted_close_policy": "missing_not_imputed",
        "publication_scope": "experimental_corrected_ohlcv",
        "correction_policy": POLICY,
    }
    identifier = version_id(identity)
    directory = correction.OUTPUT_DIR / args.symbol / identifier
    summary = {
        "original_observations": len(history),
        "corrected_observations": len(corrected),
        "expected_trading_sessions": len(expected),
        "missing_sessions_inserted": 0,
        "zero_volume_sessions_replaced": 0,
        "unexpected_sessions_excluded": len(unexpected),
        "recovered_observations": 0,
        "unaffected_observations": unaffected,
        "remaining_zero_volume_sessions": int(corrected["volume"].eq(0).sum()),
        "missing_adjusted_close_values": int(corrected["adj_close"].isna().sum()),
    }
    verify_hashes(hashes)
    verify_protected_hashes(project_hashes)
    print(f"Clean validated history version: {identifier}")
    print(f"Recovered observations: 0; calendar exclusions: {len(unexpected)}")
    if directory.exists():
        correction.verify_corrected_version(directory, identity)
        print("CLEAN HISTORICAL VALIDATION: ALREADY AVAILABLE")
        return
    if not args.execute:
        print("CLEAN HISTORICAL VALIDATION DRY RUN: PASSED")
        return

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ch_", dir=directory.parent) as tmp:
        staging = Path(tmp) / "publish"
        staging.mkdir()
        parquet = staging / "corrected_history.parquet"
        corrected.to_parquet(parquet, index=False)
        pd.testing.assert_frame_equal(
            pd.read_parquet(parquet), corrected, check_exact=True, check_dtype=True,
        )
        audit_path = staging / "correction_log.csv"
        audit.to_csv(audit_path, index=False)
        restored_audit = pd.read_csv(audit_path)
        require(list(restored_audit.columns) == AUDIT_COLUMNS and
                len(restored_audit) == len(audit), "Correction audit round-trip failed.")
        receipt = {
            "version_identity": identity,
            "version_id": identifier,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "output_hashes": {
                "corrected_history.parquet": file_sha256(parquet),
                "correction_log.csv": file_sha256(audit_path),
            },
            "ohlcv_structural_validation_passed": True,
            "trading_calendar_coverage_complete": True,
            "reported_corporate_actions_reconciled": True,
            "full_historical_price_basis_verified": False,
            "independent_action_export_completeness_verified": False,
            # Legacy feature-loader flag indicates the correction workflow
            # completed successfully, not that prices were fabricated.
            "historical_corrections_applied": True,
            "historical_correction_pipeline_completed": True,
            "historical_prices_or_volumes_replaced": False,
            "calendar_exclusions_applied": len(unexpected),
            "adjusted_close_values_imputed": False,
            "feature_readiness_verified": False,
            "model_validation_completed": False,
            "production_forecast_eligible": False,
            "live_forecasting_enabled": False,
        }
        write_json(staging / "correction_manifest.json", receipt)
        verify_hashes(hashes)
        verify_protected_hashes(project_hashes)
        require(not directory.exists(), "Corrected version already exists.")
        staging.rename(directory)
    correction.verify_corrected_version(directory, identity)
    verify_hashes(hashes)
    print("CLEAN HISTORICAL VALIDATION: PASSED")


def run_self_tests():
    """Use in-memory synthetic fixtures only, never production datasets."""
    symbol = "TEST"
    source = {"symbol": symbol, "expected_official_isin": "SYNTHETIC_ONLY"}
    expected = {"2021-12-20", "2021-12-21"}
    history = pd.DataFrame([
        {
            "ticker": symbol, "provider_ticker": symbol,
            "trading_date": session, "open": 100.0, "high": 101.0,
            "low": 99.0, "close": 100.0, "adj_close": 100.0,
            "volume": 100, "dividends": 0.0, "stock_splits": 0.0,
            "instrument_group": "security", "source": "synthetic_test_only",
            "price_basis": "synthetic_test_only", "expected_trading_session": True,
        }
        for session in sorted(expected)
    ])
    def roundtrip(frame):
        return pd.read_csv(StringIO(frame.to_csv(index=False)))

    for include_placeholder in [False, True]:
        raw = history.copy()
        unexpected = []
        if include_placeholder:
            placeholder = history.iloc[0].to_dict()
            placeholder.update(trading_date="2021-12-19", volume=0,
                               high=100.0, low=100.0, expected_trading_session=False)
            raw = pd.concat([raw, pd.DataFrame([placeholder])], ignore_index=True)
            unexpected = ["2021-12-19"]
        candidates, evidence, exclusions = (
            roundtrip(frame) for frame in empty_review_frames(symbol, unexpected)
        )
        windows = roundtrip(corporate.check_recovery_windows(
            {"version_identity": {"review_plan": []}},
            pd.DataFrame(), pd.DataFrame(),
        ))
        guard_no_recoveries([], [])
        target = correction.validate_correction_plan(
            source, raw, [], unexpected, [], candidates, evidence, windows, exclusions,
        )
        corrected, audit = correction.build_corrected_history(
            raw, source, [], unexpected, [], target,
        )
        unchanged = correction.validate_corrected_history(
            raw, corrected, expected, [], unexpected, [],
        )
        require(unchanged == len(expected) and not corrected["is_recovered"].any(),
                "Clean-history preservation failed.")
        require(len(audit) == len(unexpected), "Synthetic audit count mismatch.")
        if audit.empty:
            audit = pd.DataFrame(columns=AUDIT_COLUMNS)
        require(set(roundtrip(audit).columns) == set(AUDIT_COLUMNS),
                "Empty audit lost its schema.")
        if include_placeholder:
            invalid = raw.copy()
            invalid.loc[invalid["trading_date"].eq(unexpected[0]), "volume"] = 1
            try:
                correction.validate_correction_plan(
                    source, invalid, [], unexpected, [], candidates,
                    evidence, windows, exclusions,
                )
            except RuntimeError:
                pass
            else:
                raise RuntimeError("Invalid placeholder incorrectly accepted.")
    for missing, zero in [(["missing"], []), ([], ["zero"])]:
        try:
            guard_no_recoveries(missing, zero)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Anomaly incorrectly accepted on clean path.")
    print("Clean-history preservation: PASSED")
    print("Exclusion-only correction: PASSED")
    print("Invalid calendar placeholder rejection: PASSED")
    print("Missing/zero-volume anomaly rejection: PASSED")
    print("Empty CSV schema preservation: PASSED")
    print("Synthetic fixtures published: NO")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--stage", choices=["recovery", "correction"])
    parser.add_argument("--symbol")
    parser.add_argument("--acquisition-version")
    parser.add_argument("--reconciliation-version")
    parser.add_argument("--corporate-action-version")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_tests()
        return
    require(args.stage and args.symbol and args.acquisition_version,
            "Stage, symbol and acquisition version are required.")
    args.symbol = args.symbol.strip().upper()
    require(all(c.isalnum() or c in "&_-" for c in args.symbol)
            and args.symbol, "Invalid canonical symbol.")
    correction.validate_version(args.acquisition_version)
    project_hashes = capture_protected_hashes()
    heading("EXPERIMENTAL CLEAN HISTORY PROCESSING")
    try:
        if args.stage == "recovery":
            require(args.reconciliation_version, "Reconciliation version required.")
            make_review(args, project_hashes)
        else:
            require(args.corporate_action_version, "Corporate action version required.")
            correction.validate_version(args.corporate_action_version)
            make_correction(args, project_hashes)
    finally:
        verify_protected_hashes(project_hashes)


if __name__ == "__main__":
    main()
