
from __future__ import annotations

import argparse
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion import session_recovery

from src.ingestion.on_demand_reconciliation import (
    PROCESSED,
    OUTPUT_DIR as RECONCILIATION_DIR,
    PRICE_FIELDS,
    PRICE_TOLERANCE_BPS,
    VOLUME_TOLERANCE_RATIO,
    heading,
    require,
    file_sha256,
    read_json,
    write_json,
    version_id,
    verify_hashes,
    validate_candle,
    maximum_price_difference_bps,
    volume_matches,
    load_acquisition,
    get_official_reference,
    verify_existing,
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
    / "recovery_review"
)


# ============================================================
# Legacy official NSE reference
# ============================================================

def get_legacy_reference(session, identity):

    trading_date = date.fromisoformat(session)

    frame = session_recovery.download_legacy_bhavcopy(
        trading_date
    )

    required = {
        "SYMBOL",
        "SERIES",
        "ISIN",
        "OPEN",
        "HIGH",
        "LOW",
        "CLOSE",
        "TOTTRDQTY",
    }

    require(
        required.issubset(frame.columns),
        "Missing legacy NSE fields: "
        f"{sorted(required - set(frame.columns))}",
    )

    selected = frame.loc[
        frame["SYMBOL"].astype(str).str.strip().eq(
            identity["symbol"]
        )
        & frame["SERIES"].astype(str).str.strip().eq("EQ")
    ]

    require(
        len(selected) == 1,
        f"Expected one legacy EQ record for {session}.",
    )

    row = selected.iloc[0]

    official_isin = str(row["ISIN"]).strip()

    require(
        official_isin == identity["expected_official_isin"],
        f"Legacy ISIN mismatch: {session}",
    )

    result = {
        "trading_date": session,
        "symbol": identity["symbol"],
        "official_isin": official_isin,
        "official_series": "EQ",
        "official_open": float(row["OPEN"]),
        "official_high": float(row["HIGH"]),
        "official_low": float(row["LOW"]),
        "official_close": float(row["CLOSE"]),
        "official_volume": float(row["TOTTRDQTY"]),
    }

    validate_candle(
        [
            result[f"official_{field}"]
            for field in PRICE_FIELDS
        ]
    )

    require(
        np.isfinite(result["official_volume"])
        and result["official_volume"] > 0,
        f"Invalid legacy volume: {session}",
    )

    filename = (
        f"cm{trading_date:%d}"
        f"{trading_date:%b}".upper()
        + f"{trading_date:%Y}bhav.csv.zip"
    )

    # Match the existing downloader's naming convention.
    filename = (
        f"cm{trading_date:%d}"
        f"{trading_date.strftime('%b').upper()}"
        f"{trading_date:%Y}bhav.csv.zip"
    )

    cache_path = (
        Path(session_recovery.CACHE_DIR)
        / filename
    )

    require(
        cache_path.is_file(),
        "Legacy reference cache unavailable.",
    )

    result["official_source_file"] = str(
        cache_path.resolve()
    )

    result["official_source_sha256"] = file_sha256(
        cache_path
    )

    result["reference_format"] = "legacy_bhavcopy"

    return result


# ============================================================
# Surrounding session selection
# ============================================================

def select_anchors(history, expected, target):

    valid = history.loc[
        history["trading_date"].isin(expected)
        & history["volume"].gt(0)
    ].copy()

    before = valid.loc[
        valid["trading_date"].lt(target)
    ]

    after = valid.loc[
        valid["trading_date"].gt(target)
    ]

    previous = (
        None if before.empty
        else before["trading_date"].max()
    )

    following = (
        None if after.empty
        else after["trading_date"].min()
    )

    return previous, following


def build_review_plan(
    history,
    expected,
    missing,
    zero_volume,
    legacy_sessions,
):

    targets = sorted(
        set(missing) | set(zero_volume)
    )

    require(
        set(legacy_sessions).issubset(targets),
        "Legacy sessions must be known anomaly dates.",
    )

    plan = []

    for target in targets:

        previous, following = select_anchors(
            history,
            expected,
            target,
        )

        plan.append({
            "target_session": target,
            "anomaly_type": (
                "missing_session"
                if target in missing
                else "zero_volume_session"
            ),
            "previous_anchor": previous,
            "following_anchor": following,
            "reference_format": (
                "legacy_bhavcopy"
                if target in legacy_sessions
                else "udiff_bhavcopy"
            ),
        })

    return plan


# ============================================================
# Compare Yahoo and official exchange observations
# ============================================================

def compare_reference(
    reference,
    history,
    target,
    role,
):

    result = dict(reference)

    result["target_session"] = target
    result["session_role"] = role

    session = result["trading_date"]

    selected = history.loc[
        history["trading_date"].eq(session)
    ]

    result["yahoo_available"] = not selected.empty

    result["yahoo_price_match"] = False
    result["yahoo_volume_match"] = False
    result["yahoo_max_difference_bps"] = None

    result["anchor_compatible"] = False

    if selected.empty:

        result["review_status"] = (
            "yahoo_observation_missing"
        )

        return result

    row = selected.iloc[0]

    validate_candle(
        [row[field] for field in PRICE_FIELDS]
    )

    for field in PRICE_FIELDS:

        result[f"yahoo_{field}"] = float(
            row[field]
        )

    result["yahoo_volume"] = float(
        row["volume"]
    )

    if "dividends" in row.index:

        result["yahoo_reported_dividend"] = float(
            row["dividends"]
        )

    if "stock_splits" in row.index:

        result["yahoo_reported_split"] = float(
            row["stock_splits"]
        )

    if "adj_close" in row.index:

        result["yahoo_adjusted_close"] = float(
            row["adj_close"]
        )

    difference = maximum_price_difference_bps(
        [row[field] for field in PRICE_FIELDS],
        [
            result[f"official_{field}"]
            for field in PRICE_FIELDS
        ],
    )

    result["yahoo_max_difference_bps"] = difference

    result["yahoo_price_match"] = bool(
        difference <= PRICE_TOLERANCE_BPS
    )

    result["yahoo_volume_match"] = volume_matches(
        row["volume"],
        result["official_volume"],
    )

    result["yahoo_to_official_close_ratio"] = float(
        row["close"] / result["official_close"]
    )

    if role != "target":

        result["anchor_compatible"] = bool(
            result["yahoo_price_match"]
            and result["yahoo_volume_match"]
        )

    if result["anchor_compatible"]:

        result["review_status"] = (
            "local_anchor_compatible"
        )

    elif row["volume"] == 0:

        result["review_status"] = (
            "zero_volume_recovery_candidate"
        )

    elif (
        result["yahoo_price_match"]
        and result["yahoo_volume_match"]
    ):

        result["review_status"] = (
            "reference_correspondence_passed"
        )

    else:

        result["review_status"] = (
            "price_or_volume_review_required"
        )

    return result


# ============================================================
# Historical recovery assessment
# ============================================================

def assess_target(
    item,
    acquisition_identity,
    history,
):

    target = item["target_session"]

    heading(f"HISTORICAL RECOVERY REVIEW: {target}")

    records = []

    sessions = [
        ("previous_anchor", item["previous_anchor"]),
        ("target", target),
        ("following_anchor", item["following_anchor"]),
    ]

    for role, session in sessions:

        if session is None:

            continue

        if item["reference_format"] == "legacy_bhavcopy":

            reference = get_legacy_reference(
                session,
                acquisition_identity,
            )

        else:

            reference = get_official_reference(
                session,
                acquisition_identity,
            )

            reference["reference_format"] = (
                "udiff_bhavcopy"
            )

        comparison = compare_reference(
            reference,
            history,
            target,
            role,
        )

        records.append(comparison)

        print(
            f"{session} | {role} | "
            f"{comparison['review_status']}"
        )

    target_record = [
        row for row in records
        if row["session_role"] == "target"
    ][0]

    anchors = [
        row for row in records
        if row["session_role"] != "target"
    ]

    anchor_checks_passed = (
        len(anchors) == 2
        and all(
            row["anchor_compatible"]
            for row in anchors
        )
    )

    if anchor_checks_passed:

        status = (
            "local_reference_compatible_"
            "corporate_actions_pending"
        )

    else:

        status = (
            "historical_price_basis_review_required"
        )

    summary = {
        "target_session": target,
        "anomaly_type": item["anomaly_type"],
        "previous_anchor": item["previous_anchor"],
        "following_anchor": item["following_anchor"],
        "official_isin": target_record["official_isin"],
        "official_open": target_record["official_open"],
        "official_high": target_record["official_high"],
        "official_low": target_record["official_low"],
        "official_close": target_record["official_close"],
        "official_volume": target_record["official_volume"],
        "anchor_checks_passed": anchor_checks_passed,
        "review_status": status,
        "automatic_recovery_approved": False,
        "historical_correction_applied": False,
    }

    print(
        f"Local anchor compatibility: "
        f"{'PASSED' if anchor_checks_passed else 'REVIEW'}"
    )

    return records, summary


# ============================================================
# Self-tests
# ============================================================

def run_self_tests():

    heading("HISTORICAL RECOVERY SELF-TESTS")

    history = pd.DataFrame({
        "trading_date": [
            "2026-01-02",
            "2026-01-05",
            "2026-01-06",
            "2026-01-07",
        ],
        "volume": [1000, 0, 0, 1500],
    })

    expected = set(history["trading_date"])

    previous, following = select_anchors(
        history,
        expected,
        "2026-01-05",
    )

    require(
        previous == "2026-01-02",
        "Previous anchor selection failed.",
    )

    require(
        following == "2026-01-07",
        "Following anchor selection failed.",
    )

    print("Valid neighbouring anchor selection: PASSED")
    print("Zero-volume anchor exclusion: PASSED")

    plans = build_review_plan(
        history,
        expected,
        [],
        ["2026-01-05", "2026-01-06"],
        [],
    )

    require(
        len(plans) == 2,
        "Anomaly review plan failed.",
    )

    print("Multiple anomaly planning: PASSED")


# ============================================================
# Existing version verification
# ============================================================

def verify_review(directory, identity):

    manifest = read_json(
        directory / "recovery_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Recovery review identity mismatch.",
    )

    require(
        manifest["version_id"] == directory.name,
        "Recovery review version mismatch.",
    )

    require(
        set(manifest["output_hashes"]) == {
            "reference_evidence.csv",
            "recovery_candidates.csv",
            "calendar_exclusions.csv",
        },
        "Unexpected recovery artifact inventory.",
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            file_sha256(directory / filename) == checksum,
            f"Recovery artifact checksum failure: {filename}",
        )

    verify_hashes(
        manifest["official_source_hashes"]
    )

    require(
        manifest["historical_corrections_applied"] is False
        and manifest["production_forecast_eligible"] is False,
        "Unexpected recovery approval.",
    )

    print("Recovery review integrity: PASSED")

    return manifest


# ============================================================
# Main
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
        "--reconciliation-version",
        required=True,
    )

    parser.add_argument(
        "--legacy-session",
        action="append",
        default=[],
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    symbol = args.symbol.strip().upper()

    heading("ON-DEMAND HISTORICAL RECOVERY REVIEW")

    print(f"Stock: {symbol}")

    print(
        "Execution mode: "
        + ("EXECUTE" if args.execute else "DRY RUN")
    )

    run_self_tests()

    heading("HISTORICAL SOURCE VALIDATION")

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

    reconciliation_version = args.reconciliation_version

    require(
        len(reconciliation_version) == 16
        and all(
            char in "0123456789abcdef"
            for char in reconciliation_version
        ),
        "Invalid reconciliation version.",
    )

    reconciliation_path = (
        RECONCILIATION_DIR
        / symbol
        / reconciliation_version
    )

    reconciliation_manifest_path = (
        reconciliation_path
        / "reconciliation_manifest.json"
    )

    reconciliation_manifest = read_json(
        reconciliation_manifest_path
    )

    reconciliation_identity = (
        reconciliation_manifest["version_identity"]
    )

    require(
        reconciliation_identity["symbol"] == symbol,
        "Reconciliation symbol mismatch.",
    )

    require(
        reconciliation_identity["acquisition_version"]
        == args.acquisition_version,
        "Reconciliation acquisition mismatch.",
    )

    require(
        version_id(reconciliation_identity)
        == reconciliation_version,
        "Reconciliation identity checksum mismatch.",
    )

    verify_existing(
        reconciliation_path,
        reconciliation_identity,
    )

    protected_hashes.update(
        reconciliation_identity["input_hashes"]
    )

    protected_hashes.update(
        reconciliation_manifest["official_source_hashes"]
    )

    protected_hashes[
        str(reconciliation_manifest_path)
    ] = file_sha256(
        reconciliation_manifest_path
    )

    for filename, checksum in reconciliation_manifest[
        "output_hashes"
    ].items():

        protected_hashes[
            str(reconciliation_path / filename)
        ] = checksum

    verify_hashes(protected_hashes)

    heading("HISTORICAL RECOVERY PLAN")

    plan = build_review_plan(
        history,
        expected,
        missing,
        zero_volume,
        args.legacy_session,
    )

    print(pd.DataFrame(plan).to_string(index=False))

    print(f"Calendar exclusions requiring review: {unexpected}")

    identity = {
        "schema_version": 1,
        "symbol": symbol,
        "acquisition_version": args.acquisition_version,
        "reconciliation_version": reconciliation_version,
        "review_plan": plan,
        "unexpected_sessions": unexpected,
        "input_hashes": protected_hashes,
        "price_tolerance_bps": PRICE_TOLERANCE_BPS,
        "volume_tolerance_ratio": VOLUME_TOLERANCE_RATIO,
    }

    identifier = version_id(identity)

    directory = OUTPUT_DIR / symbol / identifier

    print(f"\nRecovery review version: {identifier}")
    print(f"Recovery review directory: {directory}")

    if directory.exists():

        verify_review(directory, identity)
        verify_hashes(protected_hashes)

        print("Existing recovery review: VERIFIED")
        print("Duplicate recovery review: PREVENTED")

        print("\nHISTORICAL RECOVERY REVIEW: ALREADY AVAILABLE")

        return

    if not args.execute:

        verify_hashes(protected_hashes)

        print("Network downloads performed: NO")
        print("Historical corrections applied: NO")

        print("\nHISTORICAL RECOVERY REVIEW DRY RUN: COMPLETE")

        return

    project_hashes = capture_protected_hashes()

    evidence = []
    candidates = []

    for item in plan:

        records, summary = assess_target(
            item,
            acquisition_identity,
            history,
        )

        evidence.extend(records)
        candidates.append(summary)

    evidence_frame = pd.DataFrame(evidence)

    candidate_frame = pd.DataFrame(candidates)

    exclusion_frame = pd.DataFrame(
        [
            {
                "symbol": symbol,
                "trading_date": session,
                "reason": "not_expected_trading_session",
                "exclusion_recommended": True,
                "exclusion_applied": False,
            }
            for session in unexpected
        ],
        columns=[
            "symbol",
            "trading_date",
            "reason",
            "exclusion_recommended",
            "exclusion_applied",
        ],
    )

    heading("HISTORICAL RECOVERY CANDIDATES")

    print(
        candidate_frame.to_string(index=False)
    )

    heading("NEIGHBOURING SESSION EVIDENCE")

    if not evidence_frame.empty:

        columns = [
            "target_session",
            "trading_date",
            "session_role",
            "official_close",
            "yahoo_max_difference_bps",
            "yahoo_volume_match",
            "anchor_compatible",
        ]

        print(
            evidence_frame[columns].to_string(
                index=False
            )
        )

    official_hashes = {
        row["official_source_file"]:
        row["official_source_sha256"]
        for row in evidence
    }

    verify_hashes(protected_hashes)
    verify_hashes(official_hashes)
    verify_protected_hashes(project_hashes)

    heading("RECOVERY EVIDENCE PUBLICATION")

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="rr_",
        dir=directory.parent,
    ) as temporary:

        staging = Path(temporary) / "publish"

        staging.mkdir()

        outputs = {
            "reference_evidence.csv": evidence_frame,
            "recovery_candidates.csv": candidate_frame,
            "calendar_exclusions.csv": exclusion_frame,
        }

        output_hashes = {}

        for filename, frame in outputs.items():

            path = staging / filename

            frame.to_csv(path, index=False)

            output_hashes[filename] = file_sha256(path)

        summary = {
            "recovery_candidates": len(candidates),
            "official_reference_sessions": len({
                row["trading_date"]
                for row in evidence
            }),
            "anchor_compatible_candidates": sum(
                row["anchor_checks_passed"]
                for row in candidates
            ),
            "calendar_exclusion_candidates": len(
                unexpected
            ),
        }

        manifest = {
            "version_identity": identity,
            "version_id": identifier,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "summary": summary,
            "output_hashes": output_hashes,
            "official_source_hashes": official_hashes,
            "corporate_action_authority_verified": False,
            "full_historical_price_basis_verified": False,
            "automatic_recovery_approved": False,
            "historical_corrections_applied": False,
            "production_forecast_eligible": False,
            "live_forecasting_enabled": False,
        }

        write_json(
            staging / "recovery_manifest.json",
            manifest,
        )

        verify_hashes(protected_hashes)
        verify_hashes(official_hashes)
        verify_protected_hashes(project_hashes)

        require(
            not directory.exists(),
            "Recovery destination already exists.",
        )

        staging.rename(directory)

    verify_review(directory, identity)

    heading("FINAL SUMMARY")

    print(f"Stock reviewed: {symbol}")

    print(
        "Recovery candidates: "
        f"{summary['recovery_candidates']}"
    )

    print(
        "Official reference sessions: "
        f"{summary['official_reference_sessions']}"
    )

    print(
        "Locally compatible candidates: "
        f"{summary['anchor_compatible_candidates']}"
        f"/{summary['recovery_candidates']}"
    )

    print(
        "Calendar exclusion candidates: "
        f"{summary['calendar_exclusion_candidates']}"
    )

    print("Corporate action verification: PENDING")
    print("Historical corrections applied: NO")
    print("Original historical acquisition: UNCHANGED")
    print("Original research datasets: UNCHANGED")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(f"Recovery review directory: {directory}")

    print("\nHISTORICAL RECOVERY REVIEW: PASSED")


if __name__ == "__main__":

    main()
