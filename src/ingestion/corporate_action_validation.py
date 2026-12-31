
from __future__ import annotations

import argparse
import re
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.on_demand_reconciliation import (
    ROOT,
    PROCESSED,
    heading,
    require,
    file_sha256,
    read_json,
    write_json,
    version_id,
    verify_hashes,
    load_acquisition,
)

from src.ingestion.history_recovery_review import (
    OUTPUT_DIR as RECOVERY_DIR,
    verify_review,
)

from src.ingestion.daily_pipeline import (
    capture_protected_hashes,
    verify_protected_hashes,
)


# ============================================================
# Configuration
# ============================================================

RAW_DIR = (
    ROOT / "data" / "raw" / "nse" / "corporate_actions"
)

OUTPUT_DIR = (
    PROCESSED / "operational" / "corporate_action_validation"
)

DIVIDEND_TOLERANCE = 0.0001

DIVIDEND_PATTERN = re.compile(
    r"^(?:annual general meeting\s*(?:/|and)\s*)?"
    r"(?:(?:final|interim|special)\s+)?"
    r"dividend\s*[-:]?\s*"
    r"(?:rs\.?|re\.?|₹)\s*"
    r"(\d+(?:\.\d+)?)"
    r"\s*(?:/-)?\s*per\s+share$",
    flags=re.IGNORECASE,
)

REQUIRED_COLUMNS = {
    "SYMBOL",
    "COMPANY NAME",
    "SERIES",
    "PURPOSE",
    "FACE VALUE",
    "EX-DATE",
    "RECORD DATE",
    "BOOK CLOSURE START DATE",
    "BOOK CLOSURE END DATE",
}


# ============================================================
# Corporate action classification
# ============================================================

def classify_purpose(purpose):

    purpose = " ".join(str(purpose).split())

    lowered = purpose.lower()

    match = DIVIDEND_PATTERN.fullmatch(purpose)

    if match:

        amount = float(match.group(1))

        if np.isfinite(amount) and amount > 0:

            return "cash_dividend", amount

    if "split" in lowered or "sub-division" in lowered:

        return "stock_split_review", None

    if "bonus" in lowered:

        return "bonus_issue_review", None

    if "rights" in lowered:

        return "rights_issue_review", None

    if "dividend" in lowered:

        return "complex_dividend_review", None

    if "buyback" in lowered or "buy-back" in lowered:

        return "buyback_review", None

    if any(
        keyword in lowered
        for keyword in [
            "demerger",
            "merger",
            "amalgamation",
            "reduction",
            "restructuring",
        ]
    ):

        return "capital_restructuring_review", None

    return "unclassified_action_review", None


# ============================================================
# Self-tests
# ============================================================

def run_self_tests():

    heading("CORPORATE ACTION SELF-TESTS")

    require(
        classify_purpose(
            "Dividend - Rs 33 Per Share"
        ) == ("cash_dividend", 33.0),
        "Simple dividend parsing failed.",
    )

    require(
        classify_purpose(
            "Annual General Meeting/Dividend - Rs 21.10 Per Share"
        ) == ("cash_dividend", 21.10),
        "Combined AGM dividend parsing failed.",
    )

    require(
        classify_purpose(
            "Dividend - Rs 13/- Per Share"
        ) == ("cash_dividend", 13.0),
        "Dividend suffix parsing failed.",
    )

    print("Cash dividend parsing: PASSED")

    require(
        classify_purpose(
            "Fv Split Rs.10 To Rs.5"
        )[0] == "stock_split_review",
        "Stock split classification failed.",
    )

    require(
        classify_purpose(
            "Bonus 1:1"
        )[0] == "bonus_issue_review",
        "Bonus classification failed.",
    )

    print("Capital action classification: PASSED")

    require(
        classify_purpose(
            "Dividend Rs 10 Per Share + Special Dividend Rs 2 Per Share"
        )[0] == "complex_dividend_review",
        "Complex dividend protection failed.",
    )

    require(
        classify_purpose(
            "Unrecognized corporate event"
        )[0] == "unclassified_action_review",
        "Unknown event protection failed.",
    )

    print("Ambiguous corporate action protection: PASSED")


# ============================================================
# Official source validation
# ============================================================

def load_official_actions(source, identity):

    heading("OFFICIAL NSE CORPORATE ACTION SOURCE")

    source = Path(source).resolve()

    require(
        source.is_relative_to(RAW_DIR.resolve()),
        "Corporate action source must be inside the raw NSE directory.",
    )

    require(
        source.is_file(),
        f"Corporate action CSV not found: {source}",
    )

    frame = pd.read_csv(
        source,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        on_bad_lines="error",
    )

    frame.columns = [
        str(column).strip().upper()
        for column in frame.columns
    ]

    require(
        not frame.columns.duplicated().any(),
        "Duplicate corporate action columns.",
    )

    require(
        REQUIRED_COLUMNS.issubset(frame.columns),
        "Missing official corporate action columns: "
        f"{sorted(REQUIRED_COLUMNS - set(frame.columns))}",
    )

    require(
        not frame.empty,
        "Empty NSE export requires separate coverage review.",
    )

    for column in frame.columns:

        frame[column] = frame[column].str.strip()

    require(
        frame["SYMBOL"].eq(identity["symbol"]).all(),
        "Official source symbol mismatch.",
    )

    require(
        frame["SERIES"].eq("EQ").all(),
        "Unsupported security series in official source.",
    )

    require(
        frame["COMPANY NAME"].ne("").all(),
        "Missing company name.",
    )

    require(
        frame["COMPANY NAME"].nunique() == 1,
        "Multiple company names require identity review.",
    )

    require(
        frame["PURPOSE"].ne("").all(),
        "Missing corporate action purpose.",
    )

    require(
        not frame.duplicated().any(),
        "Duplicate official corporate action records.",
    )

    frame["ex_date"] = pd.to_datetime(
        frame["EX-DATE"],
        format="%d-%b-%Y",
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    start = identity["requested_start_date"]
    end = identity["requested_end_date"]

    frame["within_history_period"] = (
        frame["ex_date"].between(start, end)
    )

    classifications = [
        classify_purpose(purpose)
        for purpose in frame["PURPOSE"]
    ]

    frame["event_type"] = [
        item[0] for item in classifications
    ]

    frame["dividend_per_share"] = [
        item[1] for item in classifications
    ]

    frame["source_file"] = source.name

    frame["source_sha256"] = file_sha256(source)

    frame = frame.sort_values(
        ["ex_date", "PURPOSE"]
    ).reset_index(drop=True)

    print(f"Official source: {source.name}")
    print(f"Official company: {frame['COMPANY NAME'].iloc[0]}")
    print(f"Official records: {len(frame)}")

    print(
        "Within historical period: "
        f"{int(frame['within_history_period'].sum())}"
    )

    print(
        "Outside historical period: "
        f"{int((~frame['within_history_period']).sum())}"
    )

    print("Official symbol validation: PASSED")
    print("Official series validation: PASSED")

    return frame


# ============================================================
# Yahoo corporate action extraction
# ============================================================

def extract_yahoo_actions(history):

    heading("YAHOO HISTORICAL CORPORATE ACTIONS")

    required = {
        "trading_date",
        "dividends",
        "stock_splits",
    }

    require(
        required.issubset(history.columns),
        "Yahoo corporate action fields are unavailable.",
    )

    actions = history[
        [
            "trading_date",
            "dividends",
            "stock_splits",
        ]
    ].copy()

    for column in ["dividends", "stock_splits"]:

        actions[column] = pd.to_numeric(
            actions[column],
            errors="raise",
        )

        require(
            np.isfinite(
                actions[column].to_numpy(dtype=float)
            ).all(),
            f"Non-finite Yahoo action values: {column}",
        )

        require(
            actions[column].ge(0).all(),
            f"Negative Yahoo action values: {column}",
        )

    selected = actions.loc[
        actions["dividends"].ne(0)
        | actions["stock_splits"].ne(0)
    ].copy()

    print(
        "Yahoo dividend sessions: "
        f"{int(selected['dividends'].ne(0).sum())}"
    )

    print(
        "Yahoo stock split sessions: "
        f"{int(selected['stock_splits'].ne(0).sum())}"
    )

    if selected.empty:

        print("No Yahoo corporate actions reported.")

    else:

        print(selected.to_string(index=False))

    return selected


# ============================================================
# Corporate action reconciliation
# ============================================================

def reconcile_actions(official, yahoo, expected):

    heading("CORPORATE ACTION RECONCILIATION")

    scoped = official.loc[
        official["within_history_period"]
    ].copy()

    official_dates = set(scoped["ex_date"])
    yahoo_dates = set(yahoo["trading_date"])

    dates = sorted(official_dates | yahoo_dates)

    records = []

    for session in dates:

        official_rows = scoped.loc[
            scoped["ex_date"].eq(session)
        ]

        yahoo_rows = yahoo.loc[
            yahoo["trading_date"].eq(session)
        ]

        dividend_rows = official_rows.loc[
            official_rows["event_type"].eq(
                "cash_dividend"
            )
        ]

        unsupported_rows = official_rows.loc[
            official_rows["event_type"].ne(
                "cash_dividend"
            )
        ]

        require(
            len(yahoo_rows) <= 1,
            "Duplicate Yahoo corporate action sessions.",
        )

        official_dividend = (
            float(
                dividend_rows["dividend_per_share"].sum()
            )
            if not dividend_rows.empty
            else 0.0
        )

        yahoo_dividend = (
            float(yahoo_rows["dividends"].iloc[0])
            if not yahoo_rows.empty
            else 0.0
        )

        yahoo_split = (
            float(yahoo_rows["stock_splits"].iloc[0])
            if not yahoo_rows.empty
            else 0.0
        )

        difference = abs(
            official_dividend - yahoo_dividend
        )

        if session not in expected:

            status = "calendar_review_required"

        elif not unsupported_rows.empty:

            status = "official_action_review_required"

        elif yahoo_split != 0:

            status = "yahoo_split_review_required"

        elif len(dividend_rows) > 1:

            status = "multiple_dividend_review_required"

        elif official_rows.empty:

            status = "official_event_missing"

        elif yahoo_rows.empty:

            status = "yahoo_event_missing"

        elif difference > DIVIDEND_TOLERANCE:

            status = "dividend_amount_mismatch"

        elif (
            len(dividend_rows) == 1
            and yahoo_dividend > 0
        ):

            status = "matched_cash_dividend"

        else:

            status = "action_review_required"

        records.append({
            "trading_date": session,
            "official_event_count": len(official_rows),
            "official_dividend": official_dividend,
            "yahoo_dividend": yahoo_dividend,
            "dividend_absolute_difference": difference,
            "yahoo_stock_split": yahoo_split,
            "official_purpose": " | ".join(
                official_rows["PURPOSE"].tolist()
            ),
            "official_event_types": " | ".join(
                official_rows["event_type"].tolist()
            ),
            "expected_trading_session": session in expected,
            "review_status": status,
        })

    columns = [
        "trading_date",
        "official_event_count",
        "official_dividend",
        "yahoo_dividend",
        "dividend_absolute_difference",
        "yahoo_stock_split",
        "official_purpose",
        "official_event_types",
        "expected_trading_session",
        "review_status",
    ]

    comparison = pd.DataFrame(
        records,
        columns=columns,
    )

    if comparison.empty:

        print("No reported events inside historical period.")

    else:

        print(
            comparison[
                [
                    "trading_date",
                    "official_dividend",
                    "yahoo_dividend",
                    "yahoo_stock_split",
                    "review_status",
                ]
            ].to_string(index=False)
        )

    return comparison


# ============================================================
# Recovery window isolation
# ============================================================

def check_recovery_windows(
    recovery_manifest,
    official,
    yahoo,
):

    heading("HISTORICAL RECOVERY WINDOW REVIEW")

    plan = recovery_manifest[
        "version_identity"
    ]["review_plan"]

    records = []

    for item in plan:

        target = item["target_session"]

        previous = item["previous_anchor"]
        following = item["following_anchor"]

        if previous is None or following is None:

            records.append({
                "target_session": target,
                "previous_anchor": previous,
                "following_anchor": following,
                "official_events_in_window": None,
                "yahoo_events_in_window": None,
                "review_status": "incomplete_anchor_window",
            })

            continue

        official_events = official.loc[
            official["ex_date"].between(
                previous,
                following,
            )
        ]

        yahoo_events = yahoo.loc[
            yahoo["trading_date"].between(
                previous,
                following,
            )
        ]

        no_reported_events = (
            official_events.empty
            and yahoo_events.empty
        )

        records.append({
            "target_session": target,
            "previous_anchor": previous,
            "following_anchor": following,
            "official_events_in_window": len(
                official_events
            ),
            "yahoo_events_in_window": len(
                yahoo_events
            ),
            "review_status": (
                "no_reported_corporate_actions"
                if no_reported_events
                else "corporate_action_window_review_required"
            ),
        })

    result = pd.DataFrame(
        records,
        columns=[
            "target_session",
            "previous_anchor",
            "following_anchor",
            "official_events_in_window",
            "yahoo_events_in_window",
            "review_status",
        ],
    )

    print(result.to_string(index=False))

    return result


# ============================================================
# Version verification
# ============================================================

def verify_existing_version(directory, identity):

    manifest = read_json(
        directory / "corporate_action_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Existing corporate action identity mismatch.",
    )

    require(
        manifest["version_id"] == directory.name,
        "Corporate action version mismatch.",
    )

    require(
        set(manifest["output_hashes"]) == {
            "official_events.csv",
            "event_comparison.csv",
            "recovery_event_review.csv",
        },
        "Unexpected corporate action output inventory.",
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            file_sha256(directory / filename) == checksum,
            f"Corporate action artifact mismatch: {filename}",
        )

    require(
        manifest["historical_corrections_applied"] is False
        and manifest["production_forecast_eligible"] is False,
        "Unexpected approval flag.",
    )

    print("Existing corporate action version: VERIFIED")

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
        "--recovery-version",
        required=True,
    )

    parser.add_argument(
        "--source",
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    symbol = args.symbol.strip().upper()

    source = Path(args.source).resolve()

    heading("OFFICIAL CORPORATE ACTION VALIDATION")

    print(f"Stock: {symbol}")

    print(
        "Execution mode: "
        + ("EXECUTE" if args.execute else "DRY RUN")
    )

    run_self_tests()

    heading("HISTORICAL ACQUISITION VALIDATION")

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

    recovery_version = args.recovery_version

    require(
        bool(re.fullmatch(
            r"[a-f0-9]{16}",
            recovery_version,
        )),
        "Invalid recovery review version.",
    )

    recovery_path = (
        RECOVERY_DIR / symbol / recovery_version
    )

    recovery_manifest_path = (
        recovery_path / "recovery_manifest.json"
    )

    recovery_manifest = read_json(
        recovery_manifest_path
    )

    recovery_identity = recovery_manifest[
        "version_identity"
    ]

    require(
        recovery_identity["symbol"] == symbol,
        "Recovery review symbol mismatch.",
    )

    require(
        recovery_identity["acquisition_version"]
        == args.acquisition_version,
        "Recovery acquisition version mismatch.",
    )

    require(
        version_id(recovery_identity)
        == recovery_version,
        "Recovery review identity checksum mismatch.",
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

    protected_hashes[
        str(recovery_manifest_path)
    ] = file_sha256(recovery_manifest_path)

    for filename, checksum in recovery_manifest[
        "output_hashes"
    ].items():

        protected_hashes[
            str(recovery_path / filename)
        ] = checksum

    require(
        source.is_file(),
        "Corporate action source file missing.",
    )

    protected_hashes[str(source)] = file_sha256(
        source
    )

    verify_hashes(protected_hashes)

    official = load_official_actions(
        source,
        acquisition_identity,
    )

    yahoo = extract_yahoo_actions(history)

    comparison = reconcile_actions(
        official,
        yahoo,
        expected,
    )

    windows = check_recovery_windows(
        recovery_manifest,
        official,
        yahoo,
    )

    matched = int(
        comparison["review_status"].eq(
            "matched_cash_dividend"
        ).sum()
    )

    review_required = int(
        comparison["review_status"].ne(
            "matched_cash_dividend"
        ).sum()
    )

    windows_clear = int(
        windows["review_status"].eq(
            "no_reported_corporate_actions"
        ).sum()
    )

    reported_events_match = (
        review_required == 0
    )

    recovery_windows_clear = (
        windows_clear == len(windows)
    )

    summary = {
        "official_records": len(official),
        "official_records_in_scope": int(
            official["within_history_period"].sum()
        ),
        "official_records_outside_scope": int(
            (~official["within_history_period"]).sum()
        ),
        "matched_cash_dividends": matched,
        "records_requiring_review": review_required,
        "recovery_windows": len(windows),
        "recovery_windows_without_reported_actions":
            windows_clear,
    }

    identity = {
        "schema_version": 1,
        "symbol": symbol,
        "acquisition_version": args.acquisition_version,
        "recovery_version": recovery_version,
        "source_filename": source.name,
        "source_sha256": file_sha256(source),
        "source_method": "manual_nse_csv_export",
        "input_hashes": protected_hashes,
        "dividend_tolerance": DIVIDEND_TOLERANCE,
    }

    identifier = version_id(identity)

    directory = OUTPUT_DIR / symbol / identifier

    heading("CORPORATE ACTION ASSESSMENT SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(
        "Reported historical events: "
        + (
            "MATCHED"
            if reported_events_match
            else "REVIEW REQUIRED"
        )
    )

    print(
        "Recovery window assessment: "
        + (
            "NO REPORTED EVENTS"
            if recovery_windows_clear
            else "REVIEW REQUIRED"
        )
    )

    print(
        "Independent export completeness verification: "
        "NOT PERFORMED"
    )

    print(f"Validation version: {identifier}")
    print(f"Validation directory: {directory}")

    if directory.exists():

        verify_existing_version(
            directory,
            identity,
        )

        verify_hashes(protected_hashes)

        print("Duplicate validation version: PREVENTED")

        print("\nCORPORATE ACTION VALIDATION: ALREADY AVAILABLE")

        return

    if not args.execute:

        verify_hashes(protected_hashes)

        print("Historical corrections applied: NO")
        print("New validation artifacts published: NO")

        print("\nCORPORATE ACTION VALIDATION DRY RUN: COMPLETE")

        return

    project_hashes = capture_protected_hashes()

    heading("CORPORATE ACTION EVIDENCE PUBLICATION")

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="ca_",
        dir=directory.parent,
    ) as temporary:

        staging = Path(temporary) / "publish"

        staging.mkdir()

        outputs = {
            "official_events.csv": official,
            "event_comparison.csv": comparison,
            "recovery_event_review.csv": windows,
        }

        output_hashes = {}

        for filename, frame in outputs.items():

            path = staging / filename

            frame.to_csv(path, index=False)

            output_hashes[filename] = file_sha256(
                path
            )

        manifest = {
            "version_identity": identity,
            "version_id": identifier,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "summary": summary,
            "output_hashes": output_hashes,
            "reported_events_match_official_export":
                reported_events_match,
            "recovery_windows_clear_of_reported_actions":
                recovery_windows_clear,
            "official_source_method":
                "manual_nse_csv_export",
            "independent_export_completeness_verified":
                False,
            "full_historical_price_basis_verified":
                False,
            "automatic_recovery_approved":
                False,
            "historical_corrections_applied":
                False,
            "production_forecast_eligible":
                False,
            "live_forecasting_enabled":
                False,
        }

        write_json(
            staging / "corporate_action_manifest.json",
            manifest,
        )

        verify_hashes(protected_hashes)
        verify_protected_hashes(project_hashes)

        require(
            not directory.exists(),
            "Corporate action version already exists.",
        )

        staging.rename(directory)

    verify_existing_version(
        directory,
        identity,
    )

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    heading("FINAL SUMMARY")

    print(f"Stock validated: {symbol}")
    print(f"Official corporate action records: {len(official)}")
    print(f"Matched cash dividends: {matched}")
    print(f"Records requiring review: {review_required}")
    print(f"Recovery windows checked: {len(windows)}")

    print(
        f"Windows without reported actions: "
        f"{windows_clear}/{len(windows)}"
    )

    print(
        "Official export reconciliation: "
        + (
            "PASSED"
            if reported_events_match
            else "REVIEW REQUIRED"
        )
    )

    print("Independent export completeness: NOT VERIFIED")
    print("Historical corrections applied: NO")
    print("Original historical acquisition: UNCHANGED")
    print("Original NSE sources: UNCHANGED")
    print("Original research datasets: UNCHANGED")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(f"Validation directory: {directory}")

    if reported_events_match and recovery_windows_clear:

        print("\nCORPORATE ACTION EXPORT RECONCILIATION: PASSED")

    else:

        print("\nCORPORATE ACTION EXPORT RECONCILIATION: REVIEW REQUIRED")


if __name__ == "__main__":

    main()
