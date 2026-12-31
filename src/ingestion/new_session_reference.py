from __future__ import annotations

import argparse
import hashlib
import json

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.historical_data import (
    load_universe,
    download_history,
    standardize_data,
    validate_data,
    get_cutoff_date,
)

from src.ingestion.source_reconciliation import (
    compare_sources,
)

from src.trading_calendar import get_trading_sessions


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

MARKET_DATA_PATH = (
    PROCESSED_DIR
    / "consolidated"
    / "daily_market_data.parquet"
)

CANDIDATE_PATH = (
    PROCESSED_DIR
    / "universe"
    / "multi_session_reconciliation"
    / "all_daily_candidates.csv"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "config"
    / "universe.json"
)

OUTPUT_DIR = (
    PROCESSED_DIR
    / "reference_validation"
    / "yahoo_finance"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

ANCHOR_TOLERANCE_BPS = 0.01

VOLUME_TOLERANCE = 0.01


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


def normalize_dates(frame):

    frame = frame.copy()

    frame["trading_date"] = pd.to_datetime(
        frame["trading_date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    return frame


def save_csv(frame, path):

    temporary_path = path.with_suffix(".tmp.csv")

    frame.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)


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
# Reference session schedule
# ============================================================

def build_reference_schedule(
    anchor_date,
    end_date,
):

    sessions = get_trading_sessions(
        anchor_date,
        end_date,
    )

    session_dates = sorted(
        {
            pd.Timestamp(session).strftime(
                "%Y-%m-%d"
            )
            for session in sessions
        }
    )

    require(
        len(session_dates) >= 2,
        "Reference schedule must include new sessions.",
    )

    require(
        session_dates[0] == anchor_date,
        "Anchor date is not a trading session.",
    )

    require(
        session_dates[-1] == end_date,
        "Requested end date is not a trading session.",
    )

    require(
        pd.Timestamp(end_date).date()
        <= get_cutoff_date(),
        "Requested end date exceeds historical cutoff.",
    )

    print(f"Reference sessions: {len(session_dates)}")

    print(f"Anchor session: {anchor_date}")

    print(f"Final session: {end_date}")

    return session_dates


# ============================================================
# Load protected existing market dataset
# ============================================================

def load_original_market(
    anchor_date,
    instruments,
):

    market = pd.read_parquet(
        MARKET_DATA_PATH
    )

    market = normalize_dates(market)

    require(
        not market.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate consolidated market observations.",
    )

    required_tickers = {
        item["ticker"]
        for item in instruments
    }

    require(
        set(market["ticker"]) == required_tickers,
        "Existing market universe mismatch.",
    )

    require(
        market["trading_date"].max()
        == anchor_date,
        "Anchor does not match latest consolidated date.",
    )

    anchor = market[
        market["trading_date"].eq(
            anchor_date
        )
    ].copy()

    require(
        set(anchor["ticker"]) == required_tickers,
        "Incomplete existing anchor coverage.",
    )

    print(
        f"Original market observations: {len(market):,}"
    )

    print(
        f"Existing anchor records: {len(anchor)}"
    )

    print("Existing market integrity: PASSED")

    return market, anchor


# ============================================================
# Load Global Datafeeds daily candidates
# ============================================================

def load_daily_candidates(
    session_dates,
    instruments,
):

    candidates = pd.read_csv(
        CANDIDATE_PATH
    )

    candidates = normalize_dates(
        candidates
    )

    candidates = candidates[
        candidates["trading_date"].isin(
            session_dates
        )
    ].copy()

    required_tickers = {
        item["ticker"]
        for item in instruments
    }

    require(
        not candidates.duplicated(
            [
                "canonical_symbol",
                "trading_date",
            ]
        ).any(),
        "Duplicate daily market candidates.",
    )

    require(
        set(candidates["canonical_symbol"])
        == required_tickers,
        "Candidate instrument universe mismatch.",
    )

    expected_count = (
        len(session_dates)
        * len(instruments)
    )

    require(
        len(candidates) == expected_count,
        "Incomplete candidate trading session coverage.",
    )

    for trading_date in session_dates:

        session = candidates[
            candidates["trading_date"].eq(
                trading_date
            )
        ]

        require(
            set(session["canonical_symbol"])
            == required_tickers,
            f"Incomplete daily coverage: {trading_date}",
        )

    price_columns = [
        f"provider_{target}"
        for target in PRICE_NAMES
    ]

    prices = candidates[
        price_columns
    ].to_numpy(dtype=float)

    require(
        np.isfinite(prices).all()
        and (prices > 0).all(),
        "Invalid candidate market prices.",
    )

    require(
        not candidates[
            "production_ingestion_approved"
        ].any(),
        "Unexpected approved candidate records.",
    )

    print(f"Candidate observations: {len(candidates)}")

    print("Candidate universe coverage: PASSED")

    return candidates


# ============================================================
# Independent reference download
# ============================================================

def retry_latest_missing_closes(
    frame,
    instrument,
    session_dates,
    retry_events=None,
):
    """Retrieve only missing closing prices from Yahoo's single-session response.

    Do not infer values, replace already populated fields, repair the anchor,
    or accept an incomplete or contradictory retry response.
    """
    if not frame.isna().any().any():
        return frame

    symbol = instrument["ticker"]
    require(
        len(session_dates) >= 2
        and len(frame) == len(session_dates)
        and not frame["trading_date"].duplicated().any()
        and set(frame["trading_date"]) == set(session_dates),
        f"Unexpected session coverage before retry: {symbol}",
    )
    latest = session_dates[-1]
    incomplete = frame.loc[frame.isna().any(axis=1)]
    require(
        len(incomplete) == 1
        and incomplete["trading_date"].iloc[0] == latest,
        f"Missing values outside the latest session: {symbol}",
    )
    original_row = incomplete.iloc[0]
    missing_fields = original_row.index[original_row.isna()].tolist()
    require(
        bool(missing_fields)
        and set(missing_fields).issubset({"close", "adj_close"}),
        f"Unsupported missing fields for {symbol}: {missing_fields}",
    )
    retry_start = pd.Timestamp(latest).date()
    retry_end = retry_start + timedelta(days=1)
    print(
        f"Latest session incomplete: {symbol} {latest} "
        f"missing={missing_fields}"
    )
    print(f"Retrying Yahoo single session: {retry_start} to {retry_end} (exclusive)")
    raw = download_history(instrument["provider_ticker"], retry_start, retry_end)
    require(
        raw is not None and not raw.empty,
        f"Empty single-session reference retry: {symbol}",
    )
    retry = normalize_dates(standardize_data(raw, instrument))
    validate_data(retry)
    require(
        len(retry) == 1 and retry["trading_date"].iloc[0] == latest
        and list(retry.columns) == list(frame.columns),
        f"Single-session retry identity/schema mismatch: {symbol}",
    )
    retry_row = retry.iloc[0]
    available = original_row.index[original_row.notna()]
    # Exact comparison: do not silently accept revisions to prices, volume,
    # corporate actions or identity values in the already observed response.
    require(
        all(original_row[col] == retry_row[col] for col in available),
        f"Single-session retry conflicts with existing Yahoo observations: {symbol}",
    )
    recovered = frame.copy(deep=True)
    mask = recovered["trading_date"].eq(latest)
    for field in missing_fields:
        recovered.loc[mask, field] = retry_row[field]
    validate_data(recovered)
    pd.testing.assert_frame_equal(
        recovered.loc[~mask], frame.loc[~mask], check_exact=True
    )
    event = {
        "ticker": symbol,
        "provider_ticker": instrument["provider_ticker"],
        "trading_date": latest,
        "missing_fields": missing_fields,
        "recovered_values": {field: float(retry_row[field]) for field in missing_fields},
        "retry_start": retry_start.isoformat(),
        "retry_end_exclusive": retry_end.isoformat(),
        "retrieved_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "source": "yahoo_finance",
        "method": "single_session_retry",
        "previously_available_fields_unchanged": True,
    }
    if retry_events is not None:
        retry_events.append(event)
    print(f"Yahoo single-session retry: PASSED | {symbol} | {latest}")
    print("Existing reference observations: PRESERVED")
    print("Adjusted-close fabrication: NOT PERFORMED")
    return recovered


def download_reference_data(
    instruments,
    session_dates,
    retry_events=None,
):

    start_date = pd.Timestamp(
        session_dates[0]
    ).date()

    # The historical downloader uses an exclusive end date.

    end_date = (
        pd.Timestamp(
            session_dates[-1]
        ).date()
        + timedelta(days=1)
    )

    frames = []

    for instrument in instruments:

        print(
            f"\nDownloading: {instrument['ticker']}"
        )

        print(
            "Provider symbol: "
            f"{instrument['provider_ticker']}"
        )

        raw = download_history(
            instrument["provider_ticker"],
            start_date,
            end_date,
        )

        require(
            raw is not None and not raw.empty,
            (
                "No reference data returned: "
                f"{instrument['ticker']}"
            ),
        )

        standardized = standardize_data(
            raw,
            instrument,
        )

        standardized = normalize_dates(
            standardized
        )

        standardized = retry_latest_missing_closes(
            standardized, instrument, session_dates, retry_events
        )

        validate_data(
            standardized
        )

        require(
            set(standardized["trading_date"])
            == set(session_dates),
            (
                "Reference session mismatch: "
                f"{instrument['ticker']}"
            ),
        )

        require(
            len(standardized) == len(session_dates),
            "Unexpected reference record count.",
        )

        numeric_columns = (
            PRICE_NAMES
            + [
                "adj_close",
                "volume",
                "dividends",
                "stock_splits",
            ]
        )

        require(
            np.isfinite(
                standardized[numeric_columns]
                .to_numpy(dtype=float)
            ).all(),
            "Non-finite reference numeric values.",
        )

        frames.append(
            standardized
        )

        print(
            f"Reference records: {len(standardized)}"
        )

        print("Reference validation: PASSED")

    reference = pd.concat(
        frames,
        ignore_index=True,
    )

    require(
        not reference.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate reference observations.",
    )

    require(
        len(reference)
        == len(instruments) * len(session_dates),
        "Incomplete reference dataset.",
    )

    return reference.sort_values(
        ["trading_date", "ticker"]
    ).reset_index(drop=True)


# ============================================================
# Existing price-basis anchor comparison
# ============================================================

def compare_anchor(
    original_anchor,
    reference,
    anchor_date,
):

    downloaded_anchor = reference[
        reference["trading_date"].eq(
            anchor_date
        )
    ].copy()

    columns = (
        ["ticker", "trading_date"]
        + PRICE_NAMES
        + [
            "adj_close",
            "volume",
            "dividends",
            "stock_splits",
        ]
    )

    compared = original_anchor[
        columns
    ].merge(
        downloaded_anchor[columns],
        on=[
            "ticker",
            "trading_date",
        ],
        how="inner",
        validate="one_to_one",
        suffixes=(
            "_original",
            "_downloaded",
        ),
    )

    require(
        len(compared) == len(original_anchor),
        "Anchor comparison lost observations.",
    )

    differences = []

    for target in (
        PRICE_NAMES + ["adj_close"]
    ):

        difference_column = (
            f"{target}_difference_bps"
        )

        compared[difference_column] = (
            (
                compared[f"{target}_downloaded"]
                / compared[f"{target}_original"]
            )
            - 1.0
        ) * 10000.0

        differences.append(
            difference_column
        )

    compared["max_difference_bps"] = (
        compared[differences]
        .abs()
        .max(axis=1)
    )

    compared["anchor_prices_match"] = (
        compared["max_difference_bps"]
        .le(ANCHOR_TOLERANCE_BPS)
    )

    compared["anchor_volume_match"] = (
        compared["volume_original"]
        .eq(compared["volume_downloaded"])
        .fillna(False)
    )

    compared["anchor_actions_match"] = (
        compared["dividends_original"]
        .eq(compared["dividends_downloaded"])
        & compared["stock_splits_original"]
        .eq(compared["stock_splits_downloaded"])
    )

    compared["anchor_compatible"] = (
        compared["anchor_prices_match"]
        & compared["anchor_volume_match"]
        & compared["anchor_actions_match"]
    )

    print(
        compared[
            [
                "ticker",
                "max_difference_bps",
                "anchor_prices_match",
                "anchor_volume_match",
                "anchor_actions_match",
                "anchor_compatible",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}",
        )
    )

    return compared


# ============================================================
# Cross-source comparison
# ============================================================

def compare_reference_sources(
    candidates,
    reference,
):

    renamed = reference[
        [
            "ticker",
            "trading_date",
            *PRICE_NAMES,
            "volume",
            "adj_close",
            "dividends",
            "stock_splits",
        ]
    ].rename(
        columns={
            "ticker": "canonical_symbol",
            **{
                column: f"reference_{column}"
                for column in (
                    PRICE_NAMES
                    + [
                        "volume",
                        "adj_close",
                        "dividends",
                        "stock_splits",
                    ]
                )
            },
        }
    )

    compared = compare_sources(
        candidates,
        renamed,
    )

    is_security = compared[
        "instrument_group"
    ].eq("security")

    compared["volume_match"] = (
        ~is_security
        | compared["volume_sum_ratio"]
        .sub(1.0)
        .abs()
        .le(VOLUME_TOLERANCE)
    )

    compared["reported_corporate_action"] = (
        compared["reference_dividends"].ne(0)
        | compared["reference_stock_splits"].ne(0)
    )

    compared["reference_checks_passed"] = (
        compared["price_correspondence"].eq(
            "within_price_tolerance"
        )
        & compared["volume_match"]
        & ~compared["reported_corporate_action"]
    )

    compared["production_ingestion_approved"] = False

    return compared


# ============================================================
# Main
# ============================================================

def run_reference_self_tests():
    """Exercise the real download path with mocked Yahoo responses only."""
    import sys
    from unittest.mock import patch
    from datetime import date

    instrument = {"ticker": "TEST", "provider_ticker": "TEST.NS",
                  "instrument_group": "security"}
    sessions = ["2026-12-28", "2026-12-29"]
    idx = pd.to_datetime(sessions).tz_localize("Asia/Kolkata")
    complete = pd.DataFrame({
        "Open": [100.0, 101.0], "High": [103.0, 104.0],
        "Low": [99.0, 100.0], "Close": [101.0, 102.0],
        "Adj Close": [100.0, 101.0], "Volume": [1000, 1200],
        "Dividends": [0.0, 0.0], "Stock Splits": [0.0, 0.0],
    }, index=idx)
    incomplete = complete.copy()
    incomplete.loc[idx[-1], ["Close", "Adj Close"]] = np.nan
    single = complete.iloc[[-1]].copy()
    this_module = sys.modules[__name__]

    def execute(responses, dates=sessions):
        events = []
        with patch.object(this_module, "download_history", side_effect=responses) as fetch:
            result = download_reference_data([instrument], dates, events)
            return result, events, fetch.call_args_list

    expected = normalize_dates(standardize_data(complete, instrument))
    result, events, calls = execute([incomplete, single])
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    require(
        len(calls) == 2
        and calls[-1].args == ("TEST.NS", date(2026, 12, 29), date(2026, 12, 30))
        and len(events) == 1
        and events[0]["recovered_values"] == {"close": 102.0, "adj_close": 101.0},
        "Retry recovery/provenance self-test failed.",
    )
    result, events, calls = execute([complete])
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    require(len(calls) == 1 and not events, "Complete data must not trigger a retry.")

    partial = complete.copy()
    partial.loc[idx[-1], "Adj Close"] = np.nan
    result, events, calls = execute([partial, single])
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    require(events[0]["missing_fields"] == ["adj_close"], "Unexpected field replacement.")

    def reject(responses):
        try:
            execute(responses)
        except (RuntimeError, ValueError, AssertionError):
            return
        raise AssertionError("Unsafe reference response unexpectedly accepted.")

    wrong_date = complete.iloc[[0]].copy()
    conflicting = single.copy()
    conflicting.loc[idx[-1], "Volume"] += 1
    corporate_conflict = single.copy()
    corporate_conflict.loc[idx[-1], "Dividends"] = 1.0
    old_missing = complete.copy()
    old_missing.loc[idx[0], "Close"] = np.nan
    other_missing = incomplete.copy()
    other_missing.loc[idx[-1], "Open"] = np.nan
    reject([incomplete, wrong_date])
    reject([incomplete, conflicting])
    reject([incomplete, corporate_conflict])
    reject([incomplete, incomplete.iloc[[-1]]])
    reject([incomplete, single.iloc[0:0]])
    reject([old_missing])
    reject([other_missing])
    reject([incomplete.iloc[[-1]]])
    reject([pd.concat([incomplete, incomplete.iloc[[-1]]])])
    print("Single-session retry and field-level provenance: PASSED")
    print("Complete-data path and historical preservation: PASSED")
    print("Unsafe retry, missing history and conflicting fields rejection: PASSED")
    print("No network or project data accessed by self-tests.")
    print("NEW SESSION REFERENCE SELF-TESTS: PASSED")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Download independent reference data "
            "without replacing original market datasets."
        )
    )

    parser.add_argument(
        "--anchor-date",
    )

    parser.add_argument(
        "--end-date",
    )

    parser.add_argument("--self-test", action="store_true")

    args = parser.parse_args()

    if args.self_test:
        if args.anchor_date is not None or args.end_date is not None:
            parser.error("--self-test cannot be combined with market dates")
        run_reference_self_tests()
        return
    if args.anchor_date is None or args.end_date is None:
        parser.error("--anchor-date and --end-date are required")

    anchor_date = pd.Timestamp(
        args.anchor_date
    ).strftime("%Y-%m-%d")

    end_date = pd.Timestamp(
        args.end_date
    ).strftime("%Y-%m-%d")

    heading("NEW MARKET SESSION REFERENCE VALIDATION")

    protected_paths = [
        MARKET_DATA_PATH,
        CANDIDATE_PATH,
        CONFIG_PATH,
    ]

    original_hashes = {
        path: file_sha256(path)
        for path in protected_paths
    }

    heading("REFERENCE SESSION SCHEDULE")

    session_dates = build_reference_schedule(
        anchor_date,
        end_date,
    )

    instruments = load_universe()

    print(
        f"Configured instruments: {len(instruments)}"
    )

    heading("ORIGINAL MARKET DATA VALIDATION")

    original_market, original_anchor = (
        load_original_market(
            anchor_date,
            instruments,
        )
    )

    heading("GLOBAL DATAFEEDS CANDIDATE VALIDATION")

    candidates = load_daily_candidates(
        session_dates,
        instruments,
    )

    heading("INDEPENDENT YAHOO FINANCE DOWNLOAD")

    retry_events = []
    reference = download_reference_data(
        instruments,
        session_dates,
        retry_events,
    )
    print(f"Successful single-session reference retries: {len(retry_events)}")

    heading("EXISTING PRICE-BASIS ANCHOR COMPARISON")

    anchor_comparison = compare_anchor(
        original_anchor,
        reference,
        anchor_date,
    )

    heading("CROSS-SOURCE MARKET COMPARISON")

    compared = compare_reference_sources(
        candidates,
        reference,
    )

    new_comparisons = compared[
        compared["trading_date"].gt(
            anchor_date
        )
    ].copy()

    heading("NEW SESSION VALIDATION SUMMARY")

    summary = (
        new_comparisons.groupby(
            "trading_date",
            as_index=False,
        )
        .agg(
            records=(
                "canonical_symbol",
                "size",
            ),
            price_matches=(
                "price_correspondence",
                lambda values: int(
                    values.eq(
                        "within_price_tolerance"
                    ).sum()
                ),
            ),
            reference_checks_passed=(
                "reference_checks_passed",
                "sum",
            ),
            reported_corporate_actions=(
                "reported_corporate_action",
                "sum",
            ),
            max_price_difference_bps=(
                "maximum_price_difference_bps",
                "max",
            ),
        )
    )

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    anchor_compatible = bool(
        anchor_comparison[
            "anchor_compatible"
        ].all()
    )

    reference_passed = bool(
        new_comparisons[
            "reference_checks_passed"
        ].all()
    )

    review = new_comparisons[
        ~new_comparisons[
            "reference_checks_passed"
        ]
    ].copy()

    if not review.empty:

        heading("REFERENCE DIFFERENCES REQUIRING REVIEW")

        print(
            review[
                [
                    "ticker"
                    if "ticker" in review.columns
                    else "canonical_symbol",
                    "trading_date",
                    "maximum_price_difference_bps",
                    "volume_sum_ratio",
                    "reported_corporate_action",
                    "reference_checks_passed",
                ]
            ].to_string(index=False)
        )

    heading("CORPORATE ACTION SCREENING")

    actions = reference[
        reference["dividends"].ne(0)
        | reference["stock_splits"].ne(0)
    ]

    if actions.empty:

        print(
            "Yahoo-reported corporate actions: NONE"
        )

    else:

        print(
            actions[
                [
                    "ticker",
                    "trading_date",
                    "dividends",
                    "stock_splits",
                ]
            ].to_string(index=False)
        )

    heading("ORIGINAL SOURCE INTEGRITY")

    for path, original_hash in (
        original_hashes.items()
    ):

        require(
            file_sha256(path) == original_hash,
            f"Protected source modified: {path}",
        )

    print("Original consolidated dataset: UNCHANGED")
    print("Original candidate dataset: UNCHANGED")
    print("Original research configuration: UNCHANGED")

    heading("SAVING REFERENCE VALIDATION RESULTS")

    report_dir = (
        OUTPUT_DIR
        / f"{anchor_date}_to_{end_date}"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    reference_path = (
        report_dir
        / "downloaded_reference.parquet"
    )

    temporary_path = reference_path.with_suffix(
        ".tmp.parquet"
    )

    reference.to_parquet(
        temporary_path,
        index=False,
        compression="zstd",
    )

    pd.testing.assert_frame_equal(
        reference,
        pd.read_parquet(temporary_path),
        check_dtype=False,
        check_exact=True,
    )

    temporary_path.replace(
        reference_path
    )

    save_csv(
        anchor_comparison,
        report_dir / "anchor_comparison.csv",
    )

    save_csv(
        compared,
        report_dir / "cross_source_comparison.csv",
    )

    save_csv(
        summary,
        report_dir / "new_session_summary.csv",
    )

    save_csv(
        review,
        report_dir / "review_required.csv",
    )

    report = {
        "generated_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "anchor_date": anchor_date,
        "end_date": end_date,
        "reference_provider": "yahoo_finance",
        "single_session_retry_count": len(retry_events),
        "single_session_retries": retry_events,
        "reference_records": len(reference),
        "anchor_records": len(anchor_comparison),
        "anchor_compatible": anchor_compatible,
        "new_session_records": len(new_comparisons),
        "new_session_reference_checks_passed": int(
            new_comparisons[
                "reference_checks_passed"
            ].sum()
        ),
        "all_new_session_reference_checks_passed": (
            reference_passed
        ),
        "reported_corporate_actions": len(actions),
        "review_required_records": len(review),
        "authoritative_corporate_action_verification": False,
        "official_nse_reference_verified": False,
        "production_ingestion_approved": False,
        "consolidated_dataset_updated": False,
        "original_sources_unchanged": True,
        "reference_parquet_sha256": (
            file_sha256(reference_path)
        ),
        "source_hashes": {
            str(path.relative_to(PROJECT_ROOT)): digest
            for path, digest in original_hashes.items()
        },
    }

    save_json(
        report,
        report_dir / "reference_validation_manifest.json",
    )

    heading("FINAL SUMMARY")

    print(f"Reference observations: {len(reference)}")

    print(
        f"Existing anchor compatible: {anchor_compatible}"
    )

    print(
        f"New session observations: {len(new_comparisons)}"
    )

    print(
        "New session reference checks passed: "
        f"{report['new_session_reference_checks_passed']}"
        f"/{len(new_comparisons)}"
    )

    print(
        "Yahoo-reported corporate actions: "
        f"{len(actions)}"
    )

    print(
        "Records requiring review: "
        f"{len(review)}"
    )

    print("Official NSE reference verification: PENDING")

    print("Production ingestion approval: NOT GRANTED")

    print("Original consolidated dataset: UNCHANGED")

    print("Original model datasets: NOT REGENERATED")

    print(f"Validation output: {report_dir}")

    if anchor_compatible and reference_passed:

        print(
            "\nNEW SESSION REFERENCE VALIDATION: PASSED"
        )

    else:

        print(
            "\nNEW SESSION REFERENCE VALIDATION: REVIEW REQUIRED"
        )


if __name__ == "__main__":
    main()
