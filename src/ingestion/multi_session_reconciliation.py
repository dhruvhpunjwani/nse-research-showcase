from __future__ import annotations

import argparse
import hashlib
import json

from pathlib import Path

import pandas as pd

from src.ingestion.source_reconciliation import (
    load_configured_mapping,
    locate_source_files,
    load_intraday_sources,
    aggregate_daily_candles,
    load_reference_market_data,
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

UNIVERSE_DIR = (
    PROCESSED_DIR
    / "universe"
)

OUTPUT_DIR = (
    UNIVERSE_DIR
    / "multi_session_reconciliation"
)

EQUITY_MAPPING_PATH = (
    UNIVERSE_DIR
    / "configured_equity_mapping.csv"
)

INDEX_MAPPING_PATH = (
    UNIVERSE_DIR
    / "required_index_mapping.csv"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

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
# Trading session schedule
# ============================================================

def build_session_schedule(start_date, end_date):

    require(
        pd.Timestamp(start_date)
        <= pd.Timestamp(end_date),
        "Invalid reconciliation date range.",
    )

    sessions = get_trading_sessions(
        start_date,
        end_date,
    )

    dates = sorted(
        {
            pd.Timestamp(session).strftime(
                "%Y-%m-%d"
            )
            for session in sessions
        }
    )

    require(
        bool(dates),
        "No trading sessions in requested range.",
    )

    print(f"Trading sessions: {len(dates)}")

    print(f"First trading session: {dates[0]}")

    print(f"Last trading session: {dates[-1]}")

    return dates


# ============================================================
# Source preflight
# ============================================================

def preflight_sources(sessions):

    source_schedule = {}

    protected_hashes = {}

    for trading_date in sessions:

        files = locate_source_files(
            trading_date
        )

        source_schedule[trading_date] = (
            files
        )

        for path in files:

            protected_hashes[path] = (
                file_sha256(path)
            )

    print(
        "Required source files verified: "
        f"{len(protected_hashes)}"
    )

    print("Complete source schedule: PASSED")

    return source_schedule, protected_hashes


# ============================================================
# Existing market data coverage
# ============================================================

def load_reference_coverage(mapping):

    market = pd.read_parquet(
        MARKET_DATA_PATH
    )

    market["trading_date"] = pd.to_datetime(
        market["trading_date"]
    ).dt.strftime("%Y-%m-%d")

    require(
        not market.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate consolidated market records.",
    )

    required_symbols = set(
        mapping["canonical_symbol"]
    )

    market = market[
        market["ticker"].isin(
            required_symbols
        )
    ].copy()

    coverage = (
        market.groupby("trading_date")["ticker"]
        .agg(set)
        .to_dict()
    )

    latest_reference_date = (
        market["trading_date"].max()
    )

    print(
        "Latest consolidated market date: "
        f"{latest_reference_date}"
    )

    return (
        coverage,
        required_symbols,
        latest_reference_date,
    )


# ============================================================
# Session reconciliation
# ============================================================

def reconcile_session(
    trading_date,
    sources,
    mapping,
    reference_coverage,
    required_symbols,
    latest_reference_date,
):

    heading(
        f"SESSION RECONCILIATION: {trading_date}"
    )

    intraday = load_intraday_sources(
        sources,
        mapping,
        trading_date,
    )

    daily = aggregate_daily_candles(
        intraday
    )

    require(
        len(daily) == len(mapping),
        "Unexpected daily candle count.",
    )

    require(
        daily["trading_date"].eq(
            trading_date
        ).all(),
        "Daily candle date mismatch.",
    )

    available_reference = (
        reference_coverage.get(
            trading_date,
            set(),
        )
    )

    summary = {
        "trading_date": trading_date,
        "intraday_records": len(intraday),
        "daily_records": len(daily),
        "reference_records": len(
            available_reference
        ),
        "price_matches": 0,
        "price_review_records": 0,
        "volume_matches": 0,
        "volume_review_records": 0,
        "max_price_difference_bps": None,
        "production_approved_records": 0,
    }

    daily["source"] = "global_datafeeds"

    daily["production_ingestion_approved"] = False

    daily["price_basis_verified"] = False

    daily["session_completeness_verified"] = False

    daily["volume_semantics_verified"] = False

    # --------------------------------------------------------
    # Fully overlapping historical session
    # --------------------------------------------------------

    if required_symbols.issubset(
        available_reference
    ):

        reference = load_reference_market_data(
            trading_date,
            mapping,
        )

        compared = compare_sources(
            daily,
            reference,
        )

        compared["reference_comparison_available"] = True

        price_matches = compared[
            "price_correspondence"
        ].eq(
            "within_price_tolerance"
        )

        equities = compared[
            compared["instrument_group"]
            .eq("security")
        ]

        volume_matches = (
            equities["volume_sum_ratio"]
            .sub(1.0)
            .abs()
            .le(VOLUME_TOLERANCE)
        )

        summary["price_matches"] = int(
            price_matches.sum()
        )

        summary["price_review_records"] = int(
            (~price_matches).sum()
        )

        summary["volume_matches"] = int(
            volume_matches.sum()
        )

        summary["volume_review_records"] = int(
            (~volume_matches).sum()
        )

        summary["max_price_difference_bps"] = float(
            compared[
                "maximum_price_difference_bps"
            ].max()
        )

        summary["session_status"] = (
            "historical_reference_compared"
        )

        daily["candidate_status"] = (
            "historical_reference_compared"
        )

        print(
            "Price correspondence: "
            f"{summary['price_matches']}/{len(compared)}"
        )

        print(
            "Equity volume correspondence: "
            f"{summary['volume_matches']}/{len(equities)}"
        )

        print(
            "Maximum price difference (bps): "
            f"{summary['max_price_difference_bps']:.6f}"
        )

        return daily, compared, summary

    # --------------------------------------------------------
    # New session beyond consolidated history
    # --------------------------------------------------------

    if (
        not available_reference
        and trading_date > latest_reference_date
    ):

        daily["candidate_status"] = (
            "new_session_pending_reference_validation"
        )

        summary["session_status"] = (
            "new_session_pending_reference_validation"
        )

        print("New market session detected.")

        print(
            "Independent reference comparison: PENDING"
        )

        print("Production approval: NOT GRANTED")

        return daily, None, summary

    # --------------------------------------------------------
    # Missing reference coverage
    # --------------------------------------------------------

    daily["candidate_status"] = (
        "incomplete_historical_reference"
    )

    summary["session_status"] = (
        "incomplete_historical_reference"
    )

    print(
        "Missing reference instruments: "
        f"{sorted(required_symbols - available_reference)}"
    )

    print("Production approval: BLOCKED")

    return daily, None, summary


# ============================================================
# Final output validation
# ============================================================

def validate_outputs(
    daily,
    comparisons,
    session_summary,
    sessions,
    mapping,
):

    require(
        len(session_summary) == len(sessions),
        "Session summary count mismatch.",
    )

    require(
        len(daily) == len(sessions) * len(mapping),
        "Unexpected total daily candle count.",
    )

    require(
        not daily.duplicated(
            ["canonical_symbol", "trading_date"]
        ).any(),
        "Duplicate daily candidate observations.",
    )

    require(
        set(daily["trading_date"]) == set(sessions),
        "Daily candidate session coverage mismatch.",
    )

    require(
        not daily[
            "production_ingestion_approved"
        ].any(),
        "Unverified candidate approved.",
    )

    if not comparisons.empty:

        require(
            not comparisons.duplicated(
                [
                    "canonical_symbol",
                    "trading_date",
                ]
            ).any(),
            "Duplicate historical comparisons.",
        )

    print("Complete session schedule: PASSED")

    print("Instrument coverage: PASSED")

    print("Daily key uniqueness: PASSED")

    print("Production approval restrictions: PASSED")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Reconcile Global Datafeeds daily candles "
            "across multiple trading sessions."
        )
    )

    parser.add_argument(
        "--start-date",
        required=True,
    )

    parser.add_argument(
        "--end-date",
        required=True,
    )

    args = parser.parse_args()

    heading("MULTI-SESSION CROSS-SOURCE RECONCILIATION")

    heading("SESSION SCHEDULE")

    sessions = build_session_schedule(
        args.start_date,
        args.end_date,
    )

    heading("CONFIGURED SYMBOL MAPPING")

    mapping = load_configured_mapping()

    heading("SOURCE FILE PREFLIGHT")

    source_schedule, protected_hashes = (
        preflight_sources(sessions)
    )

    for path in [
        MARKET_DATA_PATH,
        EQUITY_MAPPING_PATH,
        INDEX_MAPPING_PATH,
    ]:

        protected_hashes[path] = (
            file_sha256(path)
        )

    heading("REFERENCE MARKET COVERAGE")

    (
        reference_coverage,
        required_symbols,
        latest_reference_date,
    ) = load_reference_coverage(
        mapping
    )

    daily_frames = []

    comparison_frames = []

    summary_records = []

    for trading_date in sessions:

        daily, compared, summary = (
            reconcile_session(
                trading_date,
                source_schedule[trading_date],
                mapping,
                reference_coverage,
                required_symbols,
                latest_reference_date,
            )
        )

        daily_frames.append(daily)

        if compared is not None:

            comparison_frames.append(
                compared
            )

        summary_records.append(
            summary
        )

    daily = pd.concat(
        daily_frames,
        ignore_index=True,
    )

    comparisons = (
        pd.concat(
            comparison_frames,
            ignore_index=True,
        )
        if comparison_frames
        else pd.DataFrame()
    )

    session_summary = pd.DataFrame(
        summary_records
    )

    heading("MULTI-SESSION OUTPUT VALIDATION")

    validate_outputs(
        daily,
        comparisons,
        session_summary,
        sessions,
        mapping,
    )

    historical = session_summary[
        session_summary["session_status"].eq(
            "historical_reference_compared"
        )
    ]

    new_sessions = session_summary[
        session_summary["session_status"].eq(
            "new_session_pending_reference_validation"
        )
    ]

    new_candidates = daily[
        daily["candidate_status"].eq(
            "new_session_pending_reference_validation"
        )
    ].copy()

    historical_review = (
        comparisons[
            comparisons["price_correspondence"].ne(
                "within_price_tolerance"
            )
            | (
                comparisons["instrument_group"].eq(
                    "security"
                )
                & ~comparisons["volume_sum_ratio"]
                .sub(1.0)
                .abs()
                .le(VOLUME_TOLERANCE)
            )
        ].copy()
        if not comparisons.empty
        else pd.DataFrame()
    )

    heading("SESSION RECONCILIATION SUMMARY")

    print(
        session_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    if not comparisons.empty:

        heading("HISTORICAL PRICE CORRESPONDENCE")

        print(
            comparisons["price_correspondence"]
            .value_counts()
            .to_string()
        )

        heading("PER-INSTRUMENT CORRESPONDENCE")

        instrument_summary = (
            comparisons.groupby(
                [
                    "canonical_symbol",
                    "instrument_group",
                ],
                as_index=False,
            )
            .agg(
                sessions=(
                    "trading_date",
                    "nunique",
                ),
                max_price_difference_bps=(
                    "maximum_price_difference_bps",
                    "max",
                ),
                mean_price_difference_bps=(
                    "maximum_price_difference_bps",
                    "mean",
                ),
                mean_volume_sum_ratio=(
                    "volume_sum_ratio",
                    "mean",
                ),
            )
        )

        print(
            instrument_summary.to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

    if not historical_review.empty:

        heading("HISTORICAL ANOMALIES REQUIRING REVIEW")

        print(
            historical_review[
                [
                    "trading_date",
                    "canonical_symbol",
                    "maximum_price_difference_bps",
                    "price_correspondence",
                    "volume_sum_ratio",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

    heading("NEW MARKET SESSION CANDIDATES")

    if new_candidates.empty:

        print("No new market sessions detected.")

    else:

        print(
            new_candidates[
                [
                    "trading_date",
                    "canonical_symbol",
                    "provider_open",
                    "provider_high",
                    "provider_low",
                    "provider_close",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

    heading("ORIGINAL SOURCE INTEGRITY")

    for path, expected_hash in (
        protected_hashes.items()
    ):

        require(
            file_sha256(path) == expected_hash,
            f"Protected source modified: {path}",
        )

    print("Original raw market data: UNCHANGED")

    print("Original consolidated dataset: UNCHANGED")

    print("Original symbol mappings: UNCHANGED")

    heading("SAVING RECONCILIATION RESULTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_csv(
        daily,
        OUTPUT_DIR / "all_daily_candidates.csv",
    )

    save_csv(
        comparisons,
        OUTPUT_DIR / "historical_comparisons.csv",
    )

    save_csv(
        session_summary,
        OUTPUT_DIR / "session_summary.csv",
    )

    save_csv(
        historical_review,
        OUTPUT_DIR / "historical_review_required.csv",
    )

    save_csv(
        new_candidates,
        OUTPUT_DIR / "new_session_candidates.csv",
    )

    report = {
        "generated_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "start_date": sessions[0],
        "end_date": sessions[-1],
        "trading_sessions": len(sessions),
        "configured_instruments": len(mapping),
        "total_daily_candidates": len(daily),
        "historical_sessions_compared": len(historical),
        "historical_comparison_records": len(comparisons),
        "historical_price_matches": int(
            historical["price_matches"].sum()
        ),
        "historical_volume_matches": int(
            historical["volume_matches"].sum()
        ),
        "historical_review_records": len(
            historical_review
        ),
        "new_sessions_detected": len(new_sessions),
        "new_session_records": len(new_candidates),
        "new_session_dates": (
            new_sessions["trading_date"]
            .tolist()
        ),
        "latest_consolidated_market_date": (
            latest_reference_date
        ),
        "price_basis_verified": False,
        "corporate_actions_verified": False,
        "production_ingestion_approved": False,
        "consolidated_dataset_updated": False,
        "original_sources_unchanged": True,
        "source_hashes": {
            str(path.relative_to(PROJECT_ROOT)): digest
            for path, digest in protected_hashes.items()
        },
    }

    save_json(
        report,
        OUTPUT_DIR / "reconciliation_manifest.json",
    )

    heading("FINAL SUMMARY")

    print(f"Trading sessions: {len(sessions)}")

    print(f"Configured instruments: {len(mapping)}")

    print(f"Daily candidates: {len(daily)}")

    print(
        "Historical sessions compared: "
        f"{len(historical)}"
    )

    print(
        "Historical comparison records: "
        f"{len(comparisons)}"
    )

    print(
        "Historical price matches: "
        f"{report['historical_price_matches']}"
    )

    print(
        "Historical volume matches: "
        f"{report['historical_volume_matches']}"
    )

    print(
        "Historical records requiring review: "
        f"{len(historical_review)}"
    )

    print(
        "New market sessions: "
        f"{len(new_sessions)}"
    )

    print(
        "New daily candidates: "
        f"{len(new_candidates)}"
    )

    print("Production ingestion approval: NOT GRANTED")

    print("Consolidated dataset updated: NO")

    print("Original sources: UNCHANGED")

    print(
        "\nMULTI-SESSION RECONCILIATION: PASSED"
    )


if __name__ == "__main__":
    main()