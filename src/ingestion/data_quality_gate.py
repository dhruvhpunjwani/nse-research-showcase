from __future__ import annotations

import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.incremental_ingestion import (
    build_batch_identity,
    verify_existing_batch,
    file_sha256,
    STAGING_DIR,
)

from src.ingestion.source_reconciliation import (
    load_configured_mapping,
    locate_source_files,
    load_reference_market_data,
    compare_sources,
)

from src.trading_calendar import is_trading_session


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

OUTPUT_DIR = (
    PROCESSED_DIR
    / "data_quality"
    / "global_datafeeds"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

LARGE_RETURN_THRESHOLD = 0.20

VOLUME_MATCH_TOLERANCE = 0.01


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
# Staged batch loading
# ============================================================

def load_staged_batch(trading_date):

    mapping = load_configured_mapping()

    sources = locate_source_files(
        trading_date
    )

    batch_id, identity = build_batch_identity(
        trading_date,
        sources,
        mapping,
    )

    batch_dir = (
        STAGING_DIR
        / trading_date
        / batch_id
    )

    require(
        batch_dir.is_dir(),
        "Required staged ingestion batch does not exist.",
    )

    manifest = verify_existing_batch(
        batch_dir,
        batch_id,
        identity,
        mapping,
    )

    parquet_path = (
        batch_dir
        / "daily_candidates.parquet"
    )

    daily = pd.read_parquet(
        parquet_path
    )

    print(f"Staged batch: {batch_id}")
    print(f"Staged records: {len(daily)}")
    print("Staged batch integrity: PASSED")

    return (
        daily,
        mapping,
        batch_id,
        manifest,
        parquet_path,
        sources,
    )


# ============================================================
# Structural quality checks
# ============================================================

def validate_structure(daily):

    prices = daily[
        [
            f"provider_{target}"
            for target in PRICE_NAMES
        ]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(prices).all(),
        "Non-finite candidate prices.",
    )

    require(
        (prices > 0).all(),
        "Nonpositive candidate prices.",
    )

    volumes = daily[
        "provider_volume_sum"
    ].to_numpy(dtype=float)

    require(
        np.isfinite(volumes).all(),
        "Non-finite candidate volumes.",
    )

    require(
        (volumes >= 0).all(),
        "Negative candidate volumes.",
    )

    require(
        pd.to_datetime(
            daily["first_timestamp"],
            utc=True,
        ).le(
            pd.to_datetime(
                daily["last_timestamp"],
                utc=True,
            )
        ).all(),
        "Invalid intraday timestamp ordering.",
    )

    require(
        daily["intraday_records"].gt(0).all(),
        "Empty intraday aggregation.",
    )

    print("Finite price validation: PASSED")
    print("Volume structural validation: PASSED")
    print("Intraday timestamp ordering: PASSED")
    print("Intraday record availability: PASSED")


# ============================================================
# Historical market context
# ============================================================

def load_market_context():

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
        "Duplicate historical market records.",
    )

    return market


def get_previous_observations(
    market,
    trading_date,
):

    previous = market[
        market["trading_date"].lt(trading_date)
    ].copy()

    previous = (
        previous.sort_values(
            ["ticker", "trading_date"]
        )
        .groupby(
            "ticker",
            as_index=False,
        )
        .tail(1)
    )

    previous = previous[
        [
            "ticker",
            "trading_date",
            "close",
        ]
    ].rename(
        columns={
            "ticker": "canonical_symbol",
            "trading_date": "previous_market_date",
            "close": "previous_reference_close",
        }
    )

    return previous


# ============================================================
# Large price movement screening
# ============================================================

def flag_large_price_movements(frame):

    frame = frame.copy()

    valid_previous = (
        frame["previous_reference_close"].notna()
        & np.isfinite(
            frame["previous_reference_close"]
        )
        & frame["previous_reference_close"].gt(0)
    )

    frame["unadjusted_close_return"] = np.nan

    frame.loc[
        valid_previous,
        "unadjusted_close_return",
    ] = (
        frame.loc[
            valid_previous,
            "provider_close",
        ]
        / frame.loc[
            valid_previous,
            "previous_reference_close",
        ]
        - 1.0
    )

    frame["large_return_flag"] = (
        frame["unadjusted_close_return"]
        .abs()
        .ge(LARGE_RETURN_THRESHOLD)
    )

    frame["previous_reference_available"] = (
        valid_previous
    )

    return frame


# ============================================================
# Corporate action metadata
# ============================================================

def assess_corporate_action_metadata(
    frame,
    market,
    trading_date,
):

    frame = frame.copy()

    action_columns = [
        "dividends",
        "stock_splits",
    ]

    available_columns = [
        column
        for column in action_columns
        if column in market.columns
    ]

    frame["corporate_action_metadata_available"] = False

    frame["recorded_corporate_action"] = False

    if not available_columns:

        print(
            "Corporate action metadata: NOT AVAILABLE"
        )

        return frame

    columns = [
        "ticker",
        "trading_date",
        *available_columns,
    ]

    actions = market.loc[
        market["trading_date"].eq(trading_date),
        columns,
    ].copy()

    actions = actions.rename(
        columns={
            "ticker": "canonical_symbol",
            **{
                column: f"reference_{column}"
                for column in available_columns
            },
        }
    )

    action_fields = [
        f"reference_{column}"
        for column in available_columns
    ]

    frame = frame.merge(
        actions,
        on=[
            "canonical_symbol",
            "trading_date",
        ],
        how="left",
        validate="one_to_one",
    )

    if set(available_columns) == set(action_columns):

        frame["corporate_action_metadata_available"] = (
            frame[action_fields]
            .notna()
            .all(axis=1)
        )

    frame["recorded_corporate_action"] = (
        frame[action_fields]
        .fillna(0)
        .ne(0)
        .any(axis=1)
    )

    print(
        "Available corporate action fields: "
        f"{available_columns}"
    )

    return frame


# ============================================================
# Historical price reconciliation
# ============================================================

def reconcile_reference(
    daily,
    mapping,
    market,
    trading_date,
):

    available = set(
        market.loc[
            market["trading_date"].eq(trading_date),
            "ticker",
        ]
    )

    required = set(
        mapping["canonical_symbol"]
    )

    if not required.issubset(available):

        output = daily.copy()

        output["price_correspondence"] = (
            "reference_market_coverage_incomplete"
        )

        output["reference_comparison_available"] = False

        output["volume_sum_ratio"] = np.nan

        print(
            "Reference comparison: BLOCKED"
        )

        print(
            "Missing reference instruments: "
            f"{sorted(required - available)}"
        )

        return output, False

    reference = load_reference_market_data(
        trading_date,
        mapping,
    )

    output = compare_sources(
        daily,
        reference,
    )

    output["reference_comparison_available"] = True

    return output, True


# ============================================================
# Volume diagnostic
# ============================================================

def assess_volume_correspondence(frame):

    frame = frame.copy()

    is_security = frame[
        "instrument_group"
    ].eq("security")

    available = (
        frame["volume_sum_ratio"].notna()
        & np.isfinite(frame["volume_sum_ratio"])
    )

    within_tolerance = (
        frame["volume_sum_ratio"]
        .sub(1.0)
        .abs()
        .le(VOLUME_MATCH_TOLERANCE)
    )

    frame["volume_correspondence"] = np.select(
        [
            ~is_security,
            ~available,
            within_tolerance,
        ],
        [
            "not_applicable_to_index",
            "reference_volume_unavailable",
            "within_volume_tolerance",
        ],
        default="volume_difference_requires_review",
    )

    return frame


# ============================================================
# Quality gate decisions
# ============================================================

def apply_quality_gate(frame):

    frame = frame.copy()

    frame["quality_status"] = np.select(
        [
            frame["recorded_corporate_action"],

            ~frame["previous_reference_available"],

            frame["large_return_flag"],

            ~frame["reference_comparison_available"],

            frame["price_correspondence"].ne(
                "within_price_tolerance"
            ),

            (
                frame["instrument_group"].eq("security")
                & frame["volume_correspondence"].ne(
                    "within_volume_tolerance"
                )
            ),
        ],
        [
            "corporate_action_review_required",
            "previous_reference_missing",
            "large_price_movement_review_required",
            "reference_comparison_unavailable",
            "price_reconciliation_review_required",
            "volume_reconciliation_review_required",
        ],
        default="historical_correspondence_passed",
    )

    frame["corporate_action_verified"] = False

    frame["instrument_identity_verified"] = False

    frame["session_completeness_verified"] = False

    frame["volume_semantics_verified"] = False

    frame["price_basis_verified"] = False

    frame["promotion_approved"] = False

    frame["promotion_status"] = (
        "blocked_pending_production_validation"
    )

    require(
        not frame["promotion_approved"].any(),
        "Unverified candidate approved for promotion.",
    )

    return frame


# ============================================================
# Quality self-tests
# ============================================================

def run_self_tests():

    synthetic = pd.DataFrame(
        {
            "canonical_symbol": [
                "NORMAL",
                "LARGE_MOVE",
                "NO_REFERENCE",
                "ACTION",
            ],
            "instrument_group": [
                "security",
            ] * 4,
            "provider_close": [
                102.0,
                50.0,
                100.0,
                50.0,
            ],
            "previous_reference_close": [
                100.0,
                100.0,
                np.nan,
                100.0,
            ],
            "recorded_corporate_action": [
                False,
                False,
                False,
                True,
            ],
            "reference_comparison_available": [
                True,
                True,
                False,
                True,
            ],
            "price_correspondence": [
                "within_price_tolerance",
                "within_price_tolerance",
                "reference_market_coverage_incomplete",
                "within_price_tolerance",
            ],
            "volume_sum_ratio": [
                1.0,
                1.0,
                np.nan,
                1.0,
            ],
        }
    )

    synthetic = flag_large_price_movements(
        synthetic
    )

    synthetic = assess_volume_correspondence(
        synthetic
    )

    result = apply_quality_gate(synthetic)

    statuses = (
        result.set_index(
            "canonical_symbol"
        )["quality_status"]
        .to_dict()
    )

    require(
        statuses["NORMAL"]
        == "historical_correspondence_passed",
        "Normal historical comparison test failed.",
    )

    require(
        statuses["LARGE_MOVE"]
        == "large_price_movement_review_required",
        "Large price movement protection failed.",
    )

    require(
        statuses["NO_REFERENCE"]
        == "previous_reference_missing",
        "Missing reference protection failed.",
    )

    require(
        statuses["ACTION"]
        == "corporate_action_review_required",
        "Corporate action protection failed.",
    )

    require(
        not result["promotion_approved"].any(),
        "Automatic promotion protection failed.",
    )

    mismatch = synthetic.iloc[[0]].copy()

    mismatch["price_correspondence"] = (
        "price_difference_requires_review"
    )

    require(
        apply_quality_gate(mismatch)[
            "quality_status"
        ].iloc[0]
        == "price_reconciliation_review_required",
        "Price mismatch protection failed.",
    )

    volume_mismatch = synthetic.iloc[[0]].copy()

    volume_mismatch["volume_correspondence"] = (
        "volume_difference_requires_review"
    )

    require(
        apply_quality_gate(volume_mismatch)[
            "quality_status"
        ].iloc[0]
        == "volume_reconciliation_review_required",
        "Volume mismatch protection failed.",
    )

    print("Normal historical correspondence: PASSED")
    print("Large price movement screening: PASSED")
    print("Missing reference protection: PASSED")
    print("Corporate action review protection: PASSED")
    print("Price mismatch protection: PASSED")
    print("Volume mismatch protection: PASSED")
    print("Automatic promotion prevention: PASSED")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Assess staged market data quality "
            "without promoting it to production."
        )
    )

    parser.add_argument(
        "--trading-date",
        required=True,
    )

    args = parser.parse_args()

    trading_date = pd.Timestamp(
        args.trading_date
    ).strftime("%Y-%m-%d")

    require(
        is_trading_session(
            pd.Timestamp(trading_date)
        ),
        "Requested date is not a trading session.",
    )

    heading("MARKET DATA QUALITY GATE")

    print(f"Trading session: {trading_date}")

    heading("QUALITY GATE SELF-TESTS")

    run_self_tests()

    heading("STAGED BATCH INTEGRITY")

    (
        daily,
        mapping,
        batch_id,
        ingestion_manifest,
        parquet_path,
        sources,
    ) = load_staged_batch(
        trading_date
    )

    protected_paths = [
        MARKET_DATA_PATH,
        parquet_path,
        parquet_path.parent / "ingestion_manifest.json",
        *sources,
    ]

    original_hashes = {
        path: file_sha256(path)
        for path in protected_paths
    }

    heading("STRUCTURAL QUALITY VALIDATION")

    validate_structure(daily)

    heading("REFERENCE MARKET RECONCILIATION")

    market = load_market_context()

    compared, reference_available = (
        reconcile_reference(
            daily,
            mapping,
            market,
            trading_date,
        )
    )

    heading("CORPORATE ACTION AND PRICE MOVEMENT SCREENING")

    previous = get_previous_observations(
        market,
        trading_date,
    )

    compared = compared.merge(
        previous,
        on="canonical_symbol",
        how="left",
        validate="one_to_one",
    )

    compared = flag_large_price_movements(
        compared
    )

    compared = assess_corporate_action_metadata(
        compared,
        market,
        trading_date,
    )

    compared = assess_volume_correspondence(
        compared
    )

    quality = apply_quality_gate(
        compared
    )

    require(
        len(quality) == len(daily),
        "Quality gate changed candidate count.",
    )

    heading("QUALITY ASSESSMENT RESULTS")

    display_columns = [
        "canonical_symbol",
        "provider_close",
        "previous_reference_close",
        "unadjusted_close_return",
        "large_return_flag",
        "recorded_corporate_action",
        "quality_status",
    ]

    print(
        quality[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    optional_reference_fields = [
        column
        for column in [
            "reference_source",
            "reference_price_basis",
        ]
        if column in quality.columns
    ]

    if optional_reference_fields:

        heading("REFERENCE DATA PROVENANCE")

        print(
            quality[
                [
                    "canonical_symbol",
                    *optional_reference_fields,
                ]
            ].to_string(index=False)
        )

    heading("QUALITY STATUS SUMMARY")

    counts = (
        quality["quality_status"]
        .value_counts()
    )

    print(counts.to_string())

    heading("ORIGINAL SOURCE INTEGRITY")

    for path, original_hash in original_hashes.items():

        require(
            file_sha256(path) == original_hash,
            f"Protected source modified: {path}",
        )

    print("Original sources: UNCHANGED")
    print("Original staged candidates: UNCHANGED")
    print("Original consolidated dataset: UNCHANGED")

    heading("SAVING QUALITY ASSESSMENT")

    report_dir = (
        OUTPUT_DIR
        / trading_date
        / batch_id
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "generated_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "batch_id": batch_id,
        "trading_date": trading_date,
        "assessed_records": len(quality),
        "reference_comparison_available": (
            reference_available
        ),
        "quality_status_counts": {
            str(key): int(value)
            for key, value in counts.items()
        },
        "large_return_threshold": (
            LARGE_RETURN_THRESHOLD
        ),
        "volume_match_tolerance": (
            VOLUME_MATCH_TOLERANCE
        ),
        "large_return_flags": int(
            quality["large_return_flag"].sum()
        ),
        "recorded_corporate_actions": int(
            quality["recorded_corporate_action"].sum()
        ),
        "corporate_action_metadata_available": int(
            quality[
                "corporate_action_metadata_available"
            ].sum()
        ),
        "corporate_action_verified": False,
        "price_basis_verified": False,
        "session_completeness_verified": False,
        "volume_semantics_verified": False,
        "instrument_identity_verified": False,
        "promotion_approved_records": 0,
        "promotion_status": "BLOCKED",
        "consolidated_dataset_updated": False,
        "live_forecasting_enabled": False,
        "source_batch_sha256": (
            ingestion_manifest[
                "daily_candidates_sha256"
            ]
        ),
        "original_sources_unchanged": True,
    }

    save_csv(
        quality,
        report_dir / "quality_assessment.csv",
    )

    save_json(
        report,
        report_dir / "quality_manifest.json",
    )

    print("quality_assessment.csv: saved")
    print("quality_manifest.json: saved")

    heading("FINAL SUMMARY")

    print(f"Assessed instruments: {len(quality)}")

    print(
        "Historical correspondence passed: "
        f"{counts.get('historical_correspondence_passed', 0)}"
    )

    print(
        "Large price movement flags: "
        f"{quality['large_return_flag'].sum()}"
    )

    print(
        "Recorded corporate actions: "
        f"{quality['recorded_corporate_action'].sum()}"
    )

    print("Corporate action verification: PENDING")
    print("Price basis verification: PENDING")
    print("Session completeness verification: PENDING")
    print("Production promotion: BLOCKED")
    print("Consolidated dataset updated: NO")
    print("Original sources: UNCHANGED")

    print(
        "\nMARKET DATA QUALITY GATE EXECUTION: PASSED"
    )


if __name__ == "__main__":
    main()