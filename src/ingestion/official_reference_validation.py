from __future__ import annotations

import argparse
import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.historical_data import load_universe

from src.ingestion.nse_bhavcopy import get_equity_prices

from src.ingestion.nse_indices import get_index_prices

from src.ingestion.source_reconciliation import compare_sources

from src.ingestion.new_session_reference import (
    build_reference_schedule,
    load_daily_candidates,
    normalize_dates,
    load_original_market,
    compare_reference_sources,
)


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

REFERENCE_DIR = (
    PROCESSED_DIR
    / "reference_validation"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

PRICE_TOLERANCE_BPS = 5.0

VOLUME_TOLERANCE = 0.01

# Raw correspondence and policy-resolved eligibility are distinct.
AUTHORITY_VOLUME_POLICY = "nse_gfd_exact_volume_v1"
AUTHORITY_EVIDENCE_COLUMNS = [
    "canonical_symbol", "trading_date", "provider_volume_sum",
    "yahoo_volume", "reference_volume", "accepted_volume_source",
    "volume_resolution_status",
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


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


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


def save_csv(frame, path):

    temporary_path = path.with_suffix(".tmp.csv")

    frame.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)


# ============================================================
# Existing Yahoo Finance reference
# ============================================================

def load_yahoo_reference(
    anchor_date,
    end_date,
    session_dates,
    instruments,
):

    directory = (
        REFERENCE_DIR
        / "yahoo_finance"
        / f"{anchor_date}_to_{end_date}"
    )

    manifest_path = (
        directory
        / "reference_validation_manifest.json"
    )

    reference_path = (
        directory
        / "downloaded_reference.parquet"
    )

    manifest = load_json(
        manifest_path
    )

    require(
        manifest["anchor_compatible"] is True,
        "Yahoo reference anchor is incompatible.",
    )

    require(
        manifest["anchor_date"] == anchor_date
        and manifest["end_date"] == end_date,
        "Yahoo reference date boundary mismatch.",
    )
    require(
        manifest["original_sources_unchanged"] is True
        and manifest["consolidated_dataset_updated"] is False
        and manifest["production_ingestion_approved"] is False,
        "Yahoo reference preservation or approval restriction failed.",
    )
    require(
        manifest["reported_corporate_actions"] == 0,
        "Yahoo-reported corporate action requires review.",
    )
    # A failed raw comparison is evidence to investigate, not a waiver.
    # All failed rows are independently rechecked below against official NSE.

    require(
        file_sha256(reference_path)
        == manifest["reference_parquet_sha256"],
        "Yahoo reference dataset hash mismatch.",
    )

    for relative_path, expected_hash in (
        manifest["source_hashes"].items()
    ):

        source_path = (
            PROJECT_ROOT / relative_path
        )

        require(
            file_sha256(source_path)
            == expected_hash,
            f"Yahoo reference source changed: {source_path}",
        )

    reference = pd.read_parquet(
        reference_path
    )

    reference = normalize_dates(
        reference
    )

    require(
        not reference.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate Yahoo reference observations.",
    )

    required_keys = {
        (
            instrument["ticker"],
            trading_date,
        )
        for instrument in instruments
        for trading_date in session_dates
    }

    actual_keys = set(
        reference[
            [
                "ticker",
                "trading_date",
            ]
        ].itertuples(
            index=False,
            name=None,
        )
    )

    require(
        actual_keys == required_keys,
        "Yahoo reference coverage mismatch.",
    )

    print(
        f"Yahoo reference observations: {len(reference)}"
    )

    require(
        manifest["reference_records"] == len(reference),
        "Yahoo reference manifest count mismatch.",
    )
    print("Yahoo reference provenance: VERIFIED")
    print("Raw Yahoo comparison: " + (
        "PASSED" if manifest["all_new_session_reference_checks_passed"]
        else "REQUIRES INDEPENDENT NSE RESOLUTION"
    ))

    return (
        reference,
        manifest_path,
        reference_path,
    )


# ============================================================
# Official NSE source download
# ============================================================

def download_official_reference(
    session_dates,
    instruments,
):

    equity_symbols = sorted(
        [
            instrument["ticker"]
            for instrument in instruments
            if instrument["instrument_group"]
            == "security"
        ]
    )

    index_symbols = {
        instrument["ticker"]
        for instrument in instruments
        if instrument["instrument_group"]
        == "index"
    }

    frames = []

    for trading_date in session_dates:

        heading(
            f"OFFICIAL NSE SESSION: {trading_date}"
        )

        session = pd.Timestamp(
            trading_date
        ).date()

        equities = get_equity_prices(
            session,
            equity_symbols,
        )

        indices = get_index_prices(
            session
        )

        indices = indices[
            indices["ticker"].isin(
                index_symbols
            )
        ].copy()

        require(
            set(equities["ticker"])
            == set(equity_symbols),
            f"Incomplete NSE equity coverage: {trading_date}",
        )

        require(
            set(indices["ticker"])
            == index_symbols,
            f"Incomplete NSE index coverage: {trading_date}",
        )

        combined = pd.concat(
            [
                equities,
                indices,
            ],
            ignore_index=True,
        )

        combined = normalize_dates(
            combined
        )

        require(
            combined["trading_date"].eq(
                trading_date
            ).all(),
            "Official reference date mismatch.",
        )

        require(
            not combined.duplicated(
                ["ticker", "trading_date"]
            ).any(),
            "Duplicate official reference records.",
        )

        require(
            len(combined) == len(instruments),
            "Official instrument count mismatch.",
        )

        for column in PRICE_NAMES:

            combined[column] = pd.to_numeric(
                combined[column],
                errors="raise",
            )

        prices = combined[
            PRICE_NAMES
        ].to_numpy(dtype=float)

        require(
            np.isfinite(prices).all()
            and (prices > 0).all(),
            "Invalid official OHLC values.",
        )

        require(
            (
                combined["high"]
                >= combined[
                    ["open", "low", "close"]
                ].max(axis=1)
            ).all(),
            "Invalid official high prices.",
        )

        require(
            (
                combined["low"]
                <= combined[
                    ["open", "high", "close"]
                ].min(axis=1)
            ).all(),
            "Invalid official low prices.",
        )

        combined["volume"] = pd.to_numeric(
            combined["volume"],
            errors="raise",
        ).astype(float)

        equity_volume = combined.loc[
            combined["instrument_group"].eq(
                "security"
            ),
            "volume",
        ]

        require(
            np.isfinite(
                equity_volume.to_numpy(dtype=float)
            ).all()
            and equity_volume.gt(0).all(),
            "Invalid official equity volumes.",
        )

        frames.append(combined)

        print(f"NSE equities: {len(equities)}")

        print(f"NSE indices: {len(indices)}")

        print("Official source validation: PASSED")

    reference = pd.concat(
        frames,
        ignore_index=True,
    )

    require(
        len(reference)
        == len(session_dates) * len(instruments),
        "Official reference coverage mismatch.",
    )

    require(
        not reference.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate official reference observations.",
    )

    return reference.sort_values(
        ["trading_date", "ticker"]
    ).reset_index(drop=True)


# ============================================================
# Global Datafeeds and NSE reconciliation
# ============================================================

def compare_global_and_official(
    candidates,
    official,
):

    columns = [
        "ticker",
        "trading_date",
        *PRICE_NAMES,
        "volume",
        "source",
        "price_basis",
    ]

    renamed = official[columns].rename(
        columns={
            "ticker": "canonical_symbol",
            **{
                column: f"reference_{column}"
                for column in (
                    PRICE_NAMES
                    + [
                        "volume",
                        "source",
                        "price_basis",
                    ]
                )
            },
        }
    )

    compared = compare_sources(
        candidates,
        renamed,
    )

    compared["gfd_nse_price_match"] = (
        compared[
            "maximum_price_difference_bps"
        ].le(
            PRICE_TOLERANCE_BPS
        )
    )

    is_security = compared[
        "instrument_group"
    ].eq("security")

    compared["gfd_nse_volume_match"] = (
        ~is_security
        | compared["volume_sum_ratio"]
        .sub(1.0)
        .abs()
        .le(VOLUME_TOLERANCE)
    )

    compared["equity_volume_comparison_applicable"] = (
        is_security
    )

    return compared


# ============================================================
# Yahoo Finance and NSE reconciliation
# ============================================================

def compare_yahoo_and_official(
    compared,
    yahoo,
):

    yahoo_columns = [
        "ticker",
        "trading_date",
        *PRICE_NAMES,
        "volume",
        "adj_close",
        "dividends",
        "stock_splits",
    ]

    renamed = yahoo[yahoo_columns].rename(
        columns={
            "ticker": "canonical_symbol",
            **{
                column: f"yahoo_{column}"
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

    compared = compared.merge(
        renamed,
        on=[
            "canonical_symbol",
            "trading_date",
        ],
        how="inner",
        validate="one_to_one",
    )

    differences = []

    for target in PRICE_NAMES:

        column = (
            f"yahoo_nse_{target}_difference_bps"
        )

        compared[column] = (
            (
                compared[f"yahoo_{target}"]
                / compared[f"reference_{target}"]
            )
            - 1.0
        ) * 10000.0

        differences.append(
            column
        )

    compared["yahoo_nse_max_difference_bps"] = (
        compared[differences]
        .abs()
        .max(axis=1)
    )

    compared["yahoo_nse_price_match"] = (
        compared[
            "yahoo_nse_max_difference_bps"
        ].le(
            PRICE_TOLERANCE_BPS
        )
    )

    is_security = compared[
        "instrument_group"
    ].eq(
        "security"
    )

    compared["yahoo_nse_volume_ratio"] = np.nan

    compared.loc[
        is_security,
        "yahoo_nse_volume_ratio",
    ] = (
        compared.loc[
            is_security,
            "yahoo_volume",
        ]
        / compared.loc[
            is_security,
            "reference_volume",
        ]
    )

    compared["yahoo_nse_volume_match"] = (
        ~is_security
        | compared["yahoo_nse_volume_ratio"]
        .sub(1.0)
        .abs()
        .le(VOLUME_TOLERANCE)
    )

    return compared


# ============================================================
# Three-source validation
# ============================================================

def positive_integer_volume(values):
    numeric = pd.to_numeric(values, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(
        np.isfinite(numeric) & (numeric > 0) & (numeric == np.floor(numeric)),
        index=values.index,
    )


def apply_three_source_checks(compared, anchor_date):
    """Resolve only Yahoo volume differences where GFD and official NSE agree exactly.

    The raw three-source result is deliberately retained. A price mismatch,
    a corporate action, invalid equity volume, an anchor discrepancy, or
    GFD/NSE disagreement cannot be resolved by this policy.
    """
    compared = compared.copy()
    is_equity = compared["instrument_group"].eq("security")
    require(
        compared["instrument_group"].isin(["security", "index"]).all(),
        "Unexpected instrument group in authority comparison.",
    )
    compared["reported_corporate_action"] = (
        compared["yahoo_dividends"].ne(0)
        | compared["yahoo_stock_splits"].ne(0)
    )
    valid_equity_volume = (
        positive_integer_volume(compared["provider_volume_sum"])
        & positive_integer_volume(compared["reference_volume"])
        & positive_integer_volume(compared["yahoo_volume"])
    )
    valid_volume = ~is_equity | valid_equity_volume

    # Preserve the original raw check, including the original 1% tolerance.
    compared["three_source_checks_passed"] = (
        compared["gfd_nse_price_match"]
        & compared["gfd_nse_volume_match"]
        & compared["yahoo_nse_price_match"]
        & compared["yahoo_nse_volume_match"]
        & ~compared["reported_corporate_action"]
        & valid_volume
    )
    raw_pass = (
        compared["three_source_checks_passed"]
        & compared["raw_yahoo_reference_checks_passed"]
    )
    exact_gfd_nse_volume = (
        is_equity & valid_equity_volume
        & compared["provider_volume_sum"].eq(compared["reference_volume"])
    )
    all_prices = (
        compared["gfd_nse_price_match"]
        & compared["yahoo_nse_price_match"]
        & compared["raw_yahoo_price_match"]
    )
    yahoo_volume_disagreement = (
        ~compared["yahoo_nse_volume_match"]
        | ~compared["raw_yahoo_volume_match"]
    )
    resolved = (
        ~raw_pass & exact_gfd_nse_volume & all_prices
        & yahoo_volume_disagreement
        & ~compared["reported_corporate_action"]
        & compared["trading_date"].gt(str(anchor_date))
    )
    compared["gfd_nse_exact_equity_volume"] = exact_gfd_nse_volume
    compared["authority_volume_resolved"] = resolved
    compared["authority_checks_passed"] = raw_pass | resolved
    compared["volume_resolution_status"] = np.where(
        resolved, "yahoo_volume_replaced_by_exact_nse_gfd",
        np.where(raw_pass, "raw_checks_passed", "unresolved_review_required"),
    )
    compared["accepted_volume_source"] = np.where(
        resolved, "official_nse",
        np.where(raw_pass, "yahoo_finance", "unavailable"),
    )
    compared["accepted_volume"] = np.where(
        resolved, compared["reference_volume"],
        np.where(raw_pass, compared["yahoo_volume"], np.nan),
    )
    compared["authoritative_corporate_action_verified"] = False
    compared["production_ingestion_approved"] = False
    return compared


def build_authority_comparison(candidates, official, yahoo, anchor_date, yahoo_manifest):
    """Recompute raw and resolved decisions from all three validated source files."""
    raw = compare_reference_sources(candidates, yahoo)
    new = raw.loc[raw["trading_date"].gt(str(anchor_date))]
    passed = int(new["reference_checks_passed"].sum())
    require(len(new) == yahoo_manifest["new_session_records"],
            "Yahoo raw comparison count mismatch.")
    require(passed == yahoo_manifest["new_session_reference_checks_passed"]
            and len(new) - passed == yahoo_manifest["review_required_records"]
            and bool(new["reference_checks_passed"].all()) ==
                yahoo_manifest["all_new_session_reference_checks_passed"],
            "Yahoo raw comparison manifest does not match recomputed results.")
    raw = raw[[
        "canonical_symbol", "trading_date", "price_correspondence",
        "volume_match", "reference_checks_passed",
    ]].copy()
    raw["raw_yahoo_price_match"] = raw.pop("price_correspondence").eq("within_price_tolerance")
    raw = raw.rename(columns={
        "volume_match": "raw_yahoo_volume_match",
        "reference_checks_passed": "raw_yahoo_reference_checks_passed",
    })
    compared = compare_global_and_official(candidates, official)
    compared = compare_yahoo_and_official(compared, yahoo)
    compared = compared.merge(raw, on=["canonical_symbol", "trading_date"],
                              how="inner", validate="one_to_one")
    require(len(compared) == len(official) == len(yahoo) == len(candidates),
            "Three-source reconciliation lost observations.")
    return apply_three_source_checks(compared, anchor_date)


def authority_evidence(compared):
    return (compared.loc[compared["authority_volume_resolved"], AUTHORITY_EVIDENCE_COLUMNS]
            .sort_values(["trading_date", "canonical_symbol"]).reset_index(drop=True))


# ============================================================
# Main
# ============================================================

def run_authority_self_tests():
    base = {
        "instrument_group": "security", "trading_date": "2026-12-28",
        "provider_volume_sum": 1000, "reference_volume": 1000, "yahoo_volume": 1100,
        "gfd_nse_price_match": True, "gfd_nse_volume_match": True,
        "yahoo_nse_price_match": True, "yahoo_nse_volume_match": False,
        "raw_yahoo_price_match": True, "raw_yahoo_volume_match": False,
        "raw_yahoo_reference_checks_passed": False,
        "yahoo_dividends": 0.0, "yahoo_stock_splits": 0.0,
    }
    def decide(**changes):
        return apply_three_source_checks(
            pd.DataFrame([{**base, **changes}]), "2026-12-18"
        ).iloc[0]
    result = decide()
    require(bool(result["authority_volume_resolved"]) and
            bool(result["authority_checks_passed"]) and
            not bool(result["three_source_checks_passed"]) and
            result["accepted_volume"] == 1000,
            "Exact NSE/GFD substitution test failed.")
    print("Exact official volume substitution and raw discrepancy preservation: PASSED")
    for changes in [
        {"provider_volume_sum": 999},
        {"gfd_nse_price_match": False},
        {"yahoo_nse_price_match": False},
        {"raw_yahoo_price_match": False},
        {"yahoo_dividends": 1},
        {"yahoo_stock_splits": 2},
        {"trading_date": "2026-12-18"},
        {"yahoo_volume": 0},
        {"yahoo_volume": 1100.5},
        {"reference_volume": np.nan},
        {"instrument_group": "index"},
    ]:
        result = decide(**changes)
        require(not bool(result["authority_checks_passed"]) and
                not bool(result["authority_volume_resolved"]),
                f"Unsafe authority resolution accepted: {changes}")
    print("Price, volume, corporate-action, anchor and index rejection: PASSED")
    result = decide(yahoo_volume=1000, yahoo_nse_volume_match=True,
                    raw_yahoo_volume_match=True, raw_yahoo_reference_checks_passed=True)
    require(bool(result["authority_checks_passed"]) and
            not bool(result["authority_volume_resolved"]) and
            result["accepted_volume_source"] == "yahoo_finance",
            "Normal reference path test failed.")
    print("Normal matching-volume path unchanged: PASSED")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Verify new market sessions against "
            "official NSE data."
        )
    )

    parser.add_argument(
        "--anchor-date",
        required=True,
    )

    parser.add_argument(
        "--end-date",
        required=True,
    )

    args = parser.parse_args()

    anchor_date = pd.Timestamp(
        args.anchor_date
    ).strftime("%Y-%m-%d")

    end_date = pd.Timestamp(
        args.end_date
    ).strftime("%Y-%m-%d")

    heading("OFFICIAL NSE REFERENCE VALIDATION")

    session_dates = build_reference_schedule(
        anchor_date,
        end_date,
    )

    instruments = load_universe()

    load_original_market(
        anchor_date,
        instruments,
    )

    candidates = load_daily_candidates(
        session_dates,
        instruments,
    )

    heading("YAHOO REFERENCE INTEGRITY")

    (
        yahoo,
        yahoo_manifest_path,
        yahoo_reference_path,
    ) = load_yahoo_reference(
        anchor_date,
        end_date,
        session_dates,
        instruments,
    )

    protected_paths = [
        MARKET_DATA_PATH,
        CANDIDATE_PATH,
        yahoo_manifest_path,
        yahoo_reference_path,
        PROJECT_ROOT / "config" / "universe.json",
    ]

    original_hashes = {
        path: file_sha256(path)
        for path in protected_paths
    }

    heading("OFFICIAL NSE DATA RETRIEVAL")

    official = download_official_reference(
        session_dates,
        instruments,
    )

    heading("THREE-SOURCE RECONCILIATION")

    yahoo_manifest = load_json(yahoo_manifest_path)
    compared = build_authority_comparison(
        candidates, official, yahoo, anchor_date, yahoo_manifest,
    )

    require(
        len(compared) == len(official),
        "Three-source reconciliation lost observations.",
    )

    require(
        not compared.duplicated(
            [
                "canonical_symbol",
                "trading_date",
            ]
        ).any(),
        "Duplicate three-source comparisons.",
    )

    heading("TRADING SESSION SUMMARY")

    summary = (
        compared.groupby(
            "trading_date",
            as_index=False,
        )
        .agg(
            records=(
                "canonical_symbol",
                "size",
            ),
            gfd_nse_price_matches=(
                "gfd_nse_price_match",
                "sum",
            ),
            yahoo_nse_price_matches=(
                "yahoo_nse_price_match",
                "sum",
            ),
            three_source_checks_passed=(
                "three_source_checks_passed",
                "sum",
            ),
            authority_checks_passed=("authority_checks_passed", "sum"),
            authority_volume_resolutions=("authority_volume_resolved", "sum"),
            max_gfd_nse_difference_bps=(
                "maximum_price_difference_bps",
                "max",
            ),
            max_yahoo_nse_difference_bps=(
                "yahoo_nse_max_difference_bps",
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

    equities = compared[
        compared["instrument_group"].eq(
            "security"
        )
    ]

    gfd_volume_matches = int(
        equities["gfd_nse_volume_match"].sum()
    )

    yahoo_volume_matches = int(
        equities["yahoo_nse_volume_match"].sum()
    )

    heading("EQUITY VOLUME COMPARISON")

    print(
        "Global Datafeeds versus NSE: "
        f"{gfd_volume_matches}/{len(equities)}"
    )

    print(
        "Yahoo Finance versus NSE: "
        f"{yahoo_volume_matches}/{len(equities)}"
    )

    print("Index volume comparison: NOT APPLICABLE")

    evidence = authority_evidence(compared)
    heading("AUTHORITATIVE VOLUME RESOLUTION")
    print(f"Resolved Yahoo-only volume discrepancies: {len(evidence)}")
    if not evidence.empty:
        print(evidence.to_string(index=False))
    review = compared[~compared["authority_checks_passed"]].copy()

    if not review.empty:

        heading("RECORDS REQUIRING REVIEW")

        print(
            review[
                [
                    "canonical_symbol",
                    "trading_date",
                    "maximum_price_difference_bps",
                    "yahoo_nse_max_difference_bps",
                    "volume_sum_ratio",
                    "yahoo_nse_volume_ratio",
                    "reported_corporate_action",
                ]
            ].to_string(index=False)
        )

    else:

        print("\nRecords requiring review: 0")

    new_sessions = compared[
        compared["trading_date"].gt(
            anchor_date
        )
    ]

    all_raw_checks_passed = bool(compared["three_source_checks_passed"].all())
    all_checks_passed = bool(compared["authority_checks_passed"].all())

    heading("ORIGINAL SOURCE INTEGRITY")

    for path, expected_hash in (
        original_hashes.items()
    ):

        require(
            file_sha256(path) == expected_hash,
            f"Protected file changed: {path}",
        )

    print("Original consolidated dataset: UNCHANGED")

    print("Original Yahoo reference: UNCHANGED")

    print("Global Datafeeds candidates: UNCHANGED")

    heading("SAVING OFFICIAL REFERENCE RESULTS")

    output_dir = (
        REFERENCE_DIR
        / "official_nse"
        / f"{anchor_date}_to_{end_date}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    official_path = (
        output_dir
        / "official_reference.parquet"
    )

    temporary_path = official_path.with_suffix(
        ".tmp.parquet"
    )

    official.to_parquet(
        temporary_path,
        index=False,
        compression="zstd",
    )

    pd.testing.assert_frame_equal(
        official,
        pd.read_parquet(temporary_path),
        check_dtype=False,
        check_exact=True,
    )

    temporary_path.replace(
        official_path
    )

    save_csv(
        compared,
        output_dir / "three_source_comparison.csv",
    )

    save_csv(
        summary,
        output_dir / "session_summary.csv",
    )

    save_csv(
        review,
        output_dir / "review_required.csv",
    )

    evidence_path = output_dir / "authority_volume_resolutions.csv"
    save_csv(evidence, evidence_path)

    report = {
        "volume_resolution_policy": AUTHORITY_VOLUME_POLICY,
        "authority_volume_resolution_records": len(evidence),
        "authority_volume_evidence_sha256": file_sha256(evidence_path),
        "three_source_comparison_sha256": file_sha256(output_dir / "three_source_comparison.csv"),
        "authority_checks_passed": int(compared["authority_checks_passed"].sum()),
        "all_authority_checks_passed": all_checks_passed,
        "new_session_authority_checks_passed": int(new_sessions["authority_checks_passed"].sum()),
        "generated_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "anchor_date": anchor_date,
        "end_date": end_date,
        "official_reference_observations": len(official),
        "three_source_observations": len(compared),
        "three_source_checks_passed": int(
            compared[
                "three_source_checks_passed"
            ].sum()
        ),
        "all_three_source_checks_passed": (
            all_raw_checks_passed
        ),
        "new_session_observations": len(new_sessions),
        "new_session_checks_passed": int(
            new_sessions[
                "three_source_checks_passed"
            ].sum()
        ),
        "equity_volume_comparisons": len(equities),
        "gfd_nse_volume_matches": (
            gfd_volume_matches
        ),
        "yahoo_nse_volume_matches": (
            yahoo_volume_matches
        ),
        "reported_corporate_actions": int(
            compared[
                "reported_corporate_action"
            ].sum()
        ),
        "review_required_records": len(review),
        "authoritative_corporate_action_verified": False,
        "production_ingestion_approved": False,
        "consolidated_dataset_updated": False,
        "original_sources_unchanged": True,
        "official_reference_sha256": (
            file_sha256(official_path)
        ),
        "source_hashes": {
            str(path.relative_to(PROJECT_ROOT)): digest
            for path, digest in original_hashes.items()
        },
    }

    save_json(
        report,
        output_dir / "official_validation_manifest.json",
    )

    heading("FINAL SUMMARY")

    print(
        f"Official reference records: {len(official)}"
    )

    print(
        "Three-source checks passed: "
        f"{report['three_source_checks_passed']}"
        f"/{len(compared)}"
    )

    print(
        "New session checks passed: "
        f"{report['new_session_checks_passed']}"
        f"/{len(new_sessions)}"
    )

    print(
        "Records requiring review: "
        f"{len(review)}"
    )

    print(f"Authority checks passed: {report['authority_checks_passed']}/{len(compared)}")
    print(f"New session authority checks passed: {report['new_session_authority_checks_passed']}/{len(new_sessions)}")
    print(f"Authority-resolved volume records: {len(evidence)}")
    print("Raw Yahoo and three-source mismatch evidence: PRESERVED")
    print("Official reference Parquet round-trip: PASSED")

    print("Corporate action authority verification: PENDING")

    print("Production ingestion approval: NOT GRANTED")

    print("Original consolidated dataset: UNCHANGED")

    print(f"Output directory: {output_dir}")

    if all_checks_passed:

        print(
            "\nOFFICIAL NSE REFERENCE VALIDATION: PASSED"
        )

    else:

        print(
            "\nOFFICIAL NSE REFERENCE VALIDATION: REVIEW REQUIRED"
        )
        raise RuntimeError("Unresolved official reference differences remain.")


if __name__ == "__main__":
    main()
