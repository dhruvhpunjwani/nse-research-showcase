
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion import nse_bhavcopy

from src.ingestion.source_reconciliation import (
    locate_source_files,
    load_intraday_sources,
    aggregate_daily_candles,
)

from src.ingestion.daily_pipeline import (
    capture_protected_hashes,
    verify_protected_hashes,
)

from src.trading_calendar import get_trading_sessions


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data" / "processed"

HISTORY_DIR = (
    PROCESSED / "operational" / "stock_history"
)

OUTPUT_DIR = (
    PROCESSED / "operational" / "history_reconciliation"
)

MEMBERSHIP_PATH = (
    PROCESSED
    / "universe"
    / "observed_membership_history.csv"
)

PRICE_FIELDS = ["open", "high", "low", "close"]

PRICE_TOLERANCE_BPS = 5.0
VOLUME_TOLERANCE_RATIO = 0.01


# ============================================================
# General utilities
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

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def write_json(path, payload):

    Path(path).write_text(
        json.dumps(payload, indent=4),
        encoding="utf-8",
    )


def version_id(identity):

    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()[:16]


def verify_hashes(hashes):

    for filename, expected_hash in hashes.items():

        path = Path(filename)

        require(
            path.is_file(),
            f"Protected file missing: {path}",
        )

        require(
            file_sha256(path) == expected_hash,
            f"File integrity failure: {path}",
        )


# ============================================================
# Price and volume comparison
# ============================================================

def maximum_price_difference_bps(candidate, reference):

    candidate = np.asarray(candidate, dtype=float)
    reference = np.asarray(reference, dtype=float)

    require(
        np.isfinite(candidate).all()
        and np.isfinite(reference).all(),
        "Non-finite comparison prices.",
    )

    require(
        (candidate > 0).all() and (reference > 0).all(),
        "Nonpositive comparison prices.",
    )

    return float(
        np.max(
            np.abs(candidate - reference)
            / reference
            * 10000
        )
    )


def volume_matches(candidate, reference):

    require(reference > 0, "Invalid official volume.")

    return bool(
        abs(float(candidate) - float(reference))
        / float(reference)
        <= VOLUME_TOLERANCE_RATIO
    )


def validate_candle(prices):

    o, h, l, c = map(float, prices)

    require(
        np.isfinite([o, h, l, c]).all(),
        "Invalid candle numeric values.",
    )

    require(
        min(o, h, l, c) > 0,
        "Nonpositive candle price.",
    )

    require(
        h >= max(o, l, c),
        "Invalid candle high.",
    )

    require(
        l <= min(o, h, c),
        "Invalid candle low.",
    )


def run_self_tests():

    heading("RECONCILIATION SELF-TESTS")

    require(
        maximum_price_difference_bps(
            [100, 110, 95, 105],
            [100, 110, 95, 105],
        ) == 0,
        "Identical price test failed.",
    )

    print("Identical price comparison: PASSED")

    require(
        maximum_price_difference_bps(
            [101, 110, 95, 105],
            [100, 110, 95, 105],
        ) > PRICE_TOLERANCE_BPS,
        "Price mismatch test failed.",
    )

    print("Price mismatch detection: PASSED")

    require(
        volume_matches(1000, 1000),
        "Matching volume test failed.",
    )

    require(
        not volume_matches(0, 1000),
        "Zero-volume test failed.",
    )

    print("Volume mismatch detection: PASSED")

    validate_candle([100, 110, 95, 105])

    print("Valid OHLC candle detection: PASSED")


# ============================================================
# Staged history validation
# ============================================================

def load_acquisition(symbol, acquisition_version):

    require(
        bool(re.fullmatch(r"[A-Z0-9&_-]+", symbol)),
        "Invalid canonical symbol.",
    )

    require(
        bool(re.fullmatch(
            r"[a-f0-9]{16}",
            acquisition_version,
        )),
        "Invalid acquisition version.",
    )

    directory = (
        HISTORY_DIR
        / symbol
        / acquisition_version
    )

    manifest_path = directory / "history_manifest.json"

    manifest = read_json(manifest_path)

    identity = manifest["version_identity"]

    require(
        manifest["version_id"] == acquisition_version,
        "Acquisition version mismatch.",
    )

    require(
        identity["symbol"] == symbol,
        "Acquisition symbol mismatch.",
    )

    require(
        identity["source"] == "yahoo_finance",
        "Unexpected historical source.",
    )

    require(
        identity["auto_adjust"] is False,
        "Unexpected automatic price adjustment.",
    )

    require(
        manifest["historical_download_validated"] is True,
        "Historical acquisition is not validated.",
    )

    require(
        manifest["production_forecast_eligible"] is False,
        "Unexpected production eligibility.",
    )

    expected_files = {
        "staged_history.parquet",
        "calendar_review.csv",
    }

    require(
        set(manifest["output_hashes"]) == expected_files,
        "Unexpected acquisition artifact inventory.",
    )

    hashes = {
        str(manifest_path): file_sha256(manifest_path),
    }

    for filename, checksum in manifest["output_hashes"].items():

        hashes[str(directory / filename)] = checksum

    verify_hashes(hashes)

    history = pd.read_parquet(
        directory / "staged_history.parquet"
    )

    required_columns = {
        "ticker",
        "trading_date",
        "volume",
        "expected_trading_session",
        *PRICE_FIELDS,
    }

    require(
        required_columns.issubset(history.columns),
        "Incomplete staged history schema.",
    )

    history["trading_date"] = pd.to_datetime(
        history["trading_date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    require(
        len(history) == manifest["observations"],
        "Historical record count mismatch.",
    )

    require(
        history["ticker"].eq(symbol).all(),
        "Historical ticker mismatch.",
    )

    require(
        not history["trading_date"].duplicated().any(),
        "Duplicate historical session.",
    )

    expected = {
        pd.Timestamp(item).strftime("%Y-%m-%d")
        for item in get_trading_sessions(
            identity["requested_start_date"],
            identity["requested_end_date"],
        )
    }

    observed = set(history["trading_date"])

    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)

    require(
        history["trading_date"].isin(expected).eq(
            history["expected_trading_session"]
        ).all(),
        "Stored calendar classification differs "
        "from current trading calendar.",
    )

    zero_volume = sorted(
        history.loc[
            history["volume"].eq(0)
            & history["trading_date"].isin(expected),
            "trading_date",
        ].tolist()
    )

    print(f"Acquisition version: {acquisition_version}")
    print(f"Historical observations: {len(history):,}")
    print("Acquisition checksums: VERIFIED")
    print("Historical identity: PASSED")

    return (
        identity,
        history,
        hashes,
        expected,
        missing,
        unexpected,
        zero_volume,
    )


# ============================================================
# Global Datafeeds overlap discovery
# ============================================================

def discover_overlap(identity, expected):

    membership = pd.read_csv(
        MEMBERSHIP_PATH,
        dtype=str,
    )

    required = {
        "provider_symbol",
        "instrument_group",
        "trading_date",
        "source_file",
        "source_sha256",
    }

    require(
        required.issubset(membership.columns),
        "Invalid membership schema.",
    )

    equities = membership.loc[
        membership["instrument_group"].eq("security")
        & membership["trading_date"].isin(expected)
    ].copy()

    available_dates = sorted(
        equities["trading_date"].unique()
    )

    provider_symbol = identity["global_datafeeds_symbol"]

    selected = equities.loc[
        equities["provider_symbol"].eq(provider_symbol)
    ].copy()

    require(
        not selected["trading_date"].duplicated().any(),
        "Ambiguous provider membership history.",
    )

    sources = {}
    absent = []

    for session in available_dates:

        row = selected.loc[
            selected["trading_date"].eq(session)
        ]

        if row.empty:

            absent.append(session)
            continue

        row = row.iloc[0]

        candidates = locate_source_files(session)

        stock_files = [
            path
            for path in candidates
            if Path(path).name.startswith("GFDLCM_STOCK_")
        ]

        require(
            len(stock_files) == 1,
            f"Ambiguous stock file for {session}.",
        )

        path = Path(stock_files[0])

        require(
            path.name == row["source_file"],
            f"Source filename mismatch: {session}",
        )

        require(
            file_sha256(path) == row["source_sha256"],
            f"Source checksum mismatch: {session}",
        )

        sources[session] = path

    print(
        f"Available Global Datafeeds sessions: "
        f"{len(available_dates)}"
    )

    print(f"Stock overlap sessions: {len(sources)}")
    print(f"Missing provider coverage: {len(absent)}")

    return sources, absent


# ============================================================
# Official NSE daily reference
# ============================================================

def get_official_reference(session, identity):

    trading_date = date.fromisoformat(session)

    frame = nse_bhavcopy.download_bhavcopy(
        trading_date,
        force=False,
    )

    required_columns = {
        "TckrSymb",
        "SctySrs",
        "ISIN",
        "OpnPric",
        "HghPric",
        "LwPric",
        "ClsPric",
        "TtlTradgVol",
    }

    require(
        required_columns.issubset(frame.columns),
        "Official NSE schema missing columns: "
        f"{sorted(required_columns - set(frame.columns))}",
    )

    selected = frame.loc[
        frame["TckrSymb"].astype(str).str.strip().eq(
            identity["symbol"]
        )
        & frame["SctySrs"].astype(str).str.strip().eq("EQ")
    ]

    require(
        len(selected) == 1,
        f"Expected one official EQ record for {session}.",
    )

    row = selected.iloc[0]

    official_isin = str(row["ISIN"]).strip()

    require(
        official_isin == identity["expected_official_isin"],
        f"Official ISIN mismatch on {session}.",
    )

    reference = {
        "trading_date": session,
        "symbol": identity["symbol"],
        "official_isin": official_isin,
        "official_series": "EQ",
        "official_open": float(row["OpnPric"]),
        "official_high": float(row["HghPric"]),
        "official_low": float(row["LwPric"]),
        "official_close": float(row["ClsPric"]),
        "official_volume": float(row["TtlTradgVol"]),
    }

    validate_candle(
        [reference[f"official_{p}"] for p in PRICE_FIELDS]
    )

    require(
        np.isfinite(reference["official_volume"])
        and reference["official_volume"] > 0,
        f"Invalid official volume on {session}.",
    )

    cache_filename = (
        f"BhavCopy_NSE_CM_0_0_0_"
        f"{trading_date:%Y%m%d}_F_0000.csv.zip"
    )

    cache_path = Path(
        nse_bhavcopy.CACHE_DIR
    ) / cache_filename

    require(
        cache_path.is_file(),
        "Official reference cache file unavailable.",
    )

    reference["official_source_file"] = str(
        cache_path.resolve()
    )

    reference["official_source_sha256"] = file_sha256(
        cache_path
    )

    return reference


# ============================================================
# Global Datafeeds daily aggregation
# ============================================================

def get_gfd_reference(session, path, identity):

    mapping = pd.DataFrame([
        {
            "canonical_symbol": identity["symbol"],
            "provider_symbol": identity["global_datafeeds_symbol"],
            "instrument_group": "security",
        }
    ])

    intraday = load_intraday_sources(
        [path],
        mapping,
        session,
    )

    daily = aggregate_daily_candles(intraday)

    require(
        len(daily) == 1,
        "Unexpected aggregated observation count.",
    )

    row = daily.iloc[0]

    result = {
        f"gfd_{p}": float(row[f"provider_{p}"])
        for p in PRICE_FIELDS
    }

    result["gfd_volume"] = float(
        row["provider_volume_sum"]
    )

    result["gfd_intraday_records"] = int(
        row["intraday_records"]
    )

    result["gfd_first_timestamp"] = str(
        row["first_timestamp"]
    )

    result["gfd_last_timestamp"] = str(
        row["last_timestamp"]
    )

    result["gfd_source_sha256"] = file_sha256(path)

    validate_candle(
        [result[f"gfd_{p}"] for p in PRICE_FIELDS]
    )

    require(
        np.isfinite(result["gfd_volume"])
        and result["gfd_volume"] >= 0,
        "Invalid Global Datafeeds volume.",
    )

    return result


# ============================================================
# Reconciliation
# ============================================================

def reconcile_session(
    session,
    identity,
    history,
    sources,
):

    heading(f"REFERENCE SESSION: {session}")

    result = get_official_reference(
        session,
        identity,
    )

    official_prices = [
        result[f"official_{p}"]
        for p in PRICE_FIELDS
    ]

    yahoo = history.loc[
        history["trading_date"].eq(session)
    ]

    result["yahoo_available"] = not yahoo.empty
    result["gfd_available"] = session in sources

    result["yahoo_price_match"] = False
    result["yahoo_volume_match"] = False
    result["gfd_price_match"] = False
    result["gfd_volume_match"] = False

    if not yahoo.empty:

        row = yahoo.iloc[0]

        for field in PRICE_FIELDS:

            result[f"yahoo_{field}"] = float(
                row[field]
            )

        result["yahoo_volume"] = float(
            row["volume"]
        )

        difference = maximum_price_difference_bps(
            [row[p] for p in PRICE_FIELDS],
            official_prices,
        )

        result["yahoo_max_difference_bps"] = difference

        result["yahoo_price_match"] = bool(
            difference <= PRICE_TOLERANCE_BPS
        )

        result["yahoo_volume_match"] = volume_matches(
            row["volume"],
            result["official_volume"],
        )

    if session in sources:

        result.update(
            get_gfd_reference(
                session,
                sources[session],
                identity,
            )
        )

        difference = maximum_price_difference_bps(
            [result[f"gfd_{p}"] for p in PRICE_FIELDS],
            official_prices,
        )

        result["gfd_max_difference_bps"] = difference

        result["gfd_price_match"] = bool(
            difference <= PRICE_TOLERANCE_BPS
        )

        result["gfd_volume_match"] = volume_matches(
            result["gfd_volume"],
            result["official_volume"],
        )

    result["three_source_match"] = bool(
        result["yahoo_available"]
        and result["gfd_available"]
        and result["yahoo_price_match"]
        and result["yahoo_volume_match"]
        and result["gfd_price_match"]
        and result["gfd_volume_match"]
    )

    if result["three_source_match"]:

        result["review_status"] = (
            "three_source_correspondence_passed"
        )

    elif (
        result["yahoo_available"]
        and result.get("yahoo_volume") == 0
    ):

        result["review_status"] = (
            "official_recovery_candidate_requires_review"
        )

    else:

        result["review_status"] = (
            "reference_review_required"
        )

    print(
        f"Official ISIN: {result['official_isin']}"
    )

    print(
        f"Official closing price: "
        f"{result['official_close']:.4f}"
    )

    print(
        f"Official volume: "
        f"{result['official_volume']:,.0f}"
    )

    print(f"Status: {result['review_status']}")

    return result


# ============================================================
# Existing version verification
# ============================================================

def verify_existing(directory, identity):

    manifest = read_json(
        directory / "reconciliation_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Existing reconciliation identity mismatch.",
    )

    require(
        manifest["version_id"] == directory.name,
        "Existing reconciliation version mismatch.",
    )

    require(
        set(manifest["output_hashes"])
        == {"reference_comparison.csv"},
        "Unexpected reconciliation file inventory.",
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            file_sha256(directory / filename) == checksum,
            "Existing reconciliation checksum mismatch.",
        )

    verify_hashes(manifest["official_source_hashes"])

    require(
        manifest["production_forecast_eligible"] is False,
        "Unexpected production eligibility.",
    )

    print("Existing reconciliation: VERIFIED")
    print("Duplicate reconciliation: PREVENTED")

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
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    symbol = args.symbol.strip().upper()

    heading("ON-DEMAND HISTORICAL RECONCILIATION")

    print(f"Stock: {symbol}")

    print(
        "Execution mode: "
        + ("EXECUTE" if args.execute else "DRY RUN")
    )

    run_self_tests()

    heading("STAGED HISTORY VALIDATION")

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

    heading("GLOBAL DATAFEEDS OVERLAP")

    sources, absent = discover_overlap(
        acquisition_identity,
        expected,
    )

    protected_hashes[str(MEMBERSHIP_PATH)] = (
        file_sha256(MEMBERSHIP_PATH)
    )

    for path in sources.values():

        protected_hashes[str(path)] = file_sha256(path)

    reference_sessions = sorted(
        set(sources) | set(zero_volume)
    )

    require(
        bool(reference_sessions),
        "No reference sessions available.",
    )

    identity = {
        "schema_version": 1,
        "symbol": symbol,
        "acquisition_version": args.acquisition_version,
        "acquisition_identity": acquisition_identity,
        "input_hashes": protected_hashes,
        "reference_sessions": reference_sessions,
        "overlap_sessions": sorted(sources),
        "missing_provider_sessions": absent,
        "missing_calendar_sessions": missing,
        "unexpected_calendar_sessions": unexpected,
        "zero_volume_sessions": zero_volume,
        "price_tolerance_bps": PRICE_TOLERANCE_BPS,
        "volume_tolerance_ratio": VOLUME_TOLERANCE_RATIO,
    }

    identifier = version_id(identity)

    directory = OUTPUT_DIR / symbol / identifier

    heading("RECONCILIATION PLAN")

    print(f"Symbol: {symbol}")
    print(f"Reconciliation version: {identifier}")
    print(f"Three-source overlap sessions: {len(sources)}")
    print(f"Expected zero-volume sessions: {len(zero_volume)}")
    print(f"Total reference sessions: {len(reference_sessions)}")
    print(f"Missing calendar sessions: {missing}")
    print(f"Unexpected calendar sessions: {unexpected}")
    print(f"Zero-volume review sessions: {zero_volume}")
    print(f"Price tolerance: {PRICE_TOLERANCE_BPS} bps")
    print(
        f"Volume relative tolerance: "
        f"{VOLUME_TOLERANCE_RATIO:.2%}"
    )

    print(f"Output directory: {directory}")

    if directory.exists():

        verify_existing(directory, identity)

        verify_hashes(protected_hashes)

        print("\nHISTORICAL RECONCILIATION: ALREADY AVAILABLE")

        return

    if not args.execute:

        verify_hashes(protected_hashes)

        print("Network downloads performed: NO")
        print("Historical data modified: NO")
        print("New reports published: NO")

        print("\nHISTORICAL RECONCILIATION DRY RUN: COMPLETE")

        return

    project_hashes = capture_protected_hashes()

    records = []

    heading("OFFICIAL REFERENCE COMPARISON")

    for session in reference_sessions:

        records.append(
            reconcile_session(
                session,
                acquisition_identity,
                history,
                sources,
            )
        )

    comparison = pd.DataFrame(records)

    require(
        not comparison["trading_date"].duplicated().any(),
        "Duplicate reconciliation sessions.",
    )

    require(
        len(comparison) == len(reference_sessions),
        "Incomplete reference comparison.",
    )

    heading("REFERENCE COMPARISON SUMMARY")

    columns = [
        "trading_date",
        "official_close",
        "official_volume",
        "yahoo_price_match",
        "yahoo_volume_match",
        "gfd_price_match",
        "gfd_volume_match",
        "three_source_match",
        "review_status",
    ]

    print(
        comparison[columns].to_string(index=False)
    )

    summary = {
        "reference_sessions": len(reference_sessions),
        "overlap_sessions": len(sources),
        "three_source_matches": int(
            comparison["three_source_match"].sum()
        ),
        "official_isin_matches": len(comparison),
        "official_recovery_candidates": int(
            comparison["review_status"].eq(
                "official_recovery_candidate_requires_review"
            ).sum()
        ),
        "missing_calendar_sessions": missing,
        "unexpected_calendar_sessions": unexpected,
        "missing_provider_sessions": absent,
    }

    official_hashes = {
        row["official_source_file"]:
        row["official_source_sha256"]
        for row in records
    }

    heading("PROTECTED SOURCE INTEGRITY")

    verify_hashes(protected_hashes)
    verify_hashes(official_hashes)
    verify_protected_hashes(project_hashes)

    print("Original acquisition: UNCHANGED")
    print("Global Datafeeds sources: UNCHANGED")

    heading("RECONCILIATION PUBLICATION")

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="hr_",
        dir=directory.parent,
    ) as temporary:

        staging = Path(temporary) / "publish"

        staging.mkdir()

        comparison_path = (
            staging / "reference_comparison.csv"
        )

        comparison.to_csv(
            comparison_path,
            index=False,
        )

        manifest = {
            "version_identity": identity,
            "version_id": identifier,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "summary": summary,
            "official_source_hashes": official_hashes,
            "output_hashes": {
                "reference_comparison.csv": file_sha256(
                    comparison_path
                ),
            },
            "official_reference_checks_completed": True,
            "full_historical_reconciliation_completed": False,
            "corporate_action_authority_verified": False,
            "price_basis_compatible": False,
            "cross_provider_identity_verified": False,
            "historical_corrections_applied": False,
            "feature_readiness_verified": False,
            "model_validation_completed": False,
            "production_forecast_eligible": False,
            "live_forecasting_enabled": False,
        }

        write_json(
            staging / "reconciliation_manifest.json",
            manifest,
        )

        verify_hashes(protected_hashes)
        verify_hashes(official_hashes)
        verify_protected_hashes(project_hashes)

        require(
            not directory.exists(),
            "Reconciliation destination already exists.",
        )

        staging.rename(directory)

    verify_existing(directory, identity)

    heading("FINAL SUMMARY")

    print(f"Stock reconciled: {symbol}")

    print(
        "Official reference sessions: "
        f"{summary['reference_sessions']}"
    )

    print(
        "Official ISIN matches: "
        f"{summary['official_isin_matches']}"
    )

    print(
        "Three-source correspondence: "
        f"{summary['three_source_matches']}"
        f"/{summary['overlap_sessions']}"
    )

    print(
        "Official recovery candidates: "
        f"{summary['official_recovery_candidates']}"
    )

    print(f"Missing calendar sessions: {len(missing)}")
    print(f"Unexpected calendar sessions: {len(unexpected)}")
    print("Historical repairs applied: NO")
    print("Full historical validation: PENDING")
    print("Corporate action verification: PENDING")
    print("Original research datasets: UNCHANGED")
    print("Historical acquisition: UNCHANGED")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")
    print(f"Reconciliation version: {directory}")

    print("\nON-DEMAND HISTORICAL RECONCILIATION: PASSED")


if __name__ == "__main__":

    main()
