from __future__ import annotations

import argparse
import hashlib
import json
import tempfile

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.ingestion import watchlist_catalogue

from src.ingestion import forecast_readiness

from src.ingestion import daily_update

from src.ingestion.historical_data import (
    download_history,
    standardize_data,
    validate_data,
    get_cutoff_date,
)

from src.trading_calendar import (
    get_trading_sessions,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = watchlist_catalogue.PROJECT_ROOT

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/operational/stock_history"
)

SCHEMA_VERSION = 1

NUMERIC_COLUMNS = [

    "open",

    "high",

    "low",

    "close",

    "adj_close",

    "volume",

    "dividends",

    "stock_splits",

]

SOURCE_COLUMNS = [

    "ticker",

    "provider_ticker",

    "instrument_group",

    "source",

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


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def file_sha256(path):

    return watchlist_catalogue.file_sha256(path)


# ============================================================
# Prepare acquisition request
# ============================================================

def prepare_request(
    symbol,
    snapshot_date,
):

    symbol = symbol.strip().upper()

    candidates, security_version = (
        forecast_readiness.load_current_security_master(
            snapshot_date
        )
    )

    market_history = (
        forecast_readiness.inspect_market_history()
    )

    inventory = (
        forecast_readiness.build_readiness_inventory(
            candidates,
            market_history,
        )
    )

    plan = (
        forecast_readiness.build_acquisition_plan(
            inventory,
            market_history,
            [symbol],
        )
    )

    require(
        len(plan) == 1,
        "Unexpected acquisition plan size.",
    )

    request = plan.iloc[0].to_dict()

    print(
        plan.to_string(index=False)
    )

    require(
        request["action"]
        == "historical_data_acquisition_required",
        f"Acquisition not permitted: "
        f"{request['action']}",
    )

    require(
        market_history["latest_market_date"]
        == market_history["expected_market_date"],
        "Operational market version is stale. "
        "Complete the daily update first.",
    )

    candidate = candidates.loc[
        candidates["symbol"].eq(symbol)
    ].iloc[0]

    start_date = date.fromisoformat(
        request["history_start"]
    )

    end_date = date.fromisoformat(
        request["history_end"]
    )

    require(
        end_date <= get_cutoff_date(),
        "Requested history exceeds the download cutoff.",
    )

    require(
        start_date <= end_date,
        "Invalid acquisition date range.",
    )

    require(
        request["yahoo_candidate"]
        == f"{symbol}.NS",
        "Unexpected Yahoo candidate mapping.",
    )

    identity = {

        "schema_version": SCHEMA_VERSION,

        "symbol": symbol,

        "provider_ticker": (
            request["yahoo_candidate"]
        ),

        "global_datafeeds_symbol": (
            candidate["provider_symbol"]
        ),

        "expected_official_isin": (
            candidate["official_isin"]
        ),

        "security_master_version": (
            security_version
        ),

        "snapshot_retrieval_date": (
            snapshot_date.isoformat()
        ),

        "requested_start_date": (
            start_date.isoformat()
        ),

        "requested_end_date": (
            end_date.isoformat()
        ),

        "interval": "1d",

        "auto_adjust": False,

        "actions_requested": True,

        "source": "yahoo_finance",

        "acquisition_scope": (
            "experimental_unverified_staging"
        ),

    }

    version_id = hashlib.sha256(

        json.dumps(
            identity,
            sort_keys=True,
        ).encode("utf-8")

    ).hexdigest()[:16]

    directory = (
        OUTPUT_DIR
        / symbol
        / version_id
    )

    return {

        "identity": identity,

        "version_id": version_id,

        "directory": directory,

        "start_date": start_date,

        "end_date": end_date,

    }


# ============================================================
# Acquisition plan display
# ============================================================

def display_request(request):

    heading("HISTORICAL ACQUISITION REQUEST")

    identity = request["identity"]

    print(f"Canonical symbol: {identity['symbol']}")

    print(
        f"Yahoo candidate: "
        f"{identity['provider_ticker']}"
    )

    print(
        "Expected official ISIN: "
        f"{identity['expected_official_isin']}"
    )

    print(
        f"Requested history start: "
        f"{request['start_date']}"
    )

    print(
        f"Requested history end: "
        f"{request['end_date']}"
    )

    print(
        f"Acquisition version: "
        f"{request['version_id']}"
    )

    print(
        f"Staging directory: {request['directory']}"
    )

    print("Price basis: Yahoo-reported historical prices")

    print("Cross-provider validation: PENDING")

    print("Production dataset publication: PROHIBITED")


# ============================================================
# Verify existing acquisition
# ============================================================

def verify_existing_acquisition(request):

    directory = request["directory"]

    if not directory.exists():

        return False

    manifest = watchlist_catalogue.load_json(
        directory
        / "history_manifest.json"
    )

    require(
        manifest["version_identity"]
        == request["identity"],
        "Existing acquisition identity mismatch.",
    )

    require(
        manifest["version_id"]
        == request["version_id"],
        "Existing acquisition version mismatch.",
    )

    expected_files = {

        "staged_history.parquet",

        "calendar_review.csv",

    }

    require(
        set(manifest["output_hashes"])
        == expected_files,
        "Existing acquisition file inventory mismatch.",
    )

    for filename, expected_hash in (
        manifest["output_hashes"].items()
    ):

        path = directory / filename

        require(
            path.is_file(),
            f"Existing acquisition artifact missing: {path}",
        )

        require(
            file_sha256(path) == expected_hash,
            f"Existing acquisition artifact changed: {path}",
        )

    require(
        manifest["production_forecast_eligible"]
        is False,
        "Unexpected production forecasting approval.",
    )

    require(
        manifest["cross_provider_identity_verified"]
        is False,
        "Unexpected cross-provider identity approval.",
    )

    history = pd.read_parquet(
        directory
        / "staged_history.parquet"
    )

    validate_data(history)

    require(
        len(history) == manifest["observations"],
        "Existing acquisition observation count mismatch.",
    )

    require(
        history["ticker"].eq(
            request["identity"]["symbol"]
        ).all(),
        "Existing acquisition ticker mismatch.",
    )

    print("Existing acquisition: VERIFIED")

    print("Duplicate historical download: PREVENTED")

    return True


# ============================================================
# Historical download and standardization
# ============================================================

def acquire_history(request):

    identity = request["identity"]

    instrument = {

        "ticker": identity["symbol"],

        "provider_ticker": (
            identity["provider_ticker"]
        ),

        "instrument_group": "security",

    }

    exclusive_end = (

        request["end_date"]

        + timedelta(days=1)

    )

    heading("DOWNLOADING HISTORICAL DATA")

    print(
        f"Downloading: {instrument['provider_ticker']}"
    )

    raw = download_history(

        instrument["provider_ticker"],

        request["start_date"],

        exclusive_end,

    )

    require(
        raw is not None and not raw.empty,
        "Yahoo Finance returned no historical data.",
    )

    history = standardize_data(
        raw,
        instrument,
    )

    validate_data(history)

    history["trading_date"] = (
        pd.to_datetime(
            history["trading_date"]
        ).astype("datetime64[ms]")
    )

    history = (
        history.sort_values("trading_date")
        .reset_index(drop=True)
    )

    for column in SOURCE_COLUMNS:

        history[column] = (
            history[column].astype("string")
        )

    require(
        len(history) == len(raw),
        "Standardization changed observation count.",
    )

    require(
        np.isfinite(
            history[NUMERIC_COLUMNS]
            .to_numpy(dtype=float)
        ).all(),
        "Non-finite historical numeric values.",
    )

    require(
        history["ticker"]
        .eq(identity["symbol"])
        .all(),
        "Historical canonical symbol mismatch.",
    )

    require(
        history["provider_ticker"]
        .eq(identity["provider_ticker"])
        .all(),
        "Historical provider symbol mismatch.",
    )

    require(
        history["trading_date"]
        .dt.date
        .between(
            request["start_date"],
            request["end_date"],
        )
        .all(),
        "Downloaded observations outside requested range.",
    )

    require(
        history["trading_date"].is_unique,
        "Duplicate historical trading dates.",
    )

    require(
        history["trading_date"]
        .is_monotonic_increasing,
        "Historical dates out of order.",
    )

    require(
        history["stock_splits"].ge(0).all(),
        "Negative stock split factors detected.",
    )

    require(
        history["dividends"].ge(0).all(),
        "Negative dividend values require review.",
    )

    history["price_basis"] = (
        "yahoo_reported_historical_price_basis"
    )

    history["price_basis"] = (
        history["price_basis"].astype("string")
    )

    print(
        f"Downloaded observations: {len(history):,}"
    )

    print("Historical OHLC validation: PASSED")

    print("Numeric integrity: PASSED")

    print("Historical date boundary: PASSED")

    print("Duplicate observation validation: PASSED")

    return history


# ============================================================
# Trading calendar assessment
# ============================================================

def assess_calendar(
    history,
    request,
):

    expected = set(

        get_trading_sessions(

            request["start_date"],

            request["end_date"],

        )

    )

    observed = set(
        history["trading_date"].dt.date
    )

    missing = sorted(
        expected - observed
    )

    unexpected = sorted(
        observed - expected
    )

    records = []

    for session in missing:

        records.append({

            "trading_date": session.isoformat(),

            "review_status": (
                "expected_session_missing"
            ),

        })

    for session in unexpected:

        records.append({

            "trading_date": session.isoformat(),

            "review_status": (
                "unexpected_provider_session"
            ),

        })

    review = pd.DataFrame(

        records,

        columns=[

            "trading_date",

            "review_status",

        ],

    )

    history = history.copy()

    history["expected_trading_session"] = (
        history["trading_date"]
        .dt.date
        .isin(expected)
    )

    summary = {

        "expected_sessions": len(expected),

        "observed_sessions": len(observed),

        "matched_sessions": len(
            expected & observed
        ),

        "missing_sessions": len(missing),

        "unexpected_sessions": len(unexpected),

        "calendar_complete": (
            not missing and not unexpected
        ),

    }

    print(
        f"Expected trading sessions: "
        f"{summary['expected_sessions']}"
    )

    print(
        f"Observed trading sessions: "
        f"{summary['observed_sessions']}"
    )

    print(
        f"Missing trading sessions: "
        f"{summary['missing_sessions']}"
    )

    print(
        f"Unexpected provider sessions: "
        f"{summary['unexpected_sessions']}"
    )

    if not review.empty:

        print("\nCalendar observations requiring review")

        print(
            review.head(30).to_string(index=False)
        )

    print("Calendar discrepancies automatically repaired: NO")

    return history, review, summary


# ============================================================
# Corporate action and volume screening
# ============================================================

def assess_history_quality(history):

    summary = {

        "zero_volume_sessions": int(
            history["volume"].eq(0).sum()
        ),

        "dividend_sessions": int(
            history["dividends"].ne(0).sum()
        ),

        "stock_split_sessions": int(
            history["stock_splits"].ne(0).sum()
        ),

    }

    for label, count in summary.items():

        print(f"{label}: {count}")

    actions = history.loc[

        history["dividends"].ne(0)

        | history["stock_splits"].ne(0),

        [

            "trading_date",

            "dividends",

            "stock_splits",

        ],

    ]

    if not actions.empty:

        print("\nProvider-reported corporate actions")

        print(
            actions.to_string(index=False)
        )

    print("Corporate action authority verification: PENDING")

    print("Price-basis compatibility: NOT VERIFIED")

    return summary


# ============================================================
# Publish isolated history acquisition
# ============================================================

def publish_acquisition(
    request,
    history,
    calendar_review,
    calendar_summary,
    quality_summary,
    started_utc,
    protected,
):

    directory = request["directory"]

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        dir=directory.parent
    ) as temporary:

        staging = (
            directory.parent
            / temporary
            / "publication"
        )

        staging.mkdir()

        history_path = (
            staging
            / "staged_history.parquet"
        )

        calendar_path = (
            staging
            / "calendar_review.csv"
        )

        history.to_parquet(
            history_path,
            index=False,
        )

        saved = pd.read_parquet(
            history_path
        )

        for column in [
            *SOURCE_COLUMNS,
            "price_basis",
        ]:

            saved[column] = (
                saved[column].astype("string")
            )

        pd.testing.assert_frame_equal(
            history,
            saved,
            check_dtype=True,
            check_exact=True,
        )

        calendar_review.to_csv(
            calendar_path,
            index=False,
        )

        output_hashes = {

            "staged_history.parquet": (
                file_sha256(history_path)
            ),

            "calendar_review.csv": (
                file_sha256(calendar_path)
            ),

        }

        manifest = {

            "version_identity": (
                request["identity"]
            ),

            "version_id": (
                request["version_id"]
            ),

            "download_started_utc": started_utc,

            "download_completed_utc": utc_now(),

            "observations": len(history),

            "first_observed_date": str(
                history["trading_date"]
                .min().date()
            ),

            "last_observed_date": str(
                history["trading_date"]
                .max().date()
            ),

            "calendar_summary": calendar_summary,

            "quality_summary": quality_summary,

            "output_hashes": output_hashes,

            "historical_download_validated": True,

            "cross_provider_identity_verified": False,

            "official_price_reconciliation_passed": False,

            "corporate_action_authority_verified": False,

            "price_basis_compatible": False,

            "feature_readiness_verified": False,

            "model_validation_completed": False,

            "production_forecast_eligible": False,

            "live_forecasting_enabled": False,

        }

        watchlist_catalogue.save_json(
            manifest,
            staging / "history_manifest.json",
        )

        daily_update.verify_protected_hashes(
            protected
        )

        require(
            not directory.exists(),
            "Acquisition directory already exists.",
        )

        staging.rename(directory)

    print("Historical Parquet round-trip: PASSED")

    print("Isolated history publication: PASSED")

    print(f"Acquisition version: {directory}")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "On-demand acquisition of isolated "
            "experimental stock histories."
        )
    )

    parser.add_argument(
        "--snapshot-date",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--symbol",
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    heading("ON-DEMAND HISTORICAL DATA ACQUISITION")

    print(
        "Execution mode: "
        + (
            "EXECUTE"
            if args.execute
            else "DRY RUN"
        )
    )

    request = prepare_request(

        args.symbol,

        args.snapshot_date,

    )

    display_request(request)

    existing = verify_existing_acquisition(
        request
    )

    if existing:

        print(
            "\nON-DEMAND HISTORY: ALREADY AVAILABLE"
        )

        return

    if not args.execute:

        print("Historical download performed: NO")

        print("Original datasets modified: NO")

        print(
            "\nON-DEMAND HISTORY DRY RUN: COMPLETE"
        )

        return

    protected = (
        daily_update.capture_protected_hashes()
    )

    started = utc_now()

    try:

        history = acquire_history(
            request
        )

        heading("TRADING CALENDAR ASSESSMENT")

        (
            history,
            calendar_review,
            calendar_summary,
        ) = assess_calendar(
            history,
            request,
        )

        heading("CORPORATE ACTION AND VOLUME SCREENING")

        quality_summary = (
            assess_history_quality(history)
        )

        heading("ISOLATED HISTORY PUBLICATION")

        publish_acquisition(

            request,

            history,

            calendar_review,

            calendar_summary,

            quality_summary,

            started,

            protected,

        )

    finally:

        daily_update.verify_protected_hashes(
            protected
        )

    heading("FINAL SUMMARY")

    print(
        f"Acquired stock: "
        f"{request['identity']['symbol']}"
    )

    print(
        f"Historical observations: {len(history):,}"
    )

    print(
        f"First observed session: "
        f"{history['trading_date'].min().date()}"
    )

    print(
        f"Last observed session: "
        f"{history['trading_date'].max().date()}"
    )

    print(
        f"Complete calendar coverage: "
        f"{calendar_summary['calendar_complete']}"
    )

    print("Historical data stored: STAGING ONLY")

    print("Original research datasets: UNCHANGED")

    print("Cross-provider identity verification: PENDING")

    print("Official price reconciliation: PENDING")

    print("Feature generation: NOT PERFORMED")

    print("Model retraining: NOT PERFORMED")

    print("Production forecast approval: NOT GRANTED")

    print("Live forecasting: DISABLED")

    print(
        "\nON-DEMAND HISTORICAL ACQUISITION: PASSED"
    )


if __name__ == "__main__":
    main()