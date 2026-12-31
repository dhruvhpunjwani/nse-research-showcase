from pathlib import Path
from datetime import datetime, time
from zoneinfo import ZoneInfo
import argparse
import json

import numpy as np
import pandas as pd

from src.trading_calendar import (
    is_trading_session,
    previous_trading_session,
    next_trading_session,
)

from src.forecasting.forecast_engine import (
    load_forecasting_bundle,
    INFERENCE_PATH,
)

from src.evaluation.ensemble_experiments import (
    file_sha256,
    heading,
    require,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MARKET_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consolidated"
    / "daily_market_data.parquet"
)

FEATURE_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
    / "daily_features_full.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "forecasts"
    / "readiness"
)

MARKET_TIMEZONE = ZoneInfo(
    "Asia/Kolkata"
)

# Conservative operational cutoffs.
# These are application settings, not guarantees
# of exchange or data-provider publication times.

DATA_PUBLICATION_CUTOFF = time(
    18,
    30,
)

SAME_DAY_FORECAST_CUTOFF = time(
    9,
    0,
)

REQUIRED_INDICES = [
    "NIFTY50",
    "BANKNIFTY",
]


# ============================================================
# SESSION AND TIME UTILITIES
# ============================================================

def normalise_session(value):

    return pd.Timestamp(
        value
    ).date()


def get_expected_completed_session(
    current_time,
):

    local = current_time.astimezone(
        MARKET_TIMEZONE
    )

    today = local.date()

    if (
        is_trading_session(today)
        and local.time()
        >= DATA_PUBLICATION_CUTOFF
    ):

        expected = today

    else:

        expected = normalise_session(
            previous_trading_session(
                today
            )
        )

        require(
            expected < today,
            "Invalid previous trading session.",
        )

    require(
        is_trading_session(expected),
        "Expected date is not a trading session.",
    )

    return expected


def get_current_time(
    simulated_time=None,
):

    if simulated_time is None:

        return datetime.now(
            MARKET_TIMEZONE
        )

    parsed = datetime.fromisoformat(
        simulated_time
    )

    require(
        parsed.tzinfo is not None,
        "Simulated time must include a timezone.",
    )

    return parsed.astimezone(
        MARKET_TIMEZONE
    )


# ============================================================
# DATA INTEGRITY UTILITIES
# ============================================================

def get_source_hashes():

    return {
        path.name: file_sha256(path)

        for path in [
            MARKET_DATA_PATH,
            FEATURE_DATA_PATH,
            INFERENCE_PATH,
        ]
    }


def normalise_dates(frame):

    output = frame.copy()

    output["trading_date"] = (
        pd.to_datetime(
            output["trading_date"]
        )
        .astype("datetime64[ms]")
    )

    require(
        not output["trading_date"]
        .isna()
        .any(),
        "Missing trading dates.",
    )

    return output


def latest_dates(
    frame,
    tickers,
):

    selected = frame.loc[
        frame["ticker"].isin(tickers)
    ]

    dates = (
        selected.groupby("ticker")[
            "trading_date"
        ]
        .max()
        .reindex(tickers)
    )

    require(
        not dates.isna().any(),
        "Missing required instruments.",
    )

    return {
        str(ticker):
            str(value.date())

        for ticker, value
        in dates.items()
    }


# ============================================================
# MARKET DATA VALIDATION
# ============================================================

def load_market_data(
    expected_universe,
):

    columns = [
        "ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    market = pd.read_parquet(
        MARKET_DATA_PATH,
        columns=columns,
    )

    market = normalise_dates(
        market
    )

    required = (
        expected_universe
        + REQUIRED_INDICES
    )

    market = market.loc[
        market["ticker"].isin(required)
    ].copy()

    require(
        not market.duplicated([
            "ticker",
            "trading_date",
        ]).any(),
        "Duplicate market observations.",
    )

    dates = latest_dates(
        market,
        required,
    )

    print("Required securities:", len(expected_universe))
    print("Required indices:", len(REQUIRED_INDICES))
    print("Market instrument coverage: PASSED")
    print("Market duplicate validation: PASSED")

    return market, dates


# ============================================================
# FEATURE AND INFERENCE VALIDATION
# ============================================================

def load_feature_data(
    bundle,
):

    candidates = bundle[
        "preprocessor"
    ]["candidate_features"]

    columns = list(
        dict.fromkeys(
            [
                "ticker",
                "trading_date",
                "close",
            ]
            + list(candidates)
        )
    )

    features = pd.read_parquet(
        FEATURE_DATA_PATH,
        columns=columns,
    )

    features = normalise_dates(
        features
    )

    expected_universe = sorted(
        bundle["training_universe"]
    )

    features = features.loc[
        features["ticker"].isin(
            expected_universe
        )
    ].copy()

    require(
        not features.duplicated([
            "ticker",
            "trading_date",
        ]).any(),
        "Duplicate feature records.",
    )

    inference = pd.read_parquet(
        INFERENCE_PATH
    )

    inference = normalise_dates(
        inference
    )

    require(
        not any(
            column.startswith("target_")
            for column in inference.columns
        ),
        "Future targets in inference data.",
    )

    require(
        not inference.duplicated(
            ["ticker"]
        ).any(),
        "Duplicate inference tickers.",
    )

    require(
        set(inference["ticker"])
        == set(expected_universe),
        "Inference stock coverage mismatch.",
    )

    require(
        inference["trading_date"].nunique()
        == 1,
        "Mixed inference dates.",
    )

    require(
        set(columns).issubset(
            inference.columns
        ),
        "Missing inference features.",
    )

    snapshot_date = normalise_session(
        inference["trading_date"]
        .iloc[0]
    )

    feature_dates = latest_dates(
        features,
        expected_universe,
    )

    full_snapshot = (
        features.loc[
            features["trading_date"]
            == pd.Timestamp(snapshot_date)
        ]
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    inference = (
        inference
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    require(
        len(full_snapshot)
        == len(inference),
        "Feature snapshot row mismatch.",
    )

    pd.testing.assert_frame_equal(
        full_snapshot[
            ["ticker", "trading_date"]
        ],

        inference[
            ["ticker", "trading_date"]
        ],

        check_dtype=False,
        check_exact=True,
    )

    numeric_columns = [
        "close",
    ] + list(candidates)

    np.testing.assert_allclose(
        full_snapshot[
            numeric_columns
        ].to_numpy(dtype=float),

        inference[
            numeric_columns
        ].to_numpy(dtype=float),

        atol=1e-12,
        rtol=1e-10,
        equal_nan=True,
    )

    print("Feature source reconciliation: PASSED")
    print("Inference row alignment: PASSED")
    print("Raw feature consistency: PASSED")

    return (
        inference,
        snapshot_date,
        feature_dates,
    )


# ============================================================
# MARKET AND FEATURE RECONCILIATION
# ============================================================

def validate_market_snapshot(
    market,
    inference,
    snapshot_date,
):

    market_snapshot = market.loc[
        market["trading_date"]
        == pd.Timestamp(snapshot_date)
    ].copy()

    required = (
        inference["ticker"].tolist()
        + REQUIRED_INDICES
    )

    require(
        set(market_snapshot["ticker"])
        == set(required),
        "Incomplete market snapshot coverage.",
    )

    prices = market_snapshot[
        [
            "open",
            "high",
            "low",
            "close",
        ]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(prices).all(),
        "Missing market snapshot prices.",
    )

    require(
        (prices > 0).all(),
        "Nonpositive market snapshot prices.",
    )

    require(
        (
            (prices[:, 1] >= prices[:, 0])
            & (prices[:, 1] >= prices[:, 3])
            & (prices[:, 2] <= prices[:, 0])
            & (prices[:, 2] <= prices[:, 3])
            & (prices[:, 1] >= prices[:, 2])
        ).all(),
        "Invalid market snapshot OHLC.",
    )

    securities = (
        market_snapshot.loc[
            market_snapshot["ticker"].isin(
                inference["ticker"]
            )
        ]
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    require(
        securities["ticker"].tolist()
        == inference["ticker"].tolist(),
        "Market/inference ticker mismatch.",
    )

    volumes = securities[
        "volume"
    ].to_numpy(dtype=float)

    require(
        np.isfinite(volumes).all()
        and (volumes > 0).all(),
        "Invalid equity trading volume.",
    )

    np.testing.assert_allclose(
        securities["close"]
        .to_numpy(dtype=float),

        inference["close"]
        .to_numpy(dtype=float),

        atol=1e-8,
        rtol=1e-8,
    )

    print("Market snapshot coverage: PASSED")
    print("Market OHLC validation: PASSED")
    print("Equity volume validation: PASSED")
    print("Market/inference closing prices: PASSED")


# ============================================================
# FRESHNESS ASSESSMENT
# ============================================================

def assess_readiness(
    current_time,
    snapshot_date,
    market_dates,
    feature_dates,
):

    expected = (
        get_expected_completed_session(
            current_time
        )
    )

    forecast_session = (
        normalise_session(
            next_trading_session(
                snapshot_date
            )
        )
    )

    blockers = []

    if not is_trading_session(
        snapshot_date
    ):

        blockers.append(
            "Snapshot date is not a trading session."
        )

    if snapshot_date < expected:

        blockers.append(
            f"Stale inference snapshot: "
            f"{snapshot_date}; expected {expected}."
        )

    elif snapshot_date > expected:

        blockers.append(
            "Snapshot is newer than the accepted "
            "data publication cutoff."
        )

    stale_market = {
        ticker: date

        for ticker, date
        in market_dates.items()

        if date != str(expected)
    }

    stale_features = {
        ticker: date

        for ticker, date
        in feature_dates.items()

        if date != str(expected)
    }

    if stale_market:

        blockers.append(
            f"{len(stale_market)} market instruments "
            "do not match the expected session."
        )

    if stale_features:

        blockers.append(
            f"{len(stale_features)} feature histories "
            "do not match the expected session."
        )

    today = current_time.date()

    if forecast_session < today:

        blockers.append(
            "The forecast session has already passed."
        )

    elif (
        forecast_session == today
        and current_time.time()
        >= SAME_DAY_FORECAST_CUTOFF
    ):

        blockers.append(
            "The conservative same-day forecasting "
            "cutoff has passed."
        )

    status = (
        "DATA_READINESS_PASSED"
        if not blockers
        else "BLOCKED"
    )

    return {
        "status":
            status,

        "assessment_time_ist":
            current_time.isoformat(),

        "expected_completed_session":
            str(expected),

        "snapshot_date":
            str(snapshot_date),

        "snapshot_forecast_session":
            str(forecast_session),

        "market_instrument_dates":
            market_dates,

        "feature_dates":
            feature_dates,

        "stale_market_instruments":
            stale_market,

        "stale_feature_histories":
            stale_features,

        "blockers":
            blockers,

        "data_publication_cutoff_ist":
            DATA_PUBLICATION_CUTOFF.isoformat(),

        "same_day_forecast_cutoff_ist":
            SAME_DAY_FORECAST_CUTOFF.isoformat(),

        "data_ready":
            not blockers,

        "live_forecasting_enabled":
            False,

        "official_live_feed_verified":
            False,
    }


# ============================================================
# TRADING CALENDAR SELF-TEST
# ============================================================

def validate_readiness_logic(
    historical_session,
):

    previous = normalise_session(
        previous_trading_session(
            historical_session
        )
    )

    morning = datetime.combine(
        historical_session,
        time(8, 0),
        tzinfo=MARKET_TIMEZONE,
    )

    evening = datetime.combine(
        historical_session,
        time(19, 0),
        tzinfo=MARKET_TIMEZONE,
    )

    require(
        get_expected_completed_session(
            morning
        ) == previous,
        "Morning readiness logic failed.",
    )

    require(
        get_expected_completed_session(
            evening
        ) == historical_session,
        "Evening readiness logic failed.",
    )

    print(
        "Pre-cutoff session selection: PASSED"
    )

    print(
        "Post-cutoff session selection: PASSED"
    )


# ============================================================
# MAIN READINESS PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Forecast data readiness audit"
    )

    parser.add_argument(
        "--as-of",
        default=None,
        help=(
            "Optional simulated assessment time "
            "in ISO format with timezone."
        ),
    )

    args = parser.parse_args()

    current_time = get_current_time(
        args.as_of
    )

    heading("FORECAST DATA READINESS AUDIT")

    print(
        "Assessment time:",
        current_time.isoformat(),
    )

    print(
        "Simulated assessment:",
        args.as_of is not None,
    )

    original_hashes = get_source_hashes()

    (
        bundle,
        bundle_hash,
        _,
    ) = load_forecasting_bundle()

    expected_universe = sorted(
        bundle["training_universe"]
    )

    heading("MARKET DATA VALIDATION")

    market, market_dates = (
        load_market_data(
            expected_universe
        )
    )

    heading(
        "FEATURE AND INFERENCE RECONCILIATION"
    )

    (
        inference,
        snapshot_date,
        feature_dates,
    ) = load_feature_data(
        bundle
    )

    validate_market_snapshot(
        market,
        inference,
        snapshot_date,
    )

    heading("TRADING CALENDAR SELF-TEST")

    validate_readiness_logic(
        snapshot_date
    )

    heading("DATA FRESHNESS ASSESSMENT")

    report = assess_readiness(
        current_time,
        snapshot_date,
        market_dates,
        feature_dates,
    )

    print(
        "Expected latest completed session:",
        report["expected_completed_session"],
    )

    print(
        "Available inference snapshot:",
        report["snapshot_date"],
    )

    print(
        "Snapshot forecast session:",
        report["snapshot_forecast_session"],
    )

    print(
        "Data readiness status:",
        report["status"],
    )

    if report["blockers"]:

        print("\nBLOCKING CONDITIONS")

        for blocker in report["blockers"]:

            print("-", blocker)

    require(
        original_hashes
        == get_source_hashes(),
        "Readiness audit changed source data.",
    )

    report["source_hashes"] = (
        original_hashes
    )

    report["model_bundle_sha256"] = (
        bundle_hash
    )

    report["simulated_assessment"] = (
        args.as_of is not None
    )

    report["production_model_approved"] = False

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.as_of is None:

        filename = "latest_readiness.json"

    else:

        timestamp = current_time.strftime(
            "%Y%m%d_%H%M%S"
        )

        filename = (
            f"simulated_readiness_{timestamp}.json"
        )

    path = OUTPUT_DIR / filename

    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=4,
        )

    heading("FINAL SUMMARY")

    print("Market source integrity: PASSED")
    print("Feature reconciliation: PASSED")
    print("Inference reconciliation: PASSED")
    print("Trading calendar logic: PASSED")
    print("Original datasets: UNCHANGED")

    print(
        "Data freshness:",
        (
            "PASSED"
            if report["data_ready"]
            else "BLOCKED"
        ),
    )

    print("Live forecasting: DISABLED")

    print(
        f"Readiness report saved to: {path}"
    )

    print(
        "\nFORECAST DATA READINESS AUDIT: COMPLETE"
    )


if __name__ == "__main__":
    main()