from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path

import pandas as pd

from src.ingestion import forecast_readiness as readiness

from src.ingestion.watchlist_manager import (
    DATABASE_PATH,
    read_watchlist,
)

from src.forecasting import shadow_forecasting as shadow

from src.forecasting import shadow_provenance as provenance

from src.forecasting import expanded_stock_forecast as expanded

from src.ingestion.on_demand_reconciliation import (
    require,
    read_json,
    file_sha256,
    version_id,
    verify_hashes,
    heading,
)

from src.trading_calendar import (
    next_trading_session,
)


# ============================================================
# Configuration
# ============================================================

PRICE_FIELDS = [
    "open",
    "high",
    "low",
    "close",
]

DIRECTIONS = [
    "bearish",
    "sideways",
    "bullish",
]

FORECAST_COLUMNS = [
    "reference_close",
    *[
        f"benchmark_{field}"
        for field in PRICE_FIELDS
    ],
    *[
        f"experimental_{field}"
        for field in PRICE_FIELDS
    ],
    *[
        f"experimental_probability_{direction}"
        for direction in DIRECTIONS
    ],
    "experimental_nominal_90_close_lower",
    "experimental_nominal_90_close_upper",
]

RESULT_COLUMNS = [
    "symbol",
    "provider_symbol",
    "official_isin",
    "readiness_status",
    "forecast_status",
    "forecast_classification",
    "data_as_of",
    "forecast_session",
    "forecast_version",
    "forecast_available",
    "prospective_forecast",
    "production_forecast_eligible",
    "live_forecasting_enabled",
    "message",
    *FORECAST_COLUMNS,
]


# ============================================================
# Utilities
# ============================================================

def normalize_symbol(symbol):

    return str(symbol).strip().upper()


def normalize_date(value):

    return pd.Timestamp(value).date()


def unique_symbols(symbols):

    return list(
        dict.fromkeys(
            normalize_symbol(symbol)
            for symbol in symbols
            if normalize_symbol(symbol)
        )
    )


def validate_symbol_path(symbol):

    require(
        bool(
            re.fullmatch(
                r"[A-Z0-9&._-]+",
                symbol,
            )
        ),
        f"Unsafe symbol path: {symbol}",
    )

    require(
        symbol not in {".", ".."}
        and ".." not in symbol,
        "Invalid symbol path.",
    )


def new_result(
    symbol,
    candidate=None,
):

    candidate = candidate or {}

    result = {
        "symbol": symbol,
        "provider_symbol": candidate.get(
            "provider_symbol", ""
        ),
        "official_isin": candidate.get(
            "official_isin", ""
        ),
        "readiness_status": candidate.get(
            "readiness_status",
            "not_in_current_catalogue",
        ),
        "forecast_status": "unavailable",
        "forecast_classification": "",
        "data_as_of": "",
        "forecast_session": "",
        "forecast_version": "",
        "forecast_available": False,
        "prospective_forecast": False,
        "production_forecast_eligible": False,
        "live_forecasting_enabled": False,
        "message": "",
    }

    for column in FORECAST_COLUMNS:

        result[column] = None

    return result


def unavailable(
    result,
    status,
    message,
):

    result["forecast_status"] = status
    result["message"] = message

    return result


def attach_forecast(
    result,
    row,
    classification,
    identifier,
    prospective,
):

    for column in FORECAST_COLUMNS:

        require(
            column in row.index,
            f"Missing forecast field: {column}",
        )

        value = float(row[column])

        require(
            pd.notna(value)
            and value not in {
                float("inf"),
                float("-inf"),
            },
            f"Invalid forecast value: {column}",
        )

        result[column] = value

    result["data_as_of"] = str(
        row["data_as_of"]
    )

    result["forecast_session"] = str(
        row["forecast_session"]
    )

    result["forecast_version"] = identifier

    result["forecast_classification"] = (
        classification
    )

    result["forecast_available"] = True

    result["prospective_forecast"] = prospective

    result["production_forecast_eligible"] = False

    result["live_forecasting_enabled"] = False

    return result


# ============================================================
# Watchlist selection
# ============================================================

def load_selection(
    symbols=None,
    use_watchlist=False,
):

    require(
        not (
            symbols is not None
            and use_watchlist
        ),
        "Choose explicit symbols or the saved watchlist.",
    )

    if symbols is not None:

        return (
            unique_symbols(symbols),
            None,
        )

    saved = read_watchlist(
        DATABASE_PATH
    )

    require(
        saved["symbol"].is_unique,
        "Duplicate saved watchlist symbols.",
    )

    provider_mapping = dict(
        zip(
            saved["symbol"],
            saved["provider_symbol"],
        )
    )

    return (
        saved["symbol"].tolist(),
        provider_mapping,
    )


# ============================================================
# Readiness and identity routing
# ============================================================

def initial_route(
    symbol,
    candidate,
    saved_mapping=None,
):

    if candidate is None:

        return "not_in_current_catalogue"

    if saved_mapping is not None:

        saved_provider = saved_mapping.get(
            symbol
        )

        if saved_provider != candidate[
            "provider_symbol"
        ]:

            return "saved_provider_mapping_changed"

    return candidate["readiness_status"]


# ============================================================
# Verified prospective shadow forecasts
# ============================================================

def load_verified_shadow(
    market_as_of,
    forecast_session,
):

    directory = (
        shadow.SHADOW_ARCHIVE_DIR
        / forecast_session.isoformat()
    )

    snapshot = (
        provenance.PROVENANCE_DIR
        / forecast_session.isoformat()
    )

    if not directory.is_dir():

        return None, "shadow_archive_missing"

    if not snapshot.is_dir():

        return None, "shadow_provenance_missing"

    receipt = provenance.verify_provenance_snapshot(
        snapshot,
        forecast_session,
    )

    manifest_path = (
        directory / "shadow_manifest.json"
    )

    require(
        file_sha256(manifest_path)
        == receipt["shadow_manifest_sha256"],
        "Original shadow manifest differs from preserved evidence.",
    )

    manifest = read_json(
        manifest_path
    )

    shadow.validate_manifest_restrictions(
        manifest
    )

    require(
        manifest["forecast_mode"]
        == "prospective_shadow",
        "Incorrect shadow classification.",
    )

    require(
        manifest["prospective_forecast"] is True,
        "Prospective classification missing.",
    )

    require(
        manifest["performance_eligible"] is False,
        "Unexpected automatic performance eligibility.",
    )

    require(
        manifest["data_as_of"]
        == market_as_of.isoformat(),
        "Shadow archive market date mismatch.",
    )

    require(
        manifest["forecast_session"]
        == forecast_session.isoformat(),
        "Shadow archive session mismatch.",
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            file_sha256(directory / filename)
            == checksum,
            f"Shadow forecast checksum mismatch: {filename}",
        )

    forecasts = pd.read_parquet(
        directory / "shadow_forecasts.parquet"
    )

    require(
        len(forecasts)
        == manifest["records"],
        "Archived forecast record count mismatch.",
    )

    require(
        forecasts["ticker"].is_unique,
        "Duplicate archived ticker.",
    )

    require(
        forecasts["ticker"].tolist()
        == manifest["tickers"],
        "Archived ticker inventory mismatch.",
    )

    # Use the original preserved inference dataset,
    # not potentially modified working features.

    inference_relative = (
        "data/processed/operational/"
        f"feature_versions/{market_as_of}/"
        "latest_features.parquet"
    )

    require(
        inference_relative
        in receipt["source_inventory"],
        "Preserved inference dataset unavailable.",
    )

    inference_path = (
        snapshot / "files" / inference_relative
    )

    frame = pd.read_parquet(
        inference_path
    )

    require(
        frame["ticker"].is_unique,
        "Duplicate preserved inference ticker.",
    )

    frame = (
        frame.set_index("ticker")
        .loc[manifest["tickers"]]
        .reset_index()
    )

    generated_at = shadow.validate_shadow_forecasts(
        forecasts,
        frame,
        market_as_of,
        forecast_session,
        manifest["model_bundle_sha256"],
    )

    archive_time = shadow.validate_forecast_timestamp(
        manifest["archive_created_at_utc"],
        market_as_of,
        forecast_session,
    )

    require(
        archive_time >= generated_at,
        "Archive predates generated forecasts.",
    )

    print(
        "Watchlist shadow forecast evidence: VERIFIED"
    )

    return forecasts, "verified"


# ============================================================
# Expanded forecast security identity
# ============================================================

def validate_expanded_security_identity(
    candidate,
    input_hashes,
):

    # The acquisition evidence must be linked through
    # the existing forecast's recorded dependencies.

    acquisition_manifests = [
        Path(path)
        for path in input_hashes
        if Path(path).name == "history_manifest.json"
    ]

    matching = []

    for path in acquisition_manifests:

        manifest = read_json(path)

        identity = manifest["version_identity"]

        if identity.get("symbol") != candidate[
            "symbol"
        ]:

            continue

        matching.append(identity)

    require(
        bool(matching),
        "Linked historical acquisition identity unavailable.",
    )

    for identity in matching:

        require(
            bool(candidate["official_isin"]),
            "Current official ISIN unavailable.",
        )

        require(
            identity["expected_official_isin"]
            == candidate["official_isin"],
            "Historical security ISIN mismatch.",
        )

        require(
            identity["global_datafeeds_symbol"]
            == candidate["provider_symbol"],
            "Historical provider mapping mismatch.",
        )

        require(
            identity["provider_ticker"]
            == candidate["yahoo_candidate"],
            "Historical Yahoo symbol mismatch.",
        )

    print(
        "Expanded historical security identity: VERIFIED"
    )


# ============================================================
# Verified expanded historical forecasts
# ============================================================

def load_verified_expanded(
    candidate,
    market_as_of,
    forecast_session,
):

    symbol = candidate["symbol"]

    validate_symbol_path(symbol)

    stock_directory = (
        expanded.OUTPUT_DIR / symbol
    )

    if not stock_directory.is_dir():

        return None, None, "expanded_forecast_missing"

    matching = []

    stale_found = False

    for directory in sorted(
        stock_directory.iterdir()
    ):

        if not directory.is_dir():

            continue

        # Ignore temporary publication directories.

        if not re.fullmatch(
            r"[0-9a-f]{16}",
            directory.name,
        ):

            continue

        manifest_path = (
            directory / "forecast_manifest.json"
        )

        require(
            manifest_path.is_file(),
            f"Incomplete forecast version: {directory.name}",
        )

        manifest = read_json(
            manifest_path
        )

        identity = manifest["version_identity"]

        require(
            version_id(identity) == directory.name,
            "Expanded forecast identity mismatch.",
        )

        require(
            identity["symbol"] == symbol,
            "Expanded forecast symbol mismatch.",
        )

        if (
            identity["data_as_of"]
            != market_as_of.isoformat()
            or identity["forecast_session"]
            != forecast_session.isoformat()
        ):

            stale_found = True

            continue

        matching.append(
            (directory, manifest)
        )

    if not matching:

        if stale_found:

            return (
                None,
                None,
                "expanded_forecast_stale",
            )

        return (
            None,
            None,
            "expanded_forecast_missing",
        )

    require(
        len(matching) == 1,
        "Multiple matching expanded forecast versions. "
        "Explicit version review required.",
    )

    directory, manifest = matching[0]

    identity = manifest["version_identity"]

    expanded.verify_existing_forecast(
        directory,
        identity,
    )

    require(
        manifest["forecast_classification"]
        == expanded.FORECAST_CLASSIFICATION,
        "Incorrect historical forecast classification.",
    )

    require(
        identity["forecast_classification"]
        == expanded.FORECAST_CLASSIFICATION,
        "Expanded forecast identity classification mismatch.",
    )

    for field in [
        "unseen_stock_evaluation_completed",
        "frozen_preprocessing_passed",
        "frozen_model_inference_passed",
        "benchmark_market_fallback_used",
    ]:

        require(
            manifest[field] is True,
            f"Required expanded forecast check failed: {field}",
        )

    require(
        manifest["interval_reliability_approved"]
        is False,
        "Unexpected interval approval.",
    )

    input_hashes = identity["input_hashes"]

    verify_hashes(input_hashes)

    validate_expanded_security_identity(
        candidate,
        input_hashes,
    )

    # Verify that the evaluation used the same
    # feature version and frozen model.

    protected_hashes = {}

    expanded.validate_evaluation_dependency(
        symbol,
        identity["feature_version"],
        identity["evaluation_version"],
        identity["model_bundle_sha256"],
        protected_hashes,
    )

    forecasts = pd.read_parquet(
        directory / "expanded_forecast.parquet"
    )

    require(
        len(forecasts) == 1,
        "Expected one expanded forecast.",
    )

    require(
        manifest["forecast_observations"] == 1,
        "Expanded forecast manifest count mismatch.",
    )

    require(
        forecasts["ticker"].eq(symbol).all(),
        "Expanded forecast ticker mismatch.",
    )

    require(
        forecasts["data_as_of"].eq(
            market_as_of.isoformat()
        ).all(),
        "Expanded forecast source date mismatch.",
    )

    require(
        forecasts["forecast_session"].eq(
            forecast_session.isoformat()
        ).all(),
        "Expanded forecast session mismatch.",
    )

    require(
        forecasts["forecast_classification"].eq(
            expanded.FORECAST_CLASSIFICATION
        ).all(),
        "Expanded forecast row classification mismatch.",
    )

    expanded.validate_forecast(
        forecasts
    )

    feature_path = (
        expanded.EXPANDED_FEATURE_DIR
        / symbol
        / identity["feature_version"]
        / "latest_features.parquet"
    )

    frame = pd.read_parquet(
        feature_path
    )

    require(
        len(frame) == 1,
        "Unexpected expanded inference count.",
    )

    require(
        frame["ticker"].eq(symbol).all(),
        "Expanded inference ticker mismatch.",
    )

    require(
        normalize_date(
            frame.iloc[0]["trading_date"]
        ) == market_as_of,
        "Expanded inference market date mismatch.",
    )

    require(
        float(frame.iloc[0]["close"])
        == float(
            forecasts.iloc[0]["reference_close"]
        ),
        "Expanded reference closing price mismatch.",
    )

    verify_hashes(input_hashes)

    print(
        "Watchlist expanded forecast evidence: VERIFIED"
    )

    return (
        forecasts.iloc[0],
        directory.name,
        "verified",
    )


# ============================================================
# Main watchlist dispatch
# ============================================================

def dispatch_watchlist(
    snapshot_date,
    symbols=None,
    use_watchlist=False,
):

    heading("SECURITY MASTER VALIDATION")

    candidates, master_version = (
        readiness.load_current_security_master(
            snapshot_date
        )
    )

    heading("MARKET DATA READINESS")

    market = readiness.inspect_market_history()

    latest = normalize_date(
        market["latest_market_date"]
    )

    expected = normalize_date(
        market["expected_market_date"]
    )

    forecast_session = normalize_date(
        next_trading_session(latest)
    )

    current = latest == expected

    inventory = (
        readiness.build_readiness_inventory(
            candidates,
            market,
        )
    )

    indexed = (
        inventory.set_index(
            "symbol",
            drop=False,
        )
        .to_dict(orient="index")
    )

    selected, saved_mapping = load_selection(
        symbols,
        use_watchlist,
    )

    heading("WATCHLIST FORECAST DISPATCH")

    print(f"Security master version: {master_version}")
    print(f"Selected stocks: {len(selected)}")
    print(f"Latest market version: {latest}")
    print(f"Expected market version: {expected}")
    print(f"Forecast session: {forecast_session}")

    print(
        "Market freshness: "
        + ("CURRENT" if current else "STALE")
    )

    results = []

    shadow_frame = None

    shadow_attempted = False

    shadow_status = ""

    shadow_error = None

    for symbol in selected:

        print("\n" + "-" * 65)
        print(f"Processing: {symbol}")

        candidate = indexed.get(symbol)

        result = new_result(
            symbol,
            candidate,
        )

        route = initial_route(
            symbol,
            candidate,
            saved_mapping,
        )

        result["readiness_status"] = route

        if route not in {
            "existing_research_pilot_experimental",
            "historical_data_acquisition_required",
            "historical_feature_and_model_review_required",
        }:

            results.append(
                unavailable(
                    result,
                    route,
                    "Security identity or readiness "
                    "does not currently permit forecasting.",
                )
            )

            continue

        if not current:

            results.append(
                unavailable(
                    result,
                    "market_data_stale",
                    "Update and validate required market data.",
                )
            )

            continue

        try:

            if route == (
                "existing_research_pilot_experimental"
            ):

                if not shadow_attempted:

                    shadow_attempted = True

                    try:

                        (
                            shadow_frame,
                            shadow_status,
                        ) = load_verified_shadow(
                            latest,
                            forecast_session,
                        )

                    except (
                        RuntimeError,
                        ValueError,
                        KeyError,
                        AssertionError,
                        OSError,
                        TypeError,
                    ) as error:

                        shadow_error = str(error)

                require(
                    shadow_error is None,
                    (
                        "Shadow verification failed: "
                        f"{shadow_error}"
                    ),
                )

                if shadow_frame is None:

                    results.append(
                        unavailable(
                            result,
                            shadow_status,
                            "Verified prospective archive "
                            "is not available.",
                        )
                    )

                    continue

                matching = shadow_frame.loc[
                    shadow_frame["ticker"].eq(
                        symbol
                    )
                ]

                require(
                    len(matching) <= 1,
                    "Duplicate shadow ticker.",
                )

                if matching.empty:

                    results.append(
                        unavailable(
                            result,
                            "ticker_not_in_shadow_archive",
                            "Selected stock has no archived "
                            "forecast for this session.",
                        )
                    )

                    continue

                attach_forecast(
                    result,
                    matching.iloc[0],
                    "prospective_shadow",
                    forecast_session.isoformat(),
                    prospective=True,
                )

                result["forecast_status"] = (
                    "archived_shadow_available"
                )

                result["message"] = (
                    "Experimental archived forecast; "
                    "statistical benchmark is the default."
                )

            else:

                row, identifier, status = (
                    load_verified_expanded(
                        candidate,
                        latest,
                        forecast_session,
                    )
                )

                if row is None:

                    if status == (
                        "expanded_forecast_stale"
                    ):

                        final_status = status

                        message = (
                            "Expanded stock data and "
                            "forecast require updating."
                        )

                    else:

                        validate_symbol_path(symbol)

                        acquired_directory = (
                            expanded.PROCESSED
                            / "operational"
                            / "stock_history"
                            / symbol
                        )

                        staged_history_exists = (
                            acquired_directory.is_dir()
                            and any(
                                acquired_directory.glob(
                                    "*/history_manifest.json"
                                )
                            )
                        )

                        if staged_history_exists:

                            final_status = (
                                "onboarding_review_required"
                            )

                            message = (
                                "Staged historical artifacts "
                                "exist; remaining validation "
                                "and forecasting stages "
                                "must be reviewed."
                            )

                        else:

                            final_status = route

                            message = (
                                "Complete required historical "
                                "onboarding stages."
                            )

                    results.append(
                        unavailable(
                            result,
                            final_status,
                            message,
                        )
                    )

                    continue

                attach_forecast(
                    result,
                    row,
                    expanded.FORECAST_CLASSIFICATION,
                    identifier,
                    prospective=False,
                )

                result["forecast_status"] = (
                    "expanded_historical_demo_available"
                )

                result["message"] = (
                    "Historical demonstration only; "
                    "not prospective or production eligible."
                )

        except (
            RuntimeError,
            ValueError,
            KeyError,
            AssertionError,
            OSError,
            TypeError,
        ) as error:

            # Fail closed. Do not accidentally expose
            # partially validated forecast values.

            result = new_result(
                symbol,
                candidate,
            )

            result["readiness_status"] = route

            unavailable(
                result,
                "forecast_integrity_review_required",
                str(error),
            )

        results.append(result)

    result_frame = pd.DataFrame(
        results,
        columns=RESULT_COLUMNS,
    )

    validate_dispatch_results(
        result_frame,
        selected,
        current,
    )

    return result_frame


# ============================================================
# Dispatcher output validation
# ============================================================

def validate_dispatch_results(
    frame,
    selected,
    current,
):

    require(
        len(frame) == len(selected),
        "Dispatch selection count mismatch.",
    )

    require(
        frame["symbol"].tolist() == selected,
        "Dispatch selection ordering mismatch.",
    )

    require(
        frame["symbol"].is_unique,
        "Duplicate dispatched symbol.",
    )

    require(
        not frame[
            "production_forecast_eligible"
        ].any(),
        "Unexpected production forecasting eligibility.",
    )

    require(
        not frame[
            "live_forecasting_enabled"
        ].any(),
        "Unexpected live forecasting approval.",
    )

    available = frame[
        "forecast_available"
    ].eq(True)

    require(
        frame.loc[
            ~available,
            FORECAST_COLUMNS,
        ].isna().all().all(),
        "Unavailable forecast contains prediction values.",
    )

    require(
        frame.loc[
            available,
            FORECAST_COLUMNS,
        ].notna().all().all(),
        "Available forecast is incomplete.",
    )

    if not current:

        require(
            not available.any(),
            "Stale market forecast incorrectly exposed.",
        )

    historical = frame[
        "forecast_classification"
    ].eq(
        expanded.FORECAST_CLASSIFICATION
    )

    require(
        not frame.loc[
            historical,
            "prospective_forecast",
        ].any(),
        "Historical demonstrations classified "
        "as prospective forecasts.",
    )

    prospective = frame[
        "prospective_forecast"
    ].eq(True)

    require(
        frame.loc[
            prospective,
            "forecast_classification",
        ].eq(
            "prospective_shadow"
        ).all(),
        "Invalid prospective classification.",
    )

    print("Selection preservation: PASSED")
    print("Unavailable forecast isolation: PASSED")
    print("Forecast classification isolation: PASSED")
    print("Production approval restrictions: PASSED")


# ============================================================
# Isolated self-tests
# ============================================================

def run_self_tests():

    require(
        unique_symbols([
            "reliance",
            " RELIANCE ",
            "M&M",
        ]) == [
            "RELIANCE",
            "M&M",
        ],
        "Symbol normalization self-test failed.",
    )

    candidate = {
        "symbol": "TEST",
        "provider_symbol": "TEST.NSE",
        "readiness_status":
            "historical_data_acquisition_required",
    }

    require(
        initial_route(
            "TEST",
            None,
        ) == "not_in_current_catalogue",
        "Unknown symbol test failed.",
    )

    require(
        initial_route(
            "TEST",
            candidate,
            {"TEST": "OLD.NSE"},
        ) == "saved_provider_mapping_changed",
        "Changed mapping test failed.",
    )

    require(
        initial_route(
            "TEST",
            candidate,
            {"TEST": "TEST.NSE"},
        ) == "historical_data_acquisition_required",
        "Readiness routing test failed.",
    )

    empty_result = new_result(
        "TEST",
        candidate,
    )

    require(
        not empty_result["forecast_available"],
        "Unavailable forecast test failed.",
    )

    require(
        all(
            empty_result[column] is None
            for column in FORECAST_COLUMNS
        ),
        "Unavailable forecast isolation failed.",
    )

    try:

        validate_symbol_path("../TEST")

    except RuntimeError:

        pass

    else:

        raise RuntimeError(
            "Unsafe symbol path test failed."
        )

    validate_symbol_path("M&M")

    print("Symbol normalization: PASSED")
    print("Unknown symbol protection: PASSED")
    print("Changed mapping isolation: PASSED")
    print("Readiness routing: PASSED")
    print("Missing forecast isolation: PASSED")
    print("Unsafe path protection: PASSED")


# ============================================================
# Report presentation
# ============================================================

def display_results(frame):

    heading("WATCHLIST OVERVIEW")

    if frame.empty:

        print(
            "Saved watchlist is empty. "
            "No forecasts requested."
        )

        return

    print(
        frame[
            [
                "symbol",
                "readiness_status",
                "forecast_status",
                "forecast_available",
            ]
        ].to_string(index=False)
    )

    available = frame.loc[
        frame["forecast_available"].eq(True)
    ]

    heading("DEFAULT STATISTICAL FORECASTS")

    if available.empty:

        print("No verified forecasts available.")

    else:

        print(
            available[
                [
                    "symbol",
                    "forecast_classification",
                    "data_as_of",
                    "forecast_session",
                    "reference_close",
                    "benchmark_open",
                    "benchmark_high",
                    "benchmark_low",
                    "benchmark_close",
                ]
            ].round(4).to_string(index=False)
        )

        heading("EXPERIMENTAL AI FORECASTS")

        print(
            available[
                [
                    "symbol",
                    "experimental_open",
                    "experimental_high",
                    "experimental_low",
                    "experimental_close",
                ]
            ].round(4).to_string(index=False)
        )

        heading("EXPERIMENTAL DIRECTION PROBABILITIES")

        print(
            available[
                [
                    "symbol",
                    *[
                        f"experimental_probability_{direction}"
                        for direction in DIRECTIONS
                    ],
                ]
            ].round(6).to_string(index=False)
        )

    heading("STOCK-SPECIFIC STATUS MESSAGES")

    for record in frame.to_dict(
        orient="records"
    ):

        print(
            f"{record['symbol']}: "
            f"{record['message']}"
        )


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Read-only dynamic watchlist "
            "forecast dispatcher."
        )
    )

    parser.add_argument(
        "--snapshot-date",
        type=date.fromisoformat,
        required=True,
    )

    selection = (
        parser.add_mutually_exclusive_group()
    )

    selection.add_argument(
        "--symbols",
        nargs="+",
    )

    selection.add_argument(
        "--watchlist",
        action="store_true",
    )

    args = parser.parse_args()

    heading("DYNAMIC WATCHLIST FORECAST DISPATCHER")

    print("Execution mode: READ ONLY")

    heading("DISPATCHER SELF-TESTS")

    run_self_tests()

    frame = dispatch_watchlist(
        snapshot_date=args.snapshot_date,
        symbols=args.symbols,
        use_watchlist=args.watchlist,
    )

    display_results(frame)

    heading("FINAL SUMMARY")

    print(f"Selected stocks: {len(frame)}")

    print(
        "Verified forecasts available: "
        f"{frame['forecast_available'].sum()}"
    )

    print(
        "Archived prospective forecasts: "
        f"{frame['prospective_forecast'].sum()}"
    )

    print(
        "Expanded historical demonstrations: "
        f"{frame['forecast_classification'].eq(expanded.FORECAST_CLASSIFICATION).sum()}"
    )

    review_count = int(
        frame["forecast_status"].eq(
            "forecast_integrity_review_required"
        ).sum()
    )

    print(
        "Forecast integrity reviews required: "
        f"{review_count}"
    )

    print("New forecasts generated: NO")
    print("Watchlist modified: NO")
    print("Market datasets modified: NO")
    print("Original forecasts modified: NO")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    if review_count:

        print(
            "\nWATCHLIST FORECAST DISPATCH: "
            "INTEGRITY REVIEW REQUIRED"
        )

        raise SystemExit(1)

    print(
        "\nDYNAMIC WATCHLIST FORECAST "
        "DISPATCHER: PASSED"
    )


if __name__ == "__main__":

    main()
    