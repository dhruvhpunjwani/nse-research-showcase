
from __future__ import annotations

import argparse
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
)

from src.ingestion.history_correction import (
    validate_version,
)

from src.features.expanded_features import (
    OUTPUT_DIR as EXPANDED_FEATURE_DIR,
)

from src.evaluation.unseen_stock_evaluation import (
    OUTPUT_DIR as UNSEEN_EVALUATION_DIR,
    load_expanded_features,
    load_frozen_model,
    verify_existing_evaluation,
)

from src.forecasting.forecast_engine import (
    PRICE_NAMES,
    PROBABILITY_COLUMNS,
    preprocess_inference,
    generate_benchmark_forecasts,
    generate_experimental_prices,
    generate_direction_probabilities,
    generate_experimental_intervals,
)

from src.ingestion.daily_pipeline import (
    capture_protected_hashes,
    verify_protected_hashes,
)

from src.trading_calendar import (
    next_trading_session,
)


# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = (
    PROCESSED
    / "forecasts"
    / "expanded_historical"
)

FORECAST_CLASSIFICATION = (
    "experimental_historical_demonstration"
)

OUTPUT_FILENAMES = [
    "expanded_forecast.csv",
    "expanded_forecast.parquet",
]


# ============================================================
# General utilities
# ============================================================

def protect_file(path, hashes):

    path = Path(path).resolve()

    hashes[str(path)] = file_sha256(path)


def protect_existing_forecasts(hashes):

    directories = [
        PROCESSED / "forecasts" / "prospective_shadow",
        PROCESSED / "forecasts" / "provenance",
        PROCESSED / "forecasts" / "historical_snapshots",
    ]

    count = 0

    for directory in directories:

        if not directory.exists():

            continue

        for path in sorted(directory.rglob("*")):

            if path.is_file():

                protect_file(path, hashes)

                count += 1

    print(f"Protected forecast archive files: {count}")


# ============================================================
# Unseen-stock evaluation dependency
# ============================================================

def validate_evaluation_dependency(
    symbol,
    feature_version,
    evaluation_version,
    bundle_hash,
    protected_hashes,
):

    heading("UNSEEN-STOCK EVALUATION DEPENDENCY")

    validate_version(evaluation_version)

    directory = (
        UNSEEN_EVALUATION_DIR
        / symbol
        / evaluation_version
    )

    manifest_path = (
        directory / "evaluation_manifest.json"
    )

    manifest = read_json(manifest_path)

    identity = manifest["version_identity"]

    require(
        version_id(identity) == evaluation_version,
        "Unseen-stock evaluation identity mismatch.",
    )

    require(
        identity["symbol"] == symbol,
        "Unseen-stock evaluation symbol mismatch.",
    )

    require(
        identity["expanded_feature_version"]
        == feature_version,
        "Evaluation feature version mismatch.",
    )

    require(
        identity["model_bundle_sha256"]
        == bundle_hash,
        "Evaluation model bundle mismatch.",
    )

    verify_existing_evaluation(
        directory,
        identity,
    )

    for field in [
        "chronology_validation_passed",
        "unseen_training_universe_verified",
        "market_median_fallback_used",
    ]:

        require(
            manifest[field] is True,
            f"Required evaluation check failed: {field}",
        )

    require(
        int(manifest["observations_evaluated"]) > 0,
        "No historical unseen-stock evaluation records.",
    )

    require(
        manifest["production_forecast_eligible"] is False,
        "Unexpected expanded production eligibility.",
    )

    require(
        manifest["expanded_universe_approved"] is False,
        "Unexpected expanded universe approval.",
    )

    protected_hashes.update(
        identity["input_hashes"]
    )

    protect_file(
        manifest_path,
        protected_hashes,
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        protected_hashes[
            str(directory / filename)
        ] = checksum

    verify_hashes(protected_hashes)

    print(f"Evaluation version: {evaluation_version}")

    print(
        "Retrospective observations evaluated: "
        f"{manifest['observations_evaluated']}"
    )

    print("Evaluation provenance: VERIFIED")
    print("Frozen model continuity: PASSED")
    print("Predictive superiority: NOT ESTABLISHED")
    print("Production forecast approval: NOT GRANTED")

    return manifest


# ============================================================
# Latest expanded inference observation
# ============================================================

def load_latest_inference(
    symbol,
    feature_version,
    historical_features,
    feature_manifest,
    candidates,
    selected,
    cutoff,
):

    heading("EXPANDED INFERENCE DATA VALIDATION")

    directory = (
        EXPANDED_FEATURE_DIR
        / symbol
        / feature_version
    )

    frame = pd.read_parquet(
        directory / "latest_features.parquet"
    )

    frame["trading_date"] = pd.to_datetime(
        frame["trading_date"],
        errors="raise",
    ).astype("datetime64[ms]")

    frame = frame.reset_index(drop=True)

    expected_columns = [
        "ticker",
        "trading_date",
        "close",
        *candidates,
    ]

    require(
        list(frame.columns) == expected_columns,
        "Expanded inference column contract mismatch.",
    )

    require(
        len(frame) == 1,
        "Expected exactly one expanded inference row.",
    )

    require(
        frame["ticker"].eq(symbol).all(),
        "Expanded inference symbol mismatch.",
    )

    as_of = pd.Timestamp(
        feature_manifest[
            "version_identity"
        ]["market_as_of"]
    )

    require(
        frame["trading_date"].eq(as_of).all(),
        "Expanded inference date mismatch.",
    )

    require(
        as_of >= cutoff,
        "Inference precedes model training "
        "or calibration cutoff.",
    )

    reference = historical_features.loc[
        historical_features["trading_date"].eq(as_of),
        expected_columns,
    ].copy().reset_index(drop=True)

    pd.testing.assert_frame_equal(
        frame,
        reference,
        check_dtype=True,
        check_exact=True,
    )

    numeric_input = frame[
        ["close", *candidates]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(numeric_input).all(),
        "Incomplete expanded inference features.",
    )

    require(
        frame["close"].gt(0).all(),
        "Invalid expanded stock reference price.",
    )

    forecast_session = pd.Timestamp(
        next_trading_session(as_of.date())
    )

    require(
        forecast_session > as_of,
        "Invalid expanded forecast session.",
    )

    print(f"Stock: {symbol}")
    print(f"Market data as of: {as_of.date()}")
    print(f"Forecast session: {forecast_session.date()}")
    print(f"Raw features: {len(candidates)}")
    print(f"Selected model features: {len(selected)}")

    print(
        "Reference closing price: "
        f"{float(frame['close'].iloc[0]):.2f}"
    )

    print("Inference feature contract: PASSED")
    print("Historical feature reconciliation: PASSED")
    print("Frozen model chronology: PASSED")
    print("Next trading-session alignment: PASSED")

    return frame, as_of, forecast_session


# ============================================================
# Expanded historical forecast generation
# ============================================================

def generate_expanded_forecast(
    frame,
    bundle,
    as_of,
    forecast_session,
):

    heading("FROZEN EXPANDED STOCK INFERENCE")

    X = preprocess_inference(
        frame,
        bundle,
    )

    benchmark_returns, benchmark_prices = (
        generate_benchmark_forecasts(
            frame,
            bundle,
        )
    )

    experimental_returns, experimental_prices = (
        generate_experimental_prices(
            frame,
            X,
            bundle,
            benchmark_returns,
        )
    )

    prior, experimental_probabilities = (
        generate_direction_probabilities(
            frame,
            X,
            bundle,
        )
    )

    intervals = generate_experimental_intervals(
        frame,
        bundle,
        benchmark_returns,
        experimental_returns,
    )

    result = pd.DataFrame({
        "ticker": frame["ticker"].tolist(),
        "data_as_of": [
            as_of.date().isoformat()
        ],
        "forecast_session": [
            forecast_session.date().isoformat()
        ],
        "reference_close": (
            frame["close"].to_numpy(dtype=float)
        ),
        "forecast_classification": [
            FORECAST_CLASSIFICATION
        ],
        "default_methodology": [
            "statistical_market_median_fallback"
        ],
        "ai_status": [
            "experimental"
        ],
        "interval_status": [
            "experimental_not_approved"
        ],
        "prospective_forecast": False,
        "prospective_performance_eligible": False,
        "production_forecast_eligible": False,
        "live_forecasting_enabled": False,
    })

    for index, target in enumerate(PRICE_NAMES):

        result[f"benchmark_{target}"] = (
            benchmark_prices[:, index]
        )

        result[f"benchmark_{target}_return"] = (
            benchmark_returns[:, index]
        )

        result[f"experimental_{target}"] = (
            experimental_prices[:, index]
        )

        result[f"experimental_{target}_return"] = (
            experimental_returns[:, index]
        )

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):

        result[f"benchmark_{column}"] = (
            prior[:, index]
        )

        result[f"experimental_{column}"] = (
            experimental_probabilities[:, index]
        )

    for column, values in intervals.items():

        result[column] = values

    return result


# ============================================================
# Output validation
# ============================================================

def validate_forecast(result):

    heading("EXPANDED FORECAST VALIDATION")

    require(
        len(result) == 1,
        "Unexpected expanded forecast row count.",
    )

    require(
        not result.duplicated([
            "ticker",
            "data_as_of",
            "forecast_session",
        ]).any(),
        "Duplicate expanded forecast.",
    )

    for prefix in [
        "benchmark",
        "experimental",
    ]:

        price_columns = [
            f"{prefix}_{target}"
            for target in PRICE_NAMES
        ]

        values = result[
            price_columns
        ].to_numpy(dtype=float)

        require(
            np.isfinite(values).all()
            and (values > 0).all(),
            f"Invalid {prefix} price forecast.",
        )

        row = result.iloc[0]

        require(
            row[f"{prefix}_high"] >= max(
                row[f"{prefix}_open"],
                row[f"{prefix}_low"],
                row[f"{prefix}_close"],
            ),
            f"Invalid {prefix} forecast high.",
        )

        require(
            row[f"{prefix}_low"] <= min(
                row[f"{prefix}_open"],
                row[f"{prefix}_high"],
                row[f"{prefix}_close"],
            ),
            f"Invalid {prefix} forecast low.",
        )

        probability_columns = [
            f"{prefix}_{column}"
            for column in PROBABILITY_COLUMNS
        ]

        probabilities = result[
            probability_columns
        ].to_numpy(dtype=float)

        require(
            np.isfinite(probabilities).all()
            and (probabilities >= 0).all()
            and (probabilities <= 1).all(),
            f"Invalid {prefix} probabilities.",
        )

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(len(result)),
            rtol=0,
            atol=1e-8,
        )

    for level in [80, 90]:

        for target in PRICE_NAMES:

            prefix = (
                f"experimental_nominal_{level}_{target}"
            )

            lower = result[
                f"{prefix}_lower"
            ].to_numpy(dtype=float)

            upper = result[
                f"{prefix}_upper"
            ].to_numpy(dtype=float)

            require(
                np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and (lower > 0).all()
                and (lower <= upper).all(),
                "Invalid experimental interval.",
            )

    for field in [
        "prospective_forecast",
        "prospective_performance_eligible",
        "production_forecast_eligible",
        "live_forecasting_enabled",
    ]:

        require(
            result[field].eq(False).all(),
            f"Unexpected forecast eligibility: {field}",
        )

    print("Forecast completeness: PASSED")
    print("OHLC consistency: PASSED")
    print("Probability consistency: PASSED")
    print("Experimental interval integrity: PASSED")
    print("Historical forecast isolation: PASSED")
    print("Prospective performance exclusion: PASSED")


# ============================================================
# Forecast display
# ============================================================

def print_forecast(result):

    heading("DEFAULT STATISTICAL FORECAST")

    columns = [
        "ticker",
        "reference_close",
        "benchmark_open",
        "benchmark_high",
        "benchmark_low",
        "benchmark_close",
    ]

    print(
        result[columns].round(4).to_string(
            index=False
        )
    )

    heading("EXPERIMENTAL AI FORECAST")

    columns = [
        "ticker",
        "experimental_open",
        "experimental_high",
        "experimental_low",
        "experimental_close",
    ]

    print(
        result[columns].round(4).to_string(
            index=False
        )
    )

    heading("EXPERIMENTAL DIRECTION PROBABILITIES")

    columns = [
        "ticker",
        *[
            f"experimental_{column}"
            for column in PROBABILITY_COLUMNS
        ],
    ]

    print(
        result[columns].round(4).to_string(
            index=False
        )
    )

    heading("EXPERIMENTAL NOMINAL 90% CLOSE RANGE")

    columns = [
        "ticker",
        "experimental_close",
        "experimental_nominal_90_close_lower",
        "experimental_nominal_90_close_upper",
    ]

    print(
        result[columns].round(4).to_string(
            index=False
        )
    )

    print("\nInterval reliability: NOT APPROVED")
    print("Forecast classification: HISTORICAL DEMONSTRATION")


# ============================================================
# Existing version verification
# ============================================================

def verify_existing_forecast(
    directory,
    identity,
):

    manifest = read_json(
        directory / "forecast_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Existing expanded forecast identity mismatch.",
    )

    require(
        manifest["version_id"] == directory.name,
        "Expanded forecast version mismatch.",
    )

    require(
        set(manifest["output_hashes"])
        == set(OUTPUT_FILENAMES),
        "Unexpected expanded forecast artifact inventory.",
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            file_sha256(directory / filename) == checksum,
            f"Expanded forecast artifact mismatch: {filename}",
        )

    for field in [
        "prospective_forecast",
        "prospective_performance_eligible",
        "production_forecast_eligible",
        "live_forecasting_enabled",
        "production_model_approved",
    ]:

        require(
            manifest[field] is False,
            f"Unexpected forecast manifest flag: {field}",
        )

    print("Existing expanded forecast: VERIFIED")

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
        "--feature-version",
        required=True,
    )

    parser.add_argument(
        "--evaluation-version",
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    symbol = args.symbol.strip().upper()

    heading("EXPERIMENTAL EXPANDED STOCK FORECASTING")

    print(f"Stock: {symbol}")

    print(
        "Execution mode: "
        + ("EXECUTE" if args.execute else "DRY RUN")
    )

    print(
        "Forecast scope: "
        "HISTORICAL DEMONSTRATION ONLY"
    )

    protected_hashes = {}

    project_hashes = capture_protected_hashes()

    protect_existing_forecasts(
        protected_hashes
    )

    (
        historical_features,
        feature_manifest,
        candidates,
        selected,
    ) = load_expanded_features(
        symbol,
        args.feature_version,
        protected_hashes,
    )

    bundle, bundle_hash, cutoff = load_frozen_model(
        symbol,
        candidates,
        selected,
        protected_hashes,
    )

    evaluation = validate_evaluation_dependency(
        symbol,
        args.feature_version,
        args.evaluation_version,
        bundle_hash,
        protected_hashes,
    )

    frame, as_of, forecast_session = (
        load_latest_inference(
            symbol,
            args.feature_version,
            historical_features,
            feature_manifest,
            candidates,
            selected,
            cutoff,
        )
    )

    protect_file(
        Path(__file__),
        protected_hashes,
    )

    identity = {
        "schema_version": 1,
        "symbol": symbol,
        "feature_version": args.feature_version,
        "evaluation_version": args.evaluation_version,
        "model_bundle_sha256": bundle_hash,
        "data_as_of": as_of.date().isoformat(),
        "forecast_session": (
            forecast_session.date().isoformat()
        ),
        "forecast_classification":
            FORECAST_CLASSIFICATION,
        "benchmark_methodology":
            "frozen_market_median_fallback",
        "input_hashes": protected_hashes,
    }

    identifier = version_id(identity)

    directory = OUTPUT_DIR / symbol / identifier

    heading("EXPANDED STOCK FORECAST PLAN")

    print(f"Forecast version: {identifier}")
    print(f"Forecast output directory: {directory}")

    print("Prospective archive registration: PROHIBITED")
    print("Model retraining: NOT PERFORMED")
    print("Model recalibration: NOT PERFORMED")
    print("Production approval: NOT GRANTED")

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    if directory.exists():

        verify_existing_forecast(
            directory,
            identity,
        )

        print("Duplicate expanded forecast: PREVENTED")

        print("\nEXPANDED FORECAST: ALREADY AVAILABLE")

        return

    if not args.execute:

        print("New forecasts generated: NO")
        print("New forecast files published: NO")
        print("Original forecasts: UNCHANGED")

        print("\nEXPANDED FORECAST DRY RUN: COMPLETE")

        return

    result = generate_expanded_forecast(
        frame,
        bundle,
        as_of,
        forecast_session,
    )

    validate_forecast(result)

    print_forecast(result)

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    heading("EXPANDED FORECAST PUBLICATION")

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="xf_",
        dir=directory.parent,
    ) as temporary:

        staging = Path(temporary) / "publish"

        staging.mkdir()

        csv_path = staging / "expanded_forecast.csv"

        parquet_path = (
            staging / "expanded_forecast.parquet"
        )

        result.to_csv(
            csv_path,
            index=False,
        )

        result.to_parquet(
            parquet_path,
            index=False,
        )

        restored = pd.read_parquet(
            parquet_path
        )

        pd.testing.assert_frame_equal(
            result,
            restored,
            check_dtype=True,
            check_exact=True,
        )

        print("Expanded forecast Parquet round-trip: PASSED")

        manifest = {
            "version_identity": identity,
            "version_id": identifier,
            "generated_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "forecast_observations": len(result),
            "output_hashes": {
                filename: file_sha256(
                    staging / filename
                )
                for filename in OUTPUT_FILENAMES
            },
            "unseen_stock_evaluation_completed": True,
            "frozen_preprocessing_passed": True,
            "frozen_model_inference_passed": True,
            "forecast_classification":
                FORECAST_CLASSIFICATION,
            "benchmark_market_fallback_used": True,
            "model_retraining_performed": False,
            "model_recalibration_performed": False,
            "statistical_superiority_established": False,
            "interval_reliability_approved": False,
            "prospective_forecast": False,
            "prospective_performance_eligible": False,
            "production_forecast_eligible": False,
            "production_model_approved": False,
            "live_forecasting_enabled": False,
        }

        write_json(
            staging / "forecast_manifest.json",
            manifest,
        )

        verify_hashes(protected_hashes)
        verify_protected_hashes(project_hashes)

        require(
            not directory.exists(),
            "Expanded forecast destination already exists.",
        )

        staging.rename(directory)

    verify_existing_forecast(
        directory,
        identity,
    )

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    heading("FINAL SUMMARY")

    print(f"Expanded stock forecast: {symbol}")
    print(f"Market data as of: {as_of.date()}")
    print(f"Forecast session: {forecast_session.date()}")

    print("Default methodology: STATISTICAL BENCHMARK")
    print("AI forecast status: EXPERIMENTAL")
    print("Prediction intervals: NOT APPROVED")
    print("Frozen market-median fallback: PASSED")
    print("Frozen model inference: PASSED")
    print("Unseen-stock evaluation dependency: PASSED")
    print("Original datasets: UNCHANGED")
    print("Original prospective forecasts: UNCHANGED")
    print("Prospective registry: NOT MODIFIED")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(f"Expanded forecast directory: {directory}")

    print("\nEXPANDED STOCK HISTORICAL FORECAST: PASSED")


if __name__ == "__main__":

    main()
