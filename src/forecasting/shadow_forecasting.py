"""
Prospective experimental shadow forecasting.

Uses verified operational feature versions and frozen,
independently evaluated model configurations.

No model retraining, production forecasting or live
trading functionality is enabled.

The historical forecasting archive remains unchanged.
"""

from __future__ import annotations

import argparse
import json
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting import forecast_engine as engine

from src.forecasting.data_readiness import (
    MARKET_TIMEZONE,
    REQUIRED_INDICES,
    SAME_DAY_FORECAST_CUTOFF,
    normalise_dates,
    latest_dates,
    validate_market_snapshot,
    assess_readiness,
)

from src.features.operational_features import (
    file_sha256,
    require,
    verify_source_hashes,
)

from src.trading_calendar import (
    is_trading_session,
    next_trading_session,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

MARKET_VERSION_DIR = (
    PROCESSED_DIR
    / "operational"
    / "market_versions"
)

FEATURE_VERSION_DIR = (
    PROCESSED_DIR
    / "operational"
    / "feature_versions"
)

SHADOW_ARCHIVE_DIR = (
    PROCESSED_DIR
    / "forecasts"
    / "prospective_shadow"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

DIRECTION_NAMES = [
    "bearish",
    "sideways",
    "bullish",
]

SCHEMA_VERSION = 1


def heading(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def utc_now():
    return datetime.now(
        timezone.utc
    )


def local_now():
    return datetime.now(
        MARKET_TIMEZONE
    )


def load_json(path):
    with Path(path).open(
        encoding="utf-8-sig"
    ) as file:
        return json.load(file)


def save_json(data, path):
    Path(path).write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def relative_path(path):
    return Path(path).resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()


def capture_hashes(paths):
    return {
        relative_path(path): file_sha256(path)
        for path in paths
    }


def validate_manifest_restrictions(manifest):
    require(
        manifest["production_model_approved"]
        is False,
        "Unexpected production model approval.",
    )

    require(
        manifest["production_ingestion_approved"]
        is False,
        "Unexpected production ingestion approval.",
    )

    require(
        manifest["live_forecasting_enabled"]
        is False,
        "Unexpected live forecasting approval.",
    )


def load_operational_sources(as_of):
    heading("OPERATIONAL SOURCE PROVENANCE")

    market_dir = (
        MARKET_VERSION_DIR
        / as_of.isoformat()
    )

    feature_dir = (
        FEATURE_VERSION_DIR
        / as_of.isoformat()
    )

    paths = {
        "market": (
            market_dir
            / "daily_market_data.parquet"
        ),
        "market_manifest": (
            market_dir
            / "market_version_manifest.json"
        ),
        "features": (
            feature_dir
            / "daily_features_full.parquet"
        ),
        "inference": (
            feature_dir
            / "latest_features.parquet"
        ),
        "feature_manifest": (
            feature_dir
            / "operational_feature_manifest.json"
        ),
    }

    market_manifest = load_json(
        paths["market_manifest"]
    )

    feature_manifest = load_json(
        paths["feature_manifest"]
    )

    validate_manifest_restrictions(
        market_manifest
    )

    validate_manifest_restrictions(
        feature_manifest
    )

    require(
        market_manifest[
            "three_source_validation_passed"
        ] is True,
        "Market data reference checks are incomplete.",
    )

    require(
        market_manifest[
            "original_observations_preserved"
        ] is True,
        "Original market history preservation failed.",
    )

    require(
        feature_manifest[
            "historical_features_exactly_preserved"
        ] is True,
        "Historical feature consistency not confirmed.",
    )

    require(
        feature_manifest[
            "original_inference_reproduced"
        ] is True,
        "Original inference reproduction not confirmed.",
    )

    require(
        feature_manifest[
            "future_truncation_validation_passed"
        ] is True,
        "Future truncation validation is incomplete.",
    )

    require(
        feature_manifest["targets_generated"]
        is False,
        "Operational feature version contains targets.",
    )

    require(
        feature_manifest[
            "inference_target_exclusion"
        ] is True,
        "Inference target isolation not confirmed.",
    )

    expected_date = as_of.isoformat()

    require(
        market_manifest[
            "latest_trading_date"
        ] == expected_date,
        "Market manifest date mismatch.",
    )

    require(
        feature_manifest[
            "latest_feature_date"
        ] == expected_date,
        "Feature manifest date mismatch.",
    )

    market_hash = file_sha256(
        paths["market"]
    )

    require(
        market_hash
        == market_manifest["market_dataset_sha256"],
        "Market version checksum mismatch.",
    )

    require(
        market_hash
        == feature_manifest["market_dataset_sha256"],
        "Feature version uses a different market dataset.",
    )

    for key in [
        "features",
        "inference",
    ]:
        path = paths[key]

        require(
            file_sha256(path)
            == feature_manifest["output_hashes"][
                path.name
            ],
            f"Operational source checksum mismatch: {key}",
        )

    verify_source_hashes(
        market_manifest[
            "version_identity"
        ]["source_hashes"]
    )

    verify_source_hashes(
        feature_manifest[
            "version_identity"
        ]["source_hashes"]
    )

    for manifest in [
        market_manifest,
        feature_manifest,
    ]:
        created = pd.Timestamp(
            manifest["created_at_utc"]
        )

        require(
            created.tzinfo is not None,
            "Source creation timestamp must include timezone.",
        )

        require(
            created <= pd.Timestamp(utc_now()),
            "Operational source has a future timestamp.",
        )

    print("Market dataset checksum: VERIFIED")
    print("Operational feature checksum: VERIFIED")
    print("Operational inference checksum: VERIFIED")
    print("Three-source market provenance: VERIFIED")
    print("Frozen research provenance: VERIFIED")
    print("Feature validation provenance: VERIFIED")
    print("Production approval: NOT GRANTED")

    return (
        paths,
        market_manifest,
        feature_manifest,
    )


def load_validated_inference(
    paths,
    bundle,
    market_manifest,
    feature_manifest,
    as_of,
):
    heading("OPERATIONAL INFERENCE VALIDATION")

    candidates = bundle[
        "preprocessor"
    ]["candidate_features"]

    require(
        list(candidates)
        == feature_manifest["candidate_features"],
        "Operational candidate features differ from model.",
    )

    require(
        len(candidates)
        == feature_manifest["candidate_feature_count"],
        "Operational feature count mismatch.",
    )

    required_columns = [
        "ticker",
        "trading_date",
        "close",
        *candidates,
    ]

    frame = normalise_dates(
        pd.read_parquet(
            paths["inference"]
        )
    )

    frame = (
        frame
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    expected_universe = sorted(
        bundle["training_universe"]
    )

    require(
        not frame.empty,
        "Operational inference dataset is empty.",
    )

    require(
        len(frame)
        == feature_manifest["inference_observations"],
        "Inference observation count mismatch.",
    )

    require(
        list(frame.columns)
        == required_columns,
        "Operational inference schema mismatch.",
    )

    require(
        frame["ticker"].is_unique,
        "Duplicate inference tickers.",
    )

    require(
        frame["ticker"].tolist()
        == expected_universe,
        "Inference universe differs from frozen model.",
    )

    require(
        frame["ticker"].tolist()
        == feature_manifest["inference_tickers"],
        "Inference manifest ticker mismatch.",
    )

    require(
        frame["trading_date"].eq(
            pd.Timestamp(as_of)
        ).all(),
        "Inference date mismatch.",
    )

    require(
        not any(
            column.startswith("target_")
            for column in frame.columns
        ),
        "Prediction targets detected in inference data.",
    )

    require(
        np.isfinite(
            frame[
                ["close", *candidates]
            ].to_numpy(dtype=float)
        ).all(),
        "Missing or infinite inference values.",
    )

    require(
        frame["close"].gt(0).all(),
        "Invalid reference closing prices.",
    )

    require(
        frame["atr_pct_14"].gt(0).all(),
        "Invalid latest ATR values.",
    )

    require(
        is_trading_session(as_of),
        "Inference date is not a trading session.",
    )

    forecast_session = next_trading_session(
        as_of
    )

    require(
        forecast_session > as_of,
        "Invalid next forecast session.",
    )

    require(
        feature_manifest["forecast_session"]
        == str(forecast_session),
        "Operational forecast session mismatch.",
    )

    require(
        pd.Timestamp(
            bundle["latest_training_target_date"]
        ).date() <= as_of,
        "Model training extends beyond inference date.",
    )

    require(
        pd.Timestamp(
            bundle["calibration"][
                "latest_calibration_target_date"
            ]
        ).date() <= as_of,
        "Model calibration extends beyond inference date.",
    )

    print(
        f"Inference observations: {len(frame)}"
    )

    print(
        f"Candidate features: {len(candidates)}"
    )

    print("Frozen universe alignment: PASSED")
    print("Feature ordering: PASSED")
    print("Feature completeness: PASSED")
    print("Training chronology: PASSED")
    print("Calibration chronology: PASSED")
    print("Future target exclusion: PASSED")

    heading("MARKET AND FEATURE RECONCILIATION")

    market = normalise_dates(
        pd.read_parquet(
            paths["market"],
            columns=[
                "ticker",
                "trading_date",
                "open",
                "high",
                "low",
                "close",
                "volume",
            ],
        )
    )

    require(
        len(market)
        == market_manifest["total_observations"],
        "Operational market row count mismatch.",
    )

    require(
        not market.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate market observations.",
    )

    required_market_universe = sorted(
        expected_universe
        + REQUIRED_INDICES
    )

    require(
        set(market["ticker"])
        == set(required_market_universe),
        "Operational market universe mismatch.",
    )

    features = normalise_dates(
        pd.read_parquet(
            paths["features"],
            columns=required_columns,
        )
    )

    require(
        len(features)
        == feature_manifest["total_feature_observations"],
        "Full feature observation count mismatch.",
    )

    require(
        not features.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate full feature observations.",
    )

    require(
        market["trading_date"].max()
        == pd.Timestamp(as_of),
        "Unexpected market observations after snapshot.",
    )

    require(
        features["trading_date"].max()
        == pd.Timestamp(as_of),
        "Unexpected feature observations after snapshot.",
    )

    feature_snapshot = (
        features.loc[
            (
                features["trading_date"]
                == pd.Timestamp(as_of)
            )
            & (
                features["ticker"].isin(
                    expected_universe
                )
            )
        ]
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        feature_snapshot[required_columns],
        frame,
        check_exact=True,
        check_dtype=True,
    )

    validate_market_snapshot(
        market,
        frame,
        as_of,
    )

    market_dates = latest_dates(
        market,
        required_market_universe,
    )

    feature_dates = latest_dates(
        features,
        expected_universe,
    )

    print("Full feature/inference equality: PASSED")
    print("Operational source reconciliation: PASSED")
    print("Market snapshot chronology: PASSED")

    missing_counts = np.zeros(
        len(frame),
        dtype=int,
    )

    return (
        frame,
        forecast_session,
        missing_counts,
        market_dates,
        feature_dates,
    )


def validate_current_readiness(
    as_of,
    forecast_session,
    market_dates,
    feature_dates,
    display=True,
):
    # Always use the actual local system time.
    # Simulated times are deliberately unsupported.

    current_time = local_now()

    report = assess_readiness(
        current_time,
        as_of,
        market_dates,
        feature_dates,
    )

    if display:
        heading("PROSPECTIVE DATA READINESS")

        print(
            "Assessment time IST:",
            report["assessment_time_ist"],
        )

        print(
            "Expected completed session:",
            report["expected_completed_session"],
        )

        print(
            "Available inference snapshot:",
            report["snapshot_date"],
        )

        print(
            "Target forecast session:",
            report["snapshot_forecast_session"],
        )

        print(
            "Readiness status:",
            report["status"],
        )

        if report["blockers"]:
            for blocker in report["blockers"]:
                print(f"BLOCKER: {blocker}")

    require(
        report["data_ready"] is True,
        "Prospective forecasting is blocked: "
        + "; ".join(report["blockers"]),
    )

    require(
        report["snapshot_forecast_session"]
        == str(forecast_session),
        "Readiness forecast session mismatch.",
    )

    require(
        current_time.date() <= forecast_session,
        "Forecast session has already passed.",
    )

    if current_time.date() == forecast_session:
        require(
            current_time.time()
            < SAME_DAY_FORECAST_CUTOFF,
            "Same-day forecast cutoff has passed.",
        )

    if display:
        print("Actual system-time assessment: PASSED")
        print("Data freshness: PASSED")
        print("Prospective forecast timing: PASSED")
        print("Official live feed verification: NOT PERFORMED")

    return report


def calculate_shadow_forecasts(
    frame,
    as_of,
    forecast_session,
    missing_counts,
    bundle,
    bundle_hash,
):
    heading("FROZEN MODEL PREPROCESSING")

    X = engine.preprocess_inference(
        frame,
        bundle,
    )

    heading("STATISTICAL BENCHMARK FORECASTS")

    (
        benchmark_returns,
        benchmark_prices,
    ) = engine.generate_benchmark_forecasts(
        frame,
        bundle,
    )

    heading("EXPERIMENTAL AI FORECASTS")

    (
        experimental_returns,
        experimental_prices,
    ) = engine.generate_experimental_prices(
        frame,
        X,
        bundle,
        benchmark_returns,
    )

    heading("DIRECTION PROBABILITIES")

    (
        prior_probabilities,
        experimental_probabilities,
    ) = engine.generate_direction_probabilities(
        frame,
        X,
        bundle,
    )

    heading("EXPERIMENTAL PREDICTION INTERVALS")

    intervals = engine.generate_experimental_intervals(
        frame,
        bundle,
        benchmark_returns,
        experimental_returns,
    )

    heading("SHADOW FORECAST CONSTRUCTION")

    # Reuse the existing output constructor.
    # It creates an in-memory DataFrame only.
    # Its historical labels are replaced explicitly
    # for this separate experimental archive.

    forecasts = engine.build_forecast_output(
        frame=frame,
        as_of_date=pd.Timestamp(as_of),
        forecast_session=pd.Timestamp(
            forecast_session
        ),
        missing_counts=missing_counts,
        bundle_hash=bundle_hash,
        benchmark_prices=benchmark_prices,
        experimental_prices=experimental_prices,
        prior_probabilities=prior_probabilities,
        experimental_probabilities=(
            experimental_probabilities
        ),
        intervals=intervals,
    )

    forecasts["forecast_mode"] = (
        "prospective_shadow"
    )

    forecasts["forecast_status"] = (
        "experimental_monitoring_only"
    )

    forecasts["prospective_forecast"] = True

    forecasts["experimental_ai_approved"] = False

    forecasts["prediction_intervals_approved"] = False

    forecasts["production_model_approved"] = False

    forecasts["live_data_verified"] = False

    forecasts["performance_eligible"] = False

    return forecasts


def validate_forecast_timestamp(
    value,
    as_of,
    forecast_session,
):
    timestamp = pd.Timestamp(
        value
    )

    require(
        timestamp.tzinfo is not None,
        "Forecast timestamp must include timezone.",
    )

    require(
        timestamp <= pd.Timestamp(
            utc_now()
        ),
        "Forecast timestamp is in the future.",
    )

    local = timestamp.tz_convert(
        MARKET_TIMEZONE
    )

    require(
        local.date() >= as_of,
        "Forecast precedes its source market date.",
    )

    require(
        local.date() <= forecast_session,
        "Forecast created after target session.",
    )

    if local.date() == forecast_session:
        require(
            local.time()
            < SAME_DAY_FORECAST_CUTOFF,
            "Forecast created after prospective cutoff.",
        )

    return timestamp


def validate_shadow_forecasts(
    forecasts,
    frame,
    as_of,
    forecast_session,
    bundle_hash,
):
    heading("SHADOW FORECAST OUTPUT VALIDATION")

    require(
        len(forecasts) == len(frame),
        "Forecast observation count mismatch.",
    )

    require(
        forecasts["ticker"].is_unique,
        "Duplicate shadow forecast tickers.",
    )

    require(
        forecasts["ticker"].tolist()
        == frame["ticker"].tolist(),
        "Forecast ticker alignment mismatch.",
    )

    require(
        forecasts["data_as_of"].eq(
            str(as_of)
        ).all(),
        "Forecast market date mismatch.",
    )

    require(
        forecasts["forecast_session"].eq(
            str(forecast_session)
        ).all(),
        "Forecast target session mismatch.",
    )

    require(
        forecasts["model_bundle_sha256"].eq(
            bundle_hash
        ).all(),
        "Forecast model provenance mismatch.",
    )

    require(
        forecasts["forecast_mode"].eq(
            "prospective_shadow"
        ).all(),
        "Incorrect shadow forecast classification.",
    )

    require(
        forecasts["forecast_status"].eq(
            "experimental_monitoring_only"
        ).all(),
        "Incorrect experimental status.",
    )

    require(
        forecasts["default_method"].eq(
            "statistical_benchmark"
        ).all(),
        "Unexpected default forecast methodology.",
    )

    require(
        forecasts["prospective_forecast"].eq(
            True
        ).all(),
        "Prospective forecast classification missing.",
    )

    for column in [
        "experimental_ai_approved",
        "prediction_intervals_approved",
        "production_model_approved",
        "live_data_verified",
        "performance_eligible",
    ]:
        require(
            forecasts[column].eq(False).all(),
            f"Unexpected approval status: {column}",
        )

    require(
        not any(
            column.startswith("target_")
            for column in forecasts.columns
        ),
        "Future targets detected in forecasts.",
    )

    require(
        forecasts["generated_at_utc"].nunique()
        == 1,
        "Multiple forecast generation timestamps.",
    )

    generated_at = validate_forecast_timestamp(
        forecasts["generated_at_utc"].iloc[0],
        as_of,
        forecast_session,
    )

    np.testing.assert_array_equal(
        forecasts["reference_close"].to_numpy(
            dtype=float
        ),
        frame["close"].to_numpy(
            dtype=float
        ),
    )

    require(
        forecasts[
            "missing_raw_candidate_values"
        ].eq(0).all(),
        "Unexpected missing inference values.",
    )

    for method in [
        "benchmark",
        "experimental",
    ]:
        price_columns = [
            f"{method}_{target}"
            for target in PRICE_NAMES
        ]

        prices = forecasts[
            price_columns
        ].to_numpy(dtype=float)

        require(
            np.isfinite(prices).all()
            and (prices > 0).all(),
            f"{method}: invalid forecasts.",
        )

        require(
            (
                (
                    prices[:, 1]
                    >= prices[:, [0, 2, 3]].max(
                        axis=1
                    )
                )
                & (
                    prices[:, 2]
                    <= prices[:, [0, 1, 3]].min(
                        axis=1
                    )
                )
            ).all(),
            f"{method}: invalid OHLC relationships.",
        )

        probability_columns = [
            f"{method}_probability_{direction}"
            for direction in DIRECTION_NAMES
        ]

        probabilities = forecasts[
            probability_columns
        ].to_numpy(dtype=float)

        require(
            np.isfinite(probabilities).all(),
            f"{method}: non-finite probabilities.",
        )

        require(
            (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all(),
            f"{method}: invalid probability boundaries.",
        )

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=0,
        )

    for target in PRICE_NAMES:
        point = forecasts[
            f"experimental_{target}"
        ].to_numpy(dtype=float)

        lower_80 = forecasts[
            f"experimental_nominal_80_{target}_lower"
        ].to_numpy(dtype=float)

        upper_80 = forecasts[
            f"experimental_nominal_80_{target}_upper"
        ].to_numpy(dtype=float)

        lower_90 = forecasts[
            f"experimental_nominal_90_{target}_lower"
        ].to_numpy(dtype=float)

        upper_90 = forecasts[
            f"experimental_nominal_90_{target}_upper"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(
                np.column_stack([
                    lower_80,
                    upper_80,
                    lower_90,
                    upper_90,
                ])
            ).all(),
            f"{target}: non-finite prediction intervals.",
        )

        require(
            (
                (lower_90 > 0)
                & (lower_90 <= lower_80)
                & (lower_80 <= point)
                & (point <= upper_80)
                & (upper_80 <= upper_90)
            ).all(),
            f"{target}: invalid or non-nested intervals.",
        )

    print("Forecast record integrity: PASSED")
    print("Forecast ticker alignment: PASSED")
    print("Reference price consistency: PASSED")
    print("Forecast model provenance: PASSED")
    print("OHLC consistency: PASSED")
    print("Probability consistency: PASSED")
    print("Prediction interval structure: PASSED")
    print("Prospective timestamp validation: PASSED")
    print("Production approval restrictions: PASSED")

    return generated_at


def verify_existing_archive(
    archive_dir,
    identity,
    frame,
    as_of,
    forecast_session,
    bundle_hash,
):
    heading("EXISTING SHADOW ARCHIVE VERIFICATION")

    manifest = load_json(
        archive_dir
        / "shadow_manifest.json"
    )

    require(
        manifest["archive_identity"] == identity,
        "Existing archive has different source provenance. "
        "The original forecast will not be overwritten.",
    )

    require(
        manifest["prospective_forecast"]
        is True,
        "Invalid shadow archive classification.",
    )

    require(
        manifest["production_model_approved"]
        is False,
        "Unexpected production model approval.",
    )

    require(
        manifest["live_forecasting_enabled"]
        is False,
        "Unexpected live forecasting approval.",
    )

    require(
        manifest["performance_eligible"]
        is False,
        "Unexpected performance eligibility.",
    )

    require(
        manifest["data_as_of"] == str(as_of),
        "Archive source date mismatch.",
    )

    require(
        manifest["forecast_session"]
        == str(forecast_session),
        "Archive forecast session mismatch.",
    )

    for filename, expected in (
        manifest["output_hashes"].items()
    ):
        require(
            file_sha256(
                archive_dir / filename
            ) == expected,
            f"Archive file integrity failure: {filename}",
        )

    forecasts = pd.read_parquet(
        archive_dir / "shadow_forecasts.parquet"
    )

    generated_at = validate_shadow_forecasts(
        forecasts,
        frame,
        as_of,
        forecast_session,
        bundle_hash,
    )

    require(
        len(forecasts) == manifest["records"],
        "Archive record count mismatch.",
    )

    require(
        generated_at
        == pd.Timestamp(
            manifest["generated_at_utc"]
        ),
        "Archive generation timestamp mismatch.",
    )

    archive_timestamp = validate_forecast_timestamp(
        manifest["archive_created_at_utc"],
        as_of,
        forecast_session,
    )

    require(
        archive_timestamp >= generated_at,
        "Archive predates forecast generation.",
    )

    print("Archived forecast checksum: VERIFIED")
    print("Original forecast timestamp: VERIFIED")
    print("Existing archive integrity: PASSED")

    return forecasts, manifest


def publish_shadow_archive(
    forecasts,
    frame,
    identity,
    source_hashes,
    as_of,
    forecast_session,
    bundle_hash,
    market_dates,
    feature_dates,
):
    heading("PROSPECTIVE SHADOW ARCHIVE PUBLICATION")

    archive_dir = (
        SHADOW_ARCHIVE_DIR
        / forecast_session.isoformat()
    )

    require(
        not archive_dir.exists(),
        "Forecast already exists. Overwrite prohibited.",
    )

    generated_at = validate_shadow_forecasts(
        forecasts,
        frame,
        as_of,
        forecast_session,
        bundle_hash,
    )

    verify_source_hashes(
        source_hashes
    )

    SHADOW_ARCHIVE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".shadow_",
        dir=SHADOW_ARCHIVE_DIR,
    ) as temporary_directory:

        staging_dir = (
            Path(temporary_directory)
            / "payload"
        )

        staging_dir.mkdir()

        parquet_path = (
            staging_dir
            / "shadow_forecasts.parquet"
        )

        csv_path = (
            staging_dir
            / "shadow_forecasts.csv"
        )

        forecasts.to_parquet(
            parquet_path,
            engine="pyarrow",
            compression="zstd",
            index=False,
        )

        forecasts.to_csv(
            csv_path,
            index=False,
        )

        reloaded = pd.read_parquet(
            parquet_path
        )

        pd.testing.assert_frame_equal(
            reloaded,
            forecasts,
            check_dtype=True,
            check_exact=True,
        )

        print("Shadow forecast Parquet round-trip: PASSED")

        output_hashes = {
            parquet_path.name: file_sha256(
                parquet_path
            ),
            csv_path.name: file_sha256(
                csv_path
            ),
        }

        readiness = validate_current_readiness(
            as_of,
            forecast_session,
            market_dates,
            feature_dates,
            display=False,
        )

        archive_created_at = utc_now().isoformat()

        validate_forecast_timestamp(
            archive_created_at,
            as_of,
            forecast_session,
        )

        manifest = {
            "archive_identity": identity,
            "forecast_mode": "prospective_shadow",
            "forecast_status": (
                "experimental_monitoring_only"
            ),
            "data_as_of": str(as_of),
            "forecast_session": str(
                forecast_session
            ),
            "generated_at_utc": (
                generated_at.isoformat()
            ),
            "archive_created_at_utc": (
                archive_created_at
            ),
            "timestamp_source": (
                "local_system_clock"
            ),
            "timestamp_independently_verified": False,
            "records": len(forecasts),
            "tickers": forecasts["ticker"].tolist(),
            "model_bundle_sha256": bundle_hash,
            "default_method": (
                "statistical_benchmark"
            ),
            "prospective_forecast": True,
            "performance_eligible": False,
            "performance_status": (
                "awaiting_actuals_and_verification"
            ),
            "data_readiness": readiness,
            "three_source_market_validation": True,
            "original_research_datasets_modified": False,
            "model_retraining_performed": False,
            "held_out_evaluation_rerun": False,
            "production_ingestion_approved": False,
            "production_model_approved": False,
            "experimental_ai_approved": False,
            "prediction_intervals_approved": False,
            "authoritative_corporate_action_verified": (
                False
            ),
            "official_live_feed_verified": False,
            "live_forecasting_enabled": False,
            "interval_coverage_warning": (
                "Experimental intervals failed to "
                "achieve nominal held-out coverage."
            ),
            "output_hashes": output_hashes,
        }

        save_json(
            manifest,
            staging_dir
            / "shadow_manifest.json",
        )

        verify_source_hashes(
            source_hashes
        )

        validate_current_readiness(
            as_of,
            forecast_session,
            market_dates,
            feature_dates,
            display=False,
        )

        require(
            not archive_dir.exists(),
            "Shadow archive already exists. "
            "Overwrite prevented.",
        )

        staging_dir.rename(
            archive_dir
        )

    verify_existing_archive(
        archive_dir,
        identity,
        frame,
        as_of,
        forecast_session,
        bundle_hash,
    )

    print("Shadow forecast archive: CREATED")
    print("Duplicate archive protection: ENABLED")
    print("Forecast provenance preservation: PASSED")

    return archive_dir


def display_forecasts(forecasts):
    heading("DEFAULT STATISTICAL PRICE FORECASTS")

    print(
        forecasts[
            [
                "ticker",
                "reference_close",
                "benchmark_open",
                "benchmark_high",
                "benchmark_low",
                "benchmark_close",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    heading("EXPERIMENTAL AI PRICE FORECASTS")

    print(
        forecasts[
            [
                "ticker",
                "experimental_open",
                "experimental_high",
                "experimental_low",
                "experimental_close",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    heading("EXPERIMENTAL DIRECTION PROBABILITIES")

    print(
        forecasts[
            [
                "ticker",
                "experimental_probability_bearish",
                "experimental_probability_sideways",
                "experimental_probability_bullish",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    heading("EXPERIMENTAL NOMINAL 90% CLOSE RANGES")

    print(
        forecasts[
            [
                "ticker",
                "experimental_close",
                "experimental_nominal_90_close_lower",
                "experimental_nominal_90_close_upper",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print(
        "\nWARNING: Experimental prediction intervals "
        "did not achieve nominal coverage during "
        "held-out evaluation."
    )


def main():
    require(
        __debug__,
        "Python optimization must be disabled.",
    )

    parser = argparse.ArgumentParser(
        description=(
            "Generate and archive prospective "
            "experimental shadow forecasts."
        )
    )

    parser.add_argument(
        "--as-of",
        required=True,
        type=date.fromisoformat,
    )

    args = parser.parse_args()

    as_of = args.as_of

    heading("PROSPECTIVE SHADOW FORECASTING")

    print(
        f"Requested market version: {as_of}"
    )

    print(
        f"Current time IST: "
        f"{local_now().isoformat()}"
    )

    print("Execution scope: EXPERIMENTAL ONLY")

    (
        paths,
        market_manifest,
        feature_manifest,
    ) = load_operational_sources(
        as_of
    )

    protected_paths = list(
        paths.values()
    ) + [
        engine.BUNDLE_PATH,
        engine.LOCK_PATH,
        engine.EVALUATION_MANIFEST_PATH,
        engine.INTERVAL_METRICS_PATH,
        engine.INFERENCE_PATH,
        Path(engine.__file__).resolve(),
        Path(__file__).resolve(),
        PROJECT_ROOT
        / "src"
        / "forecasting"
        / "data_readiness.py",
        PROJECT_ROOT
        / "src"
        / "models"
        / "preprocessing.py",
        PROJECT_ROOT
        / "src"
        / "evaluation"
        / "final_model_training.py",
        PROJECT_ROOT
        / "src"
        / "evaluation"
        / "ensemble_experiments.py",
        PROJECT_ROOT
        / "src"
        / "evaluation"
        / "calibration_intervals.py",
        PROJECT_ROOT
        / "src"
        / "trading_calendar.py",
    ]

    historical_archive = (
        PROCESSED_DIR
        / "forecasts"
        / "historical_snapshots"
    )

    if historical_archive.exists():
        protected_paths.extend(
            path
            for path in historical_archive.rglob("*")
            if path.is_file()
        )

    source_hashes = capture_hashes(
        protected_paths
    )

    heading("FROZEN MODEL INTEGRITY")

    (
        bundle,
        bundle_hash,
        evaluation,
    ) = engine.load_forecasting_bundle()

    (
        frame,
        forecast_session,
        missing_counts,
        market_dates,
        feature_dates,
    ) = load_validated_inference(
        paths,
        bundle,
        market_manifest,
        feature_manifest,
        as_of,
    )

    identity = {
        "schema_version": SCHEMA_VERSION,
        "data_as_of": str(as_of),
        "forecast_session": str(
            forecast_session
        ),
        "model_bundle_sha256": bundle_hash,
        "source_hashes": source_hashes,
    }

    archive_dir = (
        SHADOW_ARCHIVE_DIR
        / forecast_session.isoformat()
    )

    if archive_dir.exists():
        forecasts, manifest = (
            verify_existing_archive(
                archive_dir,
                identity,
                frame,
                as_of,
                forecast_session,
                bundle_hash,
            )
        )

        created = False

        print("Duplicate shadow forecast: PREVENTED")
        print("Original forecast: PRESERVED")
        print("New inference execution: NOT PERFORMED")

    else:
        validate_current_readiness(
            as_of,
            forecast_session,
            market_dates,
            feature_dates,
        )

        forecasts = calculate_shadow_forecasts(
            frame,
            as_of,
            forecast_session,
            missing_counts,
            bundle,
            bundle_hash,
        )

        archive_dir = publish_shadow_archive(
            forecasts,
            frame,
            identity,
            source_hashes,
            as_of,
            forecast_session,
            bundle_hash,
            market_dates,
            feature_dates,
        )

        manifest = load_json(
            archive_dir
            / "shadow_manifest.json"
        )

        created = True

    display_forecasts(
        forecasts
    )

    heading("ORIGINAL SOURCE INTEGRITY")

    verify_source_hashes(
        source_hashes
    )

    verify_source_hashes(
        market_manifest[
            "version_identity"
        ]["source_hashes"]
    )

    verify_source_hashes(
        feature_manifest[
            "version_identity"
        ]["source_hashes"]
    )

    print("Original research datasets: UNCHANGED")
    print("Original historical forecasts: UNCHANGED")
    print("Operational market dataset: UNCHANGED")
    print("Operational features: UNCHANGED")
    print("Frozen model bundle: UNCHANGED")

    heading("FINAL SUMMARY")

    print(
        f"Stocks forecast: {len(forecasts)}"
    )

    print(f"Data as of: {as_of}")

    print(
        f"Forecast session: {forecast_session}"
    )

    print(
        "Forecast generation time UTC:",
        manifest["generated_at_utc"],
    )

    print(
        "Archive creation time UTC:",
        manifest["archive_created_at_utc"],
    )

    print(
        "New shadow forecast created: "
        + ("YES" if created else "NO")
    )

    print("Forecast classification: PROSPECTIVE SHADOW")
    print("Frozen model inference: VERIFIED")
    print("Prospective chronology: PASSED")
    print("Forecast archive integrity: PASSED")
    print("Duplicate protection: ENABLED")
    print("Default methodology: STATISTICAL BENCHMARK")
    print("AI forecasting status: EXPERIMENTAL")
    print("Prediction interval status: EXPERIMENTAL")
    print("Performance eligibility: PENDING")
    print("Actual market reconciliation: PENDING")
    print("Independent timestamp verification: NOT PERFORMED")
    print("Model retraining: NOT PERFORMED")
    print("Held-out evaluation: NOT RERUN")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(
        f"Shadow forecast archive: "
        f"{archive_dir.resolve()}"
    )

    print(
        "\nPROSPECTIVE SHADOW FORECASTING: PASSED"
    )


if __name__ == "__main__":
    main()