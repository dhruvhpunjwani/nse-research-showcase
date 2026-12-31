"""
Operational feature engineering.

Reuses the validated research feature pipeline to create
versioned operational features and unlabelled inference data.

Original research datasets are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.daily_features import (
    load_market_data,
)

from src.features.feature_pipeline import (
    build_complete_features,
    validate_complete_features,
    standardize_storage_types,
    EXPECTED_FEATURE_COUNT,
)

from src.features.prediction_targets import (
    validate_trading_sessions,
    TARGET_COLUMNS,
)

from src.trading_calendar import (
    next_trading_session,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

ORIGINAL_MARKET_PATH = (
    PROCESSED_DIR
    / "consolidated"
    / "daily_market_data.parquet"
)

ORIGINAL_FEATURE_PATH = (
    PROCESSED_DIR
    / "features"
    / "daily_features_full.parquet"
)

ORIGINAL_FEATURE_MANIFEST = (
    PROCESSED_DIR
    / "features"
    / "feature_manifest.json"
)

ORIGINAL_INFERENCE_PATH = (
    PROCESSED_DIR
    / "model_data"
    / "latest_features.parquet"
)

ORIGINAL_TARGET_MANIFEST = (
    PROCESSED_DIR
    / "model_data"
    / "target_manifest.json"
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

KEY_COLUMNS = [
    "ticker",
    "trading_date",
]

SCHEMA_VERSION = 1


def heading(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    path = Path(path)

    require(
        path.is_file(),
        f"Required source file does not exist: {path}",
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    with Path(path).open(
        encoding="utf-8"
    ) as file:
        return json.load(file)


def save_json(data, path):
    Path(path).write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def sort_market_frame(frame):
    return (
        frame
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )


def relative_path(path):
    return Path(path).resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()


def protected_source_paths(
    market_path,
    market_manifest_path,
):
    paths = [
        ORIGINAL_MARKET_PATH,
        ORIGINAL_FEATURE_PATH,
        ORIGINAL_FEATURE_MANIFEST,
        ORIGINAL_INFERENCE_PATH,
        ORIGINAL_TARGET_MANIFEST,
        market_path,
        market_manifest_path,
        PROJECT_ROOT / "config" / "universe.json",
        PROJECT_ROOT / "src" / "trading_calendar.py",
    ]

    feature_source_dir = (
        PROJECT_ROOT / "src" / "features"
    )

    paths.extend(
        sorted(
            feature_source_dir.glob("*.py")
        )
    )

    return sorted(
        set(paths),
        key=str,
    )


def calculate_source_hashes(paths):
    return {
        relative_path(path): file_sha256(path)
        for path in paths
    }


def verify_source_hashes(source_hashes):
    for filename, expected in source_hashes.items():
        path = PROJECT_ROOT / filename

        require(
            file_sha256(path) == expected,
            f"Protected source changed: {filename}",
        )


def load_market_version(as_of):
    heading("VERSIONED MARKET DATA VALIDATION")

    version_dir = (
        MARKET_VERSION_DIR
        / as_of.isoformat()
    )

    market_path = (
        version_dir
        / "daily_market_data.parquet"
    )

    manifest_path = (
        version_dir
        / "market_version_manifest.json"
    )

    manifest = load_json(
        manifest_path
    )

    require(
        manifest["market_dataset_sha256"]
        == file_sha256(market_path),
        "Operational market dataset hash mismatch.",
    )

    require(
        manifest["latest_trading_date"]
        == as_of.isoformat(),
        "Operational market version date mismatch.",
    )

    require(
        manifest["three_source_validation_passed"]
        is True,
        "Three-source validation not confirmed.",
    )

    require(
        manifest["original_observations_preserved"]
        is True,
        "Original observation preservation not confirmed.",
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

    # Recheck the complete source provenance
    # recorded during market dataset publication.

    source_hashes = manifest[
        "version_identity"
    ]["source_hashes"]

    for filename, expected_hash in (
        source_hashes.items()
    ):
        path = (
            PROJECT_ROOT
            / filename.replace("\\", "/")
        )

        require(
            file_sha256(path) == expected_hash,
            f"Market version provenance changed: {filename}",
        )

    original = pd.read_parquet(
        ORIGINAL_MARKET_PATH
    )

    extended = pd.read_parquet(
        market_path
    )

    require(
        len(original)
        == manifest["original_observations"],
        "Original market observation count mismatch.",
    )

    require(
        len(extended)
        == manifest["total_observations"],
        "Extended observation count mismatch.",
    )

    require(
        list(extended.columns)
        == list(original.columns),
        "Market dataset column mismatch.",
    )

    require(
        extended.dtypes.equals(
            original.dtypes
        ),
        "Market dataset dtype mismatch.",
    )

    pd.testing.assert_frame_equal(
        extended.iloc[
            :len(original)
        ].reset_index(drop=True),
        original.reset_index(drop=True),
        check_dtype=True,
        check_exact=True,
    )

    require(
        not extended.duplicated(
            KEY_COLUMNS
        ).any(),
        "Duplicate market observations detected.",
    )

    print("Market version provenance: VERIFIED")
    print("Original market observations: PRESERVED")
    print("Market schema validation: PASSED")
    print("Market version duplication check: PASSED")

    print(
        f"Original observations: "
        f"{len(original):,}"
    )

    print(
        f"Operational observations: "
        f"{len(extended):,}"
    )

    return (
        extended,
        manifest,
        market_path,
        manifest_path,
    )


def prepare_operational_raw(
    extended,
    market_manifest,
):
    heading("ORIGINAL FEATURE INPUT REPRODUCTION")

    # Reuse the existing market loader to determine
    # the exact input schema and data types originally
    # used by the research feature modules.

    historical_raw = sort_market_frame(
        load_market_data()
    )

    original_columns = list(
        historical_raw.columns
    )

    missing = (
        set(original_columns)
        - set(extended.columns)
    )

    require(
        not missing,
        f"Extended market input is missing: {missing}",
    )

    raw = extended[
        original_columns
    ].copy()

    raw["trading_date"] = pd.to_datetime(
        raw["trading_date"],
        errors="raise",
    )

    for column in original_columns:
        raw[column] = raw[column].astype(
            historical_raw[column].dtype
        )

    raw = sort_market_frame(raw)

    anchor = pd.Timestamp(
        market_manifest["version_identity"][
            "anchor_date"
        ]
    )

    historical_section = raw.loc[
        raw["trading_date"] <= anchor
    ].reset_index(drop=True)

    # Fail rather than guessing if the projected
    # operational input differs from the original
    # research loader output.

    pd.testing.assert_frame_equal(
        historical_section,
        historical_raw,
        check_dtype=True,
        check_exact=True,
    )

    require(
        len(raw) - len(historical_raw)
        == market_manifest["appended_observations"],
        "Unexpected operational input record count.",
    )

    require(
        not raw.duplicated(
            KEY_COLUMNS
        ).any(),
        "Duplicate operational feature inputs.",
    )

    require(
        set(raw["ticker"])
        == set(historical_raw["ticker"]),
        "Operational instrument universe changed.",
    )

    print("Original loader input: EXACTLY REPRODUCED")
    print("Raw input column ordering: VERIFIED")
    print("Raw input data types: VERIFIED")
    print("Operational universe continuity: PASSED")

    print(
        f"Raw input columns: {len(raw.columns)}"
    )

    print(
        f"Operational input rows: {len(raw):,}"
    )

    return raw


def load_research_feature_contract():
    heading("FROZEN FEATURE CONTRACT")

    manifest = load_json(
        ORIGINAL_FEATURE_MANIFEST
    )

    feature_columns = manifest[
        "feature_columns"
    ]

    require(
        len(feature_columns)
        == EXPECTED_FEATURE_COUNT,
        "Unexpected research feature count.",
    )

    require(
        manifest["feature_count"]
        == len(feature_columns),
        "Research feature manifest count mismatch.",
    )

    require(
        len(set(feature_columns))
        == len(feature_columns),
        "Duplicate feature names in manifest.",
    )

    require(
        set(feature_columns).isdisjoint(
            TARGET_COLUMNS
        ),
        "Prediction target found in feature contract.",
    )

    require(
        manifest["targets_generated"] is False,
        "Original feature contract contains targets.",
    )

    target_manifest = load_json(
        ORIGINAL_TARGET_MANIFEST
    )

    require(
        target_manifest["candidate_features"]
        == feature_columns,
        "Model and feature manifests disagree.",
    )

    require(
        target_manifest["candidate_feature_count"]
        == EXPECTED_FEATURE_COUNT,
        "Model feature count mismatch.",
    )

    print(
        f"Expected raw candidate features: "
        f"{len(feature_columns)}"
    )

    print("Original feature ordering: VERIFIED")
    print("Model candidate feature contract: VERIFIED")
    print("Prediction target exclusion: PASSED")

    return feature_columns


def generate_operational_features(
    raw,
    expected_features,
):
    heading("OPERATIONAL FEATURE GENERATION")

    features = build_complete_features(
        raw.copy()
    )

    print("Daily price features: GENERATED")
    print("Volatility features: GENERATED")
    print("Technical indicators: GENERATED")
    print("Volume features: GENERATED")
    print("Market context features: GENERATED")
    print("Calendar features: GENERATED")

    actual_features = validate_complete_features(
        raw,
        features,
    )

    require(
        actual_features == expected_features,
        "Operational feature names or ordering changed.",
    )

    require(
        set(TARGET_COLUMNS).isdisjoint(
            features.columns
        ),
        "Unexpected prediction targets detected.",
    )

    features = standardize_storage_types(
        features
    )

    features = sort_market_frame(
        features
    )

    calendar_frame = features[
        KEY_COLUMNS
    ].copy()

    validate_trading_sessions(
        calendar_frame
    )

    print("Original feature definitions: PRESERVED")
    print("Operational target isolation: PASSED")

    return features


def validate_historical_features(
    features,
    market_manifest,
    feature_columns,
):
    heading("HISTORICAL FEATURE CONSISTENCY AUDIT")

    historical = standardize_storage_types(
        pd.read_parquet(
            ORIGINAL_FEATURE_PATH
        )
    )

    historical = sort_market_frame(
        historical
    )

    anchor = pd.Timestamp(
        market_manifest["version_identity"][
            "anchor_date"
        ]
    )

    require(
        historical["trading_date"].max()
        == anchor,
        "Original feature history does not end at anchor.",
    )

    recalculated = features.loc[
        features["trading_date"] <= anchor
    ].reset_index(drop=True)

    require(
        len(recalculated) == len(historical),
        "Historical feature record count changed.",
    )

    require(
        list(recalculated.columns)
        == list(historical.columns),
        "Historical feature column ordering changed.",
    )

    # Exact comparison intentionally retained.
    # Any unexplained historical feature changes
    # must be investigated before publication.

    pd.testing.assert_frame_equal(
        recalculated,
        historical,
        check_dtype=True,
        check_exact=True,
    )

    original_inference = (
        standardize_storage_types(
            pd.read_parquet(
                ORIGINAL_INFERENCE_PATH
            )
        )
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    inference_columns = [
        "ticker",
        "trading_date",
        "close",
        *feature_columns,
    ]

    recreated_inference = historical.loc[
        (
            historical["trading_date"]
            == anchor
        )
        & (
            historical["instrument_group"]
            == "security"
        ),
        inference_columns,
    ].copy()

    recreated_inference = (
        recreated_inference
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        recreated_inference,
        original_inference,
        check_dtype=True,
        check_exact=True,
    )

    print(
        f"Historical feature rows verified: "
        f"{len(historical):,}"
    )

    print(
        f"Historical feature values verified: "
        f"{len(historical) * len(feature_columns):,}"
    )

    print("Historical market fields: UNCHANGED")
    print("Historical feature values: EXACTLY PRESERVED")
    print("Original inference reproduction: PASSED")
    print("Historical feature drift: NONE DETECTED")

    return original_inference


def build_latest_inference(
    features,
    feature_columns,
    original_inference,
    as_of,
):
    heading("LATEST OPERATIONAL INFERENCE DATASET")

    latest_date = pd.Timestamp(
        as_of
    )

    require(
        features["trading_date"].max()
        == latest_date,
        "Operational feature date mismatch.",
    )

    input_columns = [
        "ticker",
        "trading_date",
        "close",
        *feature_columns,
    ]

    inference = features.loc[
        (
            features["trading_date"]
            == latest_date
        )
        & (
            features["instrument_group"]
            == "security"
        ),
        input_columns,
    ].copy()

    inference = (
        inference
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    require(
        not inference.empty,
        "No latest equity inference rows.",
    )

    require(
        inference["ticker"].is_unique,
        "Duplicate inference tickers.",
    )

    require(
        set(inference["ticker"])
        == set(original_inference["ticker"]),
        "Latest inference universe changed.",
    )

    require(
        list(inference.columns)
        == list(original_inference.columns),
        "Original inference schema changed.",
    )

    require(
        inference.dtypes.equals(
            original_inference.dtypes
        ),
        "Original inference dtype contract changed.",
    )

    require(
        set(TARGET_COLUMNS).isdisjoint(
            inference.columns
        ),
        "Prediction targets leaked into inference.",
    )

    numeric_input = inference[
        ["close", *feature_columns]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(numeric_input).all(),
        "Missing or infinite inference features.",
    )

    require(
        inference["close"].gt(0).all(),
        "Invalid inference reference prices.",
    )

    require(
        inference["trading_date"].eq(
            latest_date
        ).all(),
        "Mixed inference trading dates.",
    )

    forecast_session = pd.Timestamp(
        next_trading_session(as_of)
    ).date()

    require(
        forecast_session > as_of,
        "Invalid forecast session.",
    )

    print(
        f"Inference observations: {len(inference)}"
    )

    print(
        f"Inference columns: {len(inference.columns)}"
    )

    print(
        f"Candidate features: {len(feature_columns)}"
    )

    print(f"Market data as of: {as_of}")
    print(f"Next trading session: {forecast_session}")

    print("Ticker coverage: PASSED")
    print("Inference feature completeness: PASSED")
    print("Inference data types: PASSED")
    print("Target exclusion: PASSED")

    print("\nLATEST EQUITY REFERENCE PRICES")

    print(
        inference[
            [
                "ticker",
                "trading_date",
                "close",
            ]
        ].to_string(index=False)
    )

    return inference, forecast_session


def write_verified_parquet(
    frame,
    path,
):
    frame.to_parquet(
        path,
        engine="pyarrow",
        compression="zstd",
        index=False,
    )

    reloaded = standardize_storage_types(
        pd.read_parquet(path)
    )

    pd.testing.assert_frame_equal(
        frame,
        reloaded,
        check_dtype=True,
        check_exact=True,
    )

    print(
        f"{path.name}: saved and verified"
    )


def verify_existing_version(
    version_dir,
    identity,
    features,
    inference,
):
    manifest = load_json(
        version_dir
        / "operational_feature_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Existing version has different source provenance.",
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

    datasets = {
        "daily_features_full.parquet": features,
        "latest_features.parquet": inference,
    }

    for filename, expected in datasets.items():
        path = version_dir / filename

        require(
            file_sha256(path)
            == manifest["output_hashes"][filename],
            f"Existing output hash mismatch: {filename}",
        )

        actual = standardize_storage_types(
            pd.read_parquet(path)
        )

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=True,
            check_exact=True,
        )

    print("Existing feature version integrity: PASSED")


def publish_feature_version(
    features,
    inference,
    feature_columns,
    market_manifest,
    source_hashes,
    as_of,
    forecast_session,
):
    heading("OPERATIONAL FEATURE VERSION PUBLICATION")

    version_dir = (
        FEATURE_VERSION_DIR
        / as_of.isoformat()
    )

    identity = {
        "schema_version": SCHEMA_VERSION,
        "as_of_date": as_of.isoformat(),
        "source_hashes": source_hashes,
    }

    verify_source_hashes(
        source_hashes
    )

    if version_dir.exists():
        verify_existing_version(
            version_dir,
            identity,
            features,
            inference,
        )

        print("Duplicate feature version: PREVENTED")

        return version_dir, False

    FEATURE_VERSION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".feature_version_",
        dir=FEATURE_VERSION_DIR,
    ) as temporary_directory:

        staging_dir = (
            Path(temporary_directory)
            / "payload"
        )

        staging_dir.mkdir()

        feature_path = (
            staging_dir
            / "daily_features_full.parquet"
        )

        inference_path = (
            staging_dir
            / "latest_features.parquet"
        )

        write_verified_parquet(
            features,
            feature_path,
        )

        write_verified_parquet(
            inference,
            inference_path,
        )

        output_hashes = {
            feature_path.name: file_sha256(
                feature_path
            ),
            inference_path.name: file_sha256(
                inference_path
            ),
        }

        manifest = {
            "version_identity": identity,
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": (
                "verified_operational_features"
            ),
            "market_dataset_sha256": (
                market_manifest[
                    "market_dataset_sha256"
                ]
            ),
            "original_feature_observations": (
                market_manifest[
                    "original_observations"
                ]
            ),
            "new_feature_observations": (
                market_manifest[
                    "appended_observations"
                ]
            ),
            "total_feature_observations": len(
                features
            ),
            "candidate_feature_count": len(
                feature_columns
            ),
            "candidate_features": feature_columns,
            "feature_dataset_columns": len(
                features.columns
            ),
            "inference_dataset_columns": len(
                inference.columns
            ),
            "inference_observations": len(
                inference
            ),
            "inference_tickers": sorted(
                inference["ticker"].tolist()
            ),
            "latest_feature_date": str(as_of),
            "forecast_session": str(
                forecast_session
            ),
            "forecast_horizon_sessions": 1,
            "prediction_cutoff": (
                "after_session_close"
            ),
            "historical_features_exactly_preserved": (
                True
            ),
            "original_inference_reproduced": True,
            "future_truncation_validation_passed": (
                True
            ),
            "targets_generated": False,
            "inference_target_exclusion": True,
            "research_datasets_modified": False,
            "model_retraining_performed": False,
            "production_ingestion_approved": False,
            "production_model_approved": False,
            "live_forecasting_enabled": False,
            "authoritative_corporate_action_verified": (
                False
            ),
            "permitted_scope": (
                "experimental_shadow_evaluation"
            ),
            "output_hashes": output_hashes,
        }

        save_json(
            manifest,
            staging_dir
            / "operational_feature_manifest.json",
        )

        verify_source_hashes(
            source_hashes
        )

        require(
            not version_dir.exists(),
            "Feature version already exists.",
        )

        staging_dir.rename(
            version_dir
        )

    verify_existing_version(
        version_dir,
        identity,
        features,
        inference,
    )

    print("New feature version: CREATED")
    print("Version publication: PASSED")

    return version_dir, True


def main():
    require(
        __debug__,
        "Python optimization must be disabled "
        "for feature validation.",
    )

    parser = argparse.ArgumentParser(
        description=(
            "Generate versioned operational features "
            "and inference observations."
        )
    )

    parser.add_argument(
        "--as-of",
        required=True,
        type=date.fromisoformat,
    )

    args = parser.parse_args()

    as_of = args.as_of

    heading("OPERATIONAL FEATURE ENGINEERING")

    print(f"Requested market version: {as_of}")
    print("Execution scope: EXPERIMENTAL")

    (
        extended,
        market_manifest,
        market_path,
        market_manifest_path,
    ) = load_market_version(
        as_of
    )

    protected_paths = protected_source_paths(
        market_path,
        market_manifest_path,
    )

    source_hashes = calculate_source_hashes(
        protected_paths
    )

    raw = prepare_operational_raw(
        extended,
        market_manifest,
    )

    feature_columns = (
        load_research_feature_contract()
    )

    features = generate_operational_features(
        raw,
        feature_columns,
    )

    original_inference = (
        validate_historical_features(
            features,
            market_manifest,
            feature_columns,
        )
    )

    inference, forecast_session = (
        build_latest_inference(
            features,
            feature_columns,
            original_inference,
            as_of,
        )
    )

    version_dir, created = (
        publish_feature_version(
            features,
            inference,
            feature_columns,
            market_manifest,
            source_hashes,
            as_of,
            forecast_session,
        )
    )

    heading("ORIGINAL SOURCE INTEGRITY")

    verify_source_hashes(
        source_hashes
    )

    print(
        f"Protected source files: "
        f"{len(source_hashes)}"
    )

    print("Original consolidated dataset: UNCHANGED")
    print("Original feature dataset: UNCHANGED")
    print("Original feature manifest: UNCHANGED")
    print("Original inference dataset: UNCHANGED")
    print("Original target manifest: UNCHANGED")
    print("Operational market dataset: UNCHANGED")
    print("Existing feature source modules: UNCHANGED")

    heading("FINAL SUMMARY")

    print(
        f"Operational feature observations: "
        f"{len(features):,}"
    )

    print(
        f"New feature observations: "
        f"{market_manifest['appended_observations']:,}"
    )

    print(
        f"Candidate features: "
        f"{len(feature_columns)}"
    )

    print(
        f"Inference observations: "
        f"{len(inference)}"
    )

    print(
        f"Inference columns: "
        f"{len(inference.columns)}"
    )

    print(
        f"Latest market date: {as_of}"
    )

    print(
        f"Next forecast session: "
        f"{forecast_session}"
    )

    print(
        "New feature version created: "
        + ("YES" if created else "NO")
    )

    print("Historical feature consistency: PASSED")
    print("Future information leakage checks: PASSED")
    print("Inference feature completeness: PASSED")
    print("Research datasets: UNCHANGED")
    print("Target generation: NOT PERFORMED")
    print("Model retraining: NOT PERFORMED")
    print("Held-out evaluation: NOT RERUN")
    print("Production model approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(
        f"Operational feature version: "
        f"{version_dir.resolve()}"
    )

    print(
        "\nOPERATIONAL FEATURE ENGINEERING: PASSED"
    )


if __name__ == "__main__":
    main()