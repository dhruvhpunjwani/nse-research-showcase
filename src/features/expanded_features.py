
from __future__ import annotations

import argparse
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import joblib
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
    OUTPUT_DIR as CORRECTED_HISTORY_DIR,
    verify_corrected_version,
    validate_version,
)

from src.features.operational_features import (
    ORIGINAL_FEATURE_MANIFEST,
    ORIGINAL_TARGET_MANIFEST,
    ORIGINAL_INFERENCE_PATH,
    FEATURE_VERSION_DIR,
    load_market_version,
    prepare_operational_raw,
    load_research_feature_contract,
    generate_operational_features,
    verify_source_hashes,
    write_verified_parquet,
)

from src.features.feature_pipeline import (
    standardize_storage_types,
)

from src.features.prediction_targets import (
    TARGET_COLUMNS,
)

from src.models.preprocessing import (
    build_model_features,
    apply_preprocessor,
)

from src.ingestion.daily_pipeline import (
    capture_protected_hashes,
    verify_protected_hashes,
)

from src.trading_calendar import next_trading_session


# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = (
    PROCESSED
    / "operational"
    / "expanded_feature_versions"
)

MODEL_LOCK_PATH = (
    PROCESSED
    / "model_data"
    / "final_evaluation"
    / "final_evaluation_lock.json"
)

MODEL_BUNDLE_PATH = (
    ROOT
    / "models"
    / "final_evaluation"
    / "final_model_bundle.joblib"
)

CORE_COLUMNS = [
    "ticker",
    "trading_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "instrument_group",
]

KEY_COLUMNS = [
    "ticker",
    "trading_date",
]

REQUIRED_INDICES = {
    "NIFTY50",
    "BANKNIFTY",
}

EXPECTED_CANDIDATE_COUNT = 139
EXPECTED_SELECTED_COUNT = 32

OUTPUT_FILENAMES = [
    "stock_features.parquet",
    "latest_features.parquet",
    "feature_completeness.csv",
    "selected_feature_completeness.csv",
]


# ============================================================
# General utilities
# ============================================================

def sorted_frame(frame):

    return (
        frame.sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )


def protect_file(path, hashes):

    path = Path(path).resolve()

    hashes[str(path)] = file_sha256(path)


def protect_source_inventory(inventory, hashes):

    for filename, expected_hash in inventory.items():

        path = (
            ROOT / filename.replace("\\", "/")
        ).resolve()

        require(
            file_sha256(path) == expected_hash,
            f"Source provenance mismatch: {filename}",
        )

        hashes[str(path)] = expected_hash


# ============================================================
# Corrected stock history validation
# ============================================================

def load_corrected_stock(
    symbol,
    correction_version,
    as_of,
    protected_hashes,
):

    heading("CORRECTED STOCK HISTORY VALIDATION")

    validate_version(correction_version)

    require(
        symbol
        and all(
            character.isalnum()
            or character in "&_-"
            for character in symbol
        ),
        "Invalid canonical stock symbol.",
    )

    directory = (
        CORRECTED_HISTORY_DIR
        / symbol
        / correction_version
    )

    manifest_path = (
        directory / "correction_manifest.json"
    )

    manifest = read_json(manifest_path)

    identity = manifest["version_identity"]

    require(
        version_id(identity) == correction_version,
        "Corrected history identity mismatch.",
    )

    require(
        identity["symbol"] == symbol,
        "Corrected history symbol mismatch.",
    )

    for field in [
        "ohlcv_structural_validation_passed",
        "trading_calendar_coverage_complete",
        "historical_corrections_applied",
    ]:

        require(
            manifest[field] is True,
            f"Corrected history requirement failed: {field}",
        )

    require(
        manifest["production_forecast_eligible"] is False,
        "Unexpected production approval.",
    )

    verify_corrected_version(
        directory,
        identity,
    )

    protect_file(
        manifest_path,
        protected_hashes,
    )

    protected_hashes.update(
        identity["input_hashes"]
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        protected_hashes[
            str(directory / filename)
        ] = checksum

    verify_hashes(protected_hashes)

    history = pd.read_parquet(
        directory / "corrected_history.parquet"
    )

    history["trading_date"] = pd.to_datetime(
        history["trading_date"],
        errors="raise",
    )

    history = sorted_frame(history)

    require(
        set(CORE_COLUMNS).issubset(history.columns),
        "Corrected stock is missing feature input fields.",
    )

    require(
        len(history)
        == manifest["summary"]["corrected_observations"],
        "Corrected observation count mismatch.",
    )

    require(
        history["ticker"].eq(symbol).all(),
        "Corrected stock identity mismatch.",
    )

    require(
        history["instrument_group"].eq("security").all(),
        "Invalid corrected instrument classification.",
    )

    require(
        history["trading_date"].max()
        == pd.Timestamp(as_of),
        "Corrected history date does not match market version.",
    )

    require(
        not history.duplicated(KEY_COLUMNS).any(),
        "Duplicate corrected stock records.",
    )

    require(
        history["expected_trading_session"].eq(True).all(),
        "Unexpected corrected stock trading session.",
    )

    prices = history[
        ["open", "high", "low", "close"]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(prices).all()
        and (prices > 0).all(),
        "Invalid corrected stock prices.",
    )

    volumes = history["volume"].to_numpy(dtype=float)

    require(
        np.isfinite(volumes).all()
        and (volumes > 0).all(),
        "Invalid corrected stock volume.",
    )

    print(f"Corrected stock: {symbol}")
    print(f"Historical observations: {len(history):,}")

    print(
        f"Recovered observations: "
        f"{int(history['is_recovered'].sum())}"
    )

    print(
        f"Missing adjusted-close values: "
        f"{int(history['adj_close'].isna().sum())}"
    )

    print("Adjusted-close imputation: NOT PERFORMED")
    print("Corrected OHLCV integrity: PASSED")

    return history


# ============================================================
# Existing market and feature references
# ============================================================

def load_reference_data(
    as_of,
    protected_hashes,
):

    heading("EXISTING MARKET AND FEATURE REFERENCES")

    (
        extended,
        market_manifest,
        market_path,
        market_manifest_path,
    ) = load_market_version(as_of)

    baseline_raw = prepare_operational_raw(
        extended,
        market_manifest,
    )

    protect_file(
        market_path,
        protected_hashes,
    )

    protect_file(
        market_manifest_path,
        protected_hashes,
    )

    protect_source_inventory(
        market_manifest["version_identity"]["source_hashes"],
        protected_hashes,
    )

    feature_directory = (
        FEATURE_VERSION_DIR
        / as_of.isoformat()
    )

    feature_manifest_path = (
        feature_directory
        / "operational_feature_manifest.json"
    )

    feature_manifest = read_json(
        feature_manifest_path
    )

    require(
        feature_manifest["version_identity"]["as_of_date"]
        == as_of.isoformat(),
        "Reference feature version date mismatch.",
    )

    require(
        feature_manifest["market_dataset_sha256"]
        == market_manifest["market_dataset_sha256"],
        "Reference features and market data disagree.",
    )

    require(
        feature_manifest["historical_features_exactly_preserved"]
        is True,
        "Reference feature preservation is unverified.",
    )

    require(
        feature_manifest["production_model_approved"]
        is False,
        "Unexpected production model approval.",
    )

    require(
        feature_manifest["live_forecasting_enabled"]
        is False,
        "Unexpected live forecasting approval.",
    )

    verify_source_hashes(
        feature_manifest["version_identity"]["source_hashes"]
    )

    protect_source_inventory(
        feature_manifest["version_identity"]["source_hashes"],
        protected_hashes,
    )

    protect_file(
        feature_manifest_path,
        protected_hashes,
    )

    for filename, checksum in feature_manifest[
        "output_hashes"
    ].items():

        path = feature_directory / filename

        require(
            file_sha256(path) == checksum,
            f"Reference feature checksum mismatch: {filename}",
        )

        protected_hashes[str(path)] = checksum

    reference = pd.read_parquet(
        feature_directory
        / "daily_features_full.parquet"
    )

    reference = sorted_frame(
        standardize_storage_types(reference)
    )

    require(
        len(reference) == len(baseline_raw),
        "Reference feature observation count mismatch.",
    )

    require(
        not reference.duplicated(KEY_COLUMNS).any(),
        "Reference feature duplication.",
    )

    print(
        f"Existing reference observations: "
        f"{len(reference):,}"
    )

    print("Existing market provenance: VERIFIED")
    print("Existing feature provenance: VERIFIED")

    return (
        baseline_raw,
        reference,
        feature_manifest,
    )


# ============================================================
# Raw and frozen preprocessing contracts
# ============================================================

def load_feature_contract(
    feature_manifest,
    protected_hashes,
):

    heading("RAW AND FROZEN MODEL FEATURE CONTRACTS")

    candidates = load_research_feature_contract()

    require(
        len(candidates) == EXPECTED_CANDIDATE_COUNT,
        "Raw candidate feature count mismatch.",
    )

    require(
        feature_manifest["candidate_features"]
        == candidates,
        "Existing candidate feature contract changed.",
    )

    lock = read_json(MODEL_LOCK_PATH)

    selected = lock["selected_features"]

    require(
        len(selected) == EXPECTED_SELECTED_COUNT,
        "Frozen selected feature count mismatch.",
    )

    require(
        len(set(selected)) == len(selected),
        "Duplicate selected features.",
    )

    require(
        set(selected).isdisjoint(TARGET_COLUMNS),
        "Prediction target found in selected features.",
    )

    require(
        file_sha256(MODEL_BUNDLE_PATH)
        == lock["model_bundle_sha256"],
        "Frozen model bundle checksum mismatch.",
    )

    # Load only our own locally generated,
    # checksum-verified frozen bundle.
    bundle = joblib.load(MODEL_BUNDLE_PATH)

    preprocessor = bundle["preprocessor"]

    require(
        bundle["features"] == selected,
        "Frozen model-selected feature order mismatch.",
    )

    require(
        preprocessor["candidate_features"]
        == candidates,
        "Frozen preprocessor candidate contract mismatch.",
    )

    require(
        set(selected).issubset(
            preprocessor["selected_features"]
        ),
        "Selected model features unavailable "
        "from the frozen preprocessor.",
    )

    require(
        set(selected).issubset(
            preprocessor["statistics"]
        ),
        "Frozen training statistics unavailable.",
    )

    derived_selected = [
        feature
        for feature in selected
        if feature not in candidates
    ]

    for path in [
        ORIGINAL_FEATURE_MANIFEST,
        ORIGINAL_TARGET_MANIFEST,
        ORIGINAL_INFERENCE_PATH,
        MODEL_LOCK_PATH,
        MODEL_BUNDLE_PATH,
        ROOT / "src" / "models" / "preprocessing.py",
    ]:

        protect_file(path, protected_hashes)

    print(f"Raw candidate features: {len(candidates)}")
    print(f"Frozen selected features: {len(selected)}")

    print(
        "Derived selected model features: "
        f"{derived_selected}"
    )

    print("Frozen bundle integrity: PASSED")
    print("Raw candidate contract: PASSED")
    print("Frozen selected feature contract: PASSED")
    print("Preprocessor fitting: NOT PERFORMED")
    print("Model predictions: NOT PERFORMED")

    return candidates, selected, preprocessor


# ============================================================
# Experimental feature inputs
# ============================================================

def prepare_expanded_inputs(
    baseline_raw,
    stock_history,
    symbol,
):

    heading("EXPANDED FEATURE INPUT PREPARATION")

    require(
        symbol not in set(baseline_raw["ticker"]),
        "Stock already belongs to reference market universe.",
    )

    baseline = baseline_raw[CORE_COLUMNS].copy()

    stock = stock_history[CORE_COLUMNS].copy()

    for column in CORE_COLUMNS:

        stock[column] = stock[column].astype(
            baseline[column].dtype
        )

    baseline_dates = set(
        baseline["trading_date"]
    )

    stock_dates = set(
        stock["trading_date"]
    )

    require(
        baseline_dates == stock_dates,
        "Expanded stock calendar does not match "
        "the reference history window.",
    )

    existing_indices = baseline.loc[
        baseline["instrument_group"].eq("index")
    ]

    require(
        set(existing_indices["ticker"]) == REQUIRED_INDICES,
        "Required reference market indices unavailable.",
    )

    for ticker, group in existing_indices.groupby("ticker"):

        require(
            set(group["trading_date"]) == stock_dates,
            f"Market context coverage mismatch: {ticker}",
        )

    combined = sorted_frame(
        pd.concat(
            [baseline, stock],
            ignore_index=True,
        )
    )

    require(
        not combined.duplicated(KEY_COLUMNS).any(),
        "Duplicate expanded feature inputs.",
    )

    require(
        len(combined) == len(baseline) + len(stock),
        "Expanded feature observation count mismatch.",
    )

    require(
        set(TARGET_COLUMNS).isdisjoint(combined.columns),
        "Unexpected targets in expanded input.",
    )

    require(
        "adj_close" not in combined.columns,
        "Adjusted close must not enter OHLCV projection.",
    )

    print(f"Reference market rows: {len(baseline):,}")
    print(f"New stock rows: {len(stock):,}")
    print(f"Combined input rows: {len(combined):,}")

    print(
        f"Combined instruments: "
        f"{combined['ticker'].nunique()}"
    )

    print("Core OHLCV feature projection: PASSED")
    print("Exact trading-session alignment: PASSED")
    print("Market index coverage: PASSED")

    return combined


# ============================================================
# Original feature preservation
# ============================================================

def verify_reference_consistency(
    features,
    reference,
    symbol,
    candidates,
):

    heading("ORIGINAL FEATURE CONSISTENCY AUDIT")

    columns = CORE_COLUMNS + candidates

    existing = sorted_frame(
        features.loc[
            features["ticker"].ne(symbol),
            columns,
        ].copy()
    )

    expected = sorted_frame(
        reference[columns].copy()
    )

    require(
        len(existing) == len(expected),
        "Existing feature row count changed.",
    )

    pd.testing.assert_frame_equal(
        existing,
        expected,
        check_dtype=True,
        check_exact=True,
    )

    print(
        f"Existing feature observations verified: "
        f"{len(expected):,}"
    )

    print(
        f"Existing candidate feature values verified: "
        f"{len(expected) * len(candidates):,}"
    )

    print("Existing OHLCV inputs: EXACTLY PRESERVED")
    print("Existing engineered features: EXACTLY PRESERVED")
    print("Existing feature drift: NONE DETECTED")


# ============================================================
# Feature completeness helper
# ============================================================

def completeness_report(
    frame,
    dates,
    columns,
    latest_mask,
    selected,
    raw_candidates,
):

    results = []

    for column in columns:

        values = frame[column].to_numpy(dtype=float)

        available = np.isfinite(values)

        first = (
            str(dates.loc[available].min().date())
            if available.any()
            else None
        )

        results.append({
            "feature": column,
            "selected_by_frozen_model": column in selected,
            "raw_candidate": column in raw_candidates,
            "missing_observations": int(
                (~available).sum()
            ),
            "available_observations": int(
                available.sum()
            ),
            "first_available_date": first,
            "latest_value_available": bool(
                available[latest_mask].all()
            ),
        })

    return pd.DataFrame(results)


# ============================================================
# Expanded feature validation
# ============================================================

def build_stock_feature_outputs(
    features,
    symbol,
    candidates,
    selected,
    preprocessor,
    as_of,
):

    heading("EXPANDED STOCK RAW FEATURE VALIDATION")

    stock = sorted_frame(
        features.loc[
            features["ticker"].eq(symbol)
        ].copy()
    )

    require(
        not stock.empty,
        "No expanded stock features generated.",
    )

    require(
        set(TARGET_COLUMNS).isdisjoint(stock.columns),
        "Unexpected prediction targets.",
    )

    raw_values = stock[
        candidates
    ].to_numpy(dtype=float)

    require(
        not np.isinf(raw_values).any(),
        "Infinite raw feature values.",
    )

    complete_raw = np.isfinite(
        raw_values
    ).all(axis=1)

    require(
        bool(complete_raw.any()),
        "No complete raw candidate feature rows.",
    )

    inference_columns = [
        "ticker",
        "trading_date",
        "close",
        *candidates,
    ]

    raw_model_frame = stock[
        inference_columns
    ].copy()

    latest_mask = stock["trading_date"].eq(
        pd.Timestamp(as_of)
    ).to_numpy()

    require(
        int(latest_mask.sum()) == 1,
        "Expected one latest stock inference row.",
    )

    latest = (
        raw_model_frame.loc[latest_mask]
        .copy()
        .reset_index(drop=True)
    )

    original_inference = standardize_storage_types(
        pd.read_parquet(
            ORIGINAL_INFERENCE_PATH
        )
    )

    require(
        list(latest.columns)
        == list(original_inference.columns),
        "Original inference column contract changed.",
    )

    require(
        latest.dtypes.equals(original_inference.dtypes),
        "Original inference dtype contract changed.",
    )

    require(
        np.isfinite(
            latest[["close", *candidates]]
            .to_numpy(dtype=float)
        ).all(),
        "Incomplete latest raw candidate features.",
    )

    print("Raw candidate feature availability: PASSED")
    print("Latest raw inference schema: PASSED")

    # --------------------------------------------------------
    # Derive model features before training-statistic
    # imputation and scaling.
    # --------------------------------------------------------

    heading("DERIVED MODEL FEATURE VALIDATION")

    model_features = build_model_features(
        raw_model_frame,
        candidates,
    )

    require(
        len(model_features) == len(raw_model_frame),
        "Derived model feature row count changed.",
    )

    require(
        model_features.index.equals(
            raw_model_frame.index
        ),
        "Derived model feature row alignment mismatch.",
    )

    missing_selected = [
        name
        for name in selected
        if name not in model_features.columns
    ]

    require(
        not missing_selected,
        "Missing derived or selected model features: "
        f"{missing_selected}",
    )

    selected_unscaled = model_features[
        selected
    ].copy()

    selected_values = (
        selected_unscaled.to_numpy(dtype=float)
    )

    require(
        not np.isinf(selected_values).any(),
        "Infinite selected model feature values.",
    )

    complete_selected = np.isfinite(
        selected_values
    ).all(axis=1)

    require(
        bool(complete_selected.any()),
        "No selected model features available "
        "before imputation.",
    )

    for feature in selected:

        if feature not in candidates:

            print(
                f"Derived selected feature verified: "
                f"{feature}"
            )

    require(
        complete_selected[latest_mask].all(),
        "Latest selected features require imputation.",
    )

    print("Derived model features: PASSED")
    print("Selected feature availability: PASSED")

    print(
        "Complete selected observations before imputation: "
        f"{int(complete_selected.sum()):,}"
    )

    # --------------------------------------------------------
    # Apply frozen preprocessing without fitting anything.
    # Verify transformed inputs, but do not generate
    # predictions or publish transformed training data.
    # --------------------------------------------------------

    heading("FROZEN PREPROCESSING COMPATIBILITY")

    transformed = apply_preprocessor(
        raw_model_frame,
        preprocessor,
    )

    require(
        len(transformed) == len(raw_model_frame),
        "Frozen preprocessing changed row count.",
    )

    require(
        transformed.index.equals(
            raw_model_frame.index
        ),
        "Frozen preprocessing changed row alignment.",
    )

    transformed_selected = transformed[
        selected
    ].copy()

    require(
        list(transformed_selected.columns) == selected,
        "Frozen selected feature ordering mismatch.",
    )

    require(
        np.isfinite(
            transformed_selected.to_numpy(dtype=float)
        ).all(),
        "Invalid transformed model inputs.",
    )

    latest_transformed = apply_preprocessor(
        latest,
        preprocessor,
    )[selected].copy()

    require(
        latest_transformed.shape == (1, len(selected)),
        "Latest transformed feature shape mismatch.",
    )

    np.testing.assert_allclose(
        transformed_selected.loc[
            latest_mask
        ].to_numpy(dtype=float),
        latest_transformed.to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
    )

    print("Frozen preprocessing: PASSED")
    print("Unseen-stock preprocessing: PASSED")
    print("Selected feature order: PASSED")
    print(
        "Transformed model input shape: "
        f"{transformed_selected.shape}"
    )

    print(
        "Latest transformed model input shape: "
        f"{latest_transformed.shape}"
    )

    print("Training statistic fitting: NOT PERFORMED")
    print("Model predictions: NOT PERFORMED")

    # --------------------------------------------------------
    # Completeness reports
    # --------------------------------------------------------

    raw_completeness = completeness_report(
        stock,
        stock["trading_date"],
        candidates,
        latest_mask,
        selected,
        candidates,
    )

    selected_completeness = completeness_report(
        selected_unscaled,
        stock["trading_date"],
        selected,
        latest_mask,
        selected,
        candidates,
    )

    forecast_session = pd.Timestamp(
        next_trading_session(as_of)
    ).date()

    require(
        forecast_session > as_of,
        "Invalid forecast session.",
    )

    summary = {
        "stock_feature_observations": len(stock),
        "candidate_features": len(candidates),
        "selected_features": len(selected),
        "derived_selected_features": [
            name
            for name in selected
            if name not in candidates
        ],
        "complete_candidate_rows": int(
            complete_raw.sum()
        ),
        "complete_selected_rows_before_imputation": int(
            complete_selected.sum()
        ),
        "transformed_selected_rows": len(
            transformed_selected
        ),
        "first_complete_candidate_date": str(
            stock.loc[
                complete_raw,
                "trading_date",
            ].min().date()
        ),
        "first_complete_selected_date": str(
            stock.loc[
                complete_selected,
                "trading_date",
            ].min().date()
        ),
        "latest_inference_rows": len(latest),
        "latest_inference_columns": len(latest.columns),
        "latest_transformed_columns": len(
            latest_transformed.columns
        ),
        "market_as_of": as_of.isoformat(),
        "next_forecast_session": (
            forecast_session.isoformat()
        ),
    }

    heading("EXPANDED STOCK FEATURE SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    return (
        stock,
        latest,
        raw_completeness,
        selected_completeness,
        summary,
    )


# ============================================================
# Existing version integrity
# ============================================================

def verify_existing_version(directory, identity):

    manifest = read_json(
        directory / "expanded_feature_manifest.json"
    )

    require(
        manifest["version_identity"] == identity,
        "Existing expanded feature identity mismatch.",
    )

    require(
        manifest["version_id"] == directory.name,
        "Expanded feature version mismatch.",
    )

    require(
        set(manifest["output_hashes"])
        == set(OUTPUT_FILENAMES),
        "Unexpected expanded feature inventory.",
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            file_sha256(directory / filename) == checksum,
            f"Expanded artifact checksum mismatch: {filename}",
        )

    require(
        manifest["production_forecast_eligible"] is False,
        "Unexpected expanded forecast approval.",
    )

    print("Existing expanded feature version: VERIFIED")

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
        "--history-version",
        required=True,
    )

    parser.add_argument(
        "--market-as-of",
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    symbol = args.symbol.strip().upper()

    as_of = date.fromisoformat(
        args.market_as_of
    )

    heading("EXPERIMENTAL EXPANDED FEATURE ENGINEERING")

    print(f"Stock: {symbol}")
    print(f"Market version: {as_of}")

    print(
        "Execution mode: "
        + ("EXECUTE" if args.execute else "DRY RUN")
    )

    protected_hashes = {}

    project_hashes = capture_protected_hashes()

    history = load_corrected_stock(
        symbol,
        args.history_version,
        as_of,
        protected_hashes,
    )

    (
        baseline_raw,
        reference_features,
        feature_manifest,
    ) = load_reference_data(
        as_of,
        protected_hashes,
    )

    (
        candidates,
        selected,
        preprocessor,
    ) = load_feature_contract(
        feature_manifest,
        protected_hashes,
    )

    protect_file(
        Path(__file__),
        protected_hashes,
    )

    combined = prepare_expanded_inputs(
        baseline_raw,
        history,
        symbol,
    )

    heading("REUSING THE ORIGINAL FEATURE PIPELINE")

    features = generate_operational_features(
        combined,
        candidates,
    )

    verify_reference_consistency(
        features,
        reference_features,
        symbol,
        candidates,
    )

    (
        stock_features,
        latest,
        raw_completeness,
        selected_completeness,
        summary,
    ) = build_stock_feature_outputs(
        features,
        symbol,
        candidates,
        selected,
        preprocessor,
        as_of,
    )

    require(
        len(stock_features) == len(history),
        "Expanded stock observation count changed.",
    )

    identity = {
        "schema_version": 2,
        "symbol": symbol,
        "corrected_history_version":
            args.history_version,
        "market_as_of": as_of.isoformat(),
        "candidate_features": candidates,
        "selected_features": selected,
        "feature_input_columns": CORE_COLUMNS,
        "input_hashes": protected_hashes,
        "publication_scope":
            "experimental_unseen_stock_features",
    }

    identifier = version_id(identity)

    directory = OUTPUT_DIR / symbol / identifier

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    print(f"\nExpanded feature version: {identifier}")
    print(f"Output directory: {directory}")

    if directory.exists():

        verify_existing_version(
            directory,
            identity,
        )

        print("Duplicate expanded feature version: PREVENTED")

        print("\nEXPANDED STOCK FEATURES: ALREADY AVAILABLE")

        return

    if not args.execute:

        print("Expanded features calculated in memory: YES")
        print("Frozen preprocessing validated: YES")
        print("New dataset published: NO")
        print("Original research datasets: UNCHANGED")
        print("Prediction targets generated: NO")
        print("Model retraining: NOT PERFORMED")

        print(
            "\nEXPANDED FEATURE ENGINEERING DRY RUN: COMPLETE"
        )

        return

    heading("EXPANDED FEATURE VERSION PUBLICATION")

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="ef_",
        dir=directory.parent,
    ) as temporary:

        staging = Path(temporary) / "publish"

        staging.mkdir()

        write_verified_parquet(
            stock_features,
            staging / "stock_features.parquet",
        )

        write_verified_parquet(
            latest,
            staging / "latest_features.parquet",
        )

        raw_completeness.to_csv(
            staging / "feature_completeness.csv",
            index=False,
        )

        selected_completeness.to_csv(
            staging / "selected_feature_completeness.csv",
            index=False,
        )

        output_hashes = {
            filename: file_sha256(staging / filename)
            for filename in OUTPUT_FILENAMES
        }

        manifest = {
            "version_identity": identity,
            "version_id": identifier,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "summary": summary,
            "output_hashes": output_hashes,
            "original_feature_definitions_preserved": True,
            "original_feature_values_preserved": True,
            "future_truncation_validation_passed": True,
            "market_context_alignment_passed": True,
            "latest_feature_contract_passed": True,
            "derived_model_feature_validation_passed": True,
            "frozen_preprocessing_validation_passed": True,
            "adjusted_close_required": False,
            "adjusted_close_imputed": False,
            "targets_generated": False,
            "model_predictions_generated": False,
            "model_retraining_performed": False,
            "preprocessor_refitted": False,
            "unseen_stock_model_validation_completed": False,
            "full_historical_price_basis_verified": False,
            "prospective_forecast": False,
            "production_forecast_eligible": False,
            "live_forecasting_enabled": False,
        }

        write_json(
            staging / "expanded_feature_manifest.json",
            manifest,
        )

        verify_hashes(protected_hashes)
        verify_protected_hashes(project_hashes)

        require(
            not directory.exists(),
            "Expanded feature version already exists.",
        )

        staging.rename(directory)

    verify_existing_version(
        directory,
        identity,
    )

    verify_hashes(protected_hashes)
    verify_protected_hashes(project_hashes)

    heading("FINAL SUMMARY")

    print(f"Stock: {symbol}")

    print(
        f"Expanded feature observations: "
        f"{len(stock_features):,}"
    )

    print(f"Candidate features: {len(candidates)}")
    print(f"Selected model features: {len(selected)}")

    print(
        f"Latest inference observations: "
        f"{len(latest)}"
    )

    print("Original feature definitions: PRESERVED")
    print("Original feature values: EXACTLY PRESERVED")
    print("Market context alignment: PASSED")
    print("Future truncation validation: PASSED")
    print("Derived model features: PASSED")
    print("Frozen preprocessing: PASSED")
    print("Adjusted close imputation: NOT PERFORMED")
    print("Prediction targets: NOT GENERATED")
    print("Model predictions: NOT GENERATED")
    print("Model retraining: NOT PERFORMED")
    print("Preprocessor refitting: NOT PERFORMED")
    print("Unseen-stock model evaluation: PENDING")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(f"Expanded feature directory: {directory}")

    print(
        "\nEXPERIMENTAL EXPANDED FEATURE ENGINEERING: PASSED"
    )


if __name__ == "__main__":

    main()
