from __future__ import annotations

import argparse
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from src.features import expanded_features as original
from src.features import operational_features as operational

from src.features.feature_pipeline import (
    build_complete_features,
    validate_complete_features,
    standardize_storage_types,
)

from src.features.prediction_targets import (
    TARGET_COLUMNS,
    validate_trading_sessions,
)

from src.ingestion.on_demand_reconciliation import (
    heading,
    require,
    file_sha256,
    write_json,
    version_id,
    verify_hashes,
)

from src.ingestion.daily_pipeline import (
    capture_protected_hashes,
    verify_protected_hashes,
)


# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = original.OUTPUT_DIR

SCHEMA_VERSION = 3

ORDERING_POLICY = (
    "validate_exact_feature_membership_then_restore_frozen_order"
)


# ============================================================
# Frozen feature ordering
# ============================================================

def restore_frozen_feature_order(
    raw,
    features,
    candidates,
):

    require(
        raw.columns.is_unique,
        "Duplicate raw input columns.",
    )

    require(
        features.columns.is_unique,
        "Duplicate generated feature columns.",
    )

    require(
        len(candidates) == len(set(candidates)),
        "Duplicate frozen candidate features.",
    )

    raw_columns = list(
        raw.columns
    )

    require(
        set(raw_columns).isdisjoint(candidates),
        "Raw and engineered feature contracts overlap.",
    )

    actual_features = [
        column
        for column in features.columns
        if column not in raw_columns
    ]

    missing = sorted(
        set(candidates) - set(actual_features)
    )

    unexpected = sorted(
        set(actual_features) - set(candidates)
    )

    print(
        f"Expected candidate features: {len(candidates)}"
    )

    print(
        f"Actual candidate features: {len(actual_features)}"
    )

    print(f"Missing candidate features: {missing}")
    print(f"Unexpected candidate features: {unexpected}")

    require(
        not missing,
        "Frozen candidate features are missing.",
    )

    require(
        not unexpected,
        "Unexpected candidate features generated.",
    )

    require(
        len(actual_features) == len(candidates),
        "Candidate feature count mismatch.",
    )

    expected_columns = [
        *raw_columns,
        *candidates,
    ]

    require(
        set(features.columns)
        == set(expected_columns),
        "Complete feature schema mismatch.",
    )

    require(
        len(features.columns)
        == len(expected_columns),
        "Complete feature column count mismatch.",
    )

    order_changed = (
        actual_features != candidates
    )

    if order_changed:

        differences = [
            {
                "position": index,
                "expected": expected,
                "actual": actual,
            }
            for index, (expected, actual)
            in enumerate(
                zip(
                    candidates,
                    actual_features,
                )
            )
            if expected != actual
        ]

        print(
            "Feature ordering discrepancy detected."
        )

        print(
            f"Different feature positions: {len(differences)}"
        )

        print(
            pd.DataFrame(differences)
            .head(25)
            .to_string(index=False)
        )

    else:

        print(
            "Feature ordering already matches "
            "the frozen contract."
        )

    # Explicitly select columns by their verified names.
    # No feature calculations or values are changed.

    restored = features[
        expected_columns
    ].copy()

    pd.testing.assert_frame_equal(
        restored[features.columns],
        features,
        check_dtype=True,
        check_exact=True,
    )

    require(
        list(restored.columns)
        == expected_columns,
        "Frozen feature ordering restoration failed.",
    )

    print("Exact feature membership: PASSED")
    print("Frozen feature ordering: PASSED")
    print("Feature values during reordering: EXACTLY PRESERVED")
    print("Feature definitions modified: NO")

    return restored, order_changed


# ============================================================
# Self-tests
# ============================================================

def run_self_tests():

    raw = pd.DataFrame({
        "ticker": ["TEST"],
        "close": [100.0],
    })

    generated = raw.copy()

    generated["feature_b"] = 2.0

    generated["feature_a"] = 1.0

    restored, changed = (
        restore_frozen_feature_order(
            raw,
            generated,
            [
                "feature_a",
                "feature_b",
            ],
        )
    )

    require(
        changed,
        "Ordering discrepancy detection failed.",
    )

    require(
        list(restored.columns) == [
            "ticker",
            "close",
            "feature_a",
            "feature_b",
        ],
        "Feature ordering self-test failed.",
    )

    require(
        restored.iloc[0]["feature_a"] == 1.0
        and restored.iloc[0]["feature_b"] == 2.0,
        "Feature value preservation self-test failed.",
    )

    try:

        restore_frozen_feature_order(
            raw,
            generated,
            [
                "feature_a",
                "feature_c",
            ],
        )

    except RuntimeError:

        pass

    else:

        raise RuntimeError(
            "Missing or unexpected feature protection failed."
        )

    print("\nFeature reordering self-test: PASSED")
    print("Feature value preservation self-test: PASSED")
    print("Incorrect feature name rejection: PASSED")


# ============================================================
# Expanded operational feature generation
# ============================================================

def generate_expanded_features(
    raw,
    candidates,
):

    heading("EXPANDED FEATURE GENERATION V2")

    generated = build_complete_features(
        raw.copy()
    )

    # Preserve the full original validation procedure,
    # including future truncation tests, before changing
    # the physical column layout.

    actual_features = validate_complete_features(
        raw,
        generated,
    )

    require(
        len(actual_features)
        == len(candidates),
        "Unexpected feature count.",
    )

    heading("FROZEN FEATURE ORDER NORMALIZATION")

    restored, order_changed = (
        restore_frozen_feature_order(
            raw,
            generated,
            candidates,
        )
    )

    require(
        set(TARGET_COLUMNS).isdisjoint(
            restored.columns
        ),
        "Unexpected prediction target columns.",
    )

    restored = standardize_storage_types(
        restored
    )

    restored = operational.sort_market_frame(
        restored
    )

    validate_trading_sessions(
        restored[
            original.KEY_COLUMNS
        ].copy()
    )

    require(
        [
            column
            for column in restored.columns
            if column not in raw.columns
        ] == candidates,
        "Final frozen feature ordering mismatch.",
    )

    print("Trading calendar alignment: PASSED")
    print("Original validation procedure: PRESERVED")
    print("Prediction target isolation: PASSED")

    return restored, order_changed


# ============================================================
# Versioned publication
# ============================================================

def publish_version(
    directory,
    identity,
    stock_features,
    latest,
    raw_completeness,
    selected_completeness,
    summary,
    order_changed,
    protected_hashes,
    project_hashes,
):

    directory.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="ef2_",
        dir=directory.parent,
    ) as temporary:

        staging = (
            Path(temporary) / "publish"
        )

        staging.mkdir()

        original.write_verified_parquet(
            stock_features,
            staging / "stock_features.parquet",
        )

        original.write_verified_parquet(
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
            filename: file_sha256(
                staging / filename
            )
            for filename in original.OUTPUT_FILENAMES
        }

        manifest = {
            "version_identity": identity,
            "version_id": directory.name,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "summary": summary,
            "output_hashes": output_hashes,
            "feature_ordering_policy": ORDERING_POLICY,
            "feature_order_normalization_applied":
                order_changed,
            "exact_candidate_membership_verified": True,
            "feature_reordering_values_preserved": True,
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

        verify_hashes(
            protected_hashes
        )

        verify_protected_hashes(
            project_hashes
        )

        require(
            not directory.exists(),
            "Existing feature version cannot be overwritten.",
        )

        staging.rename(
            directory
        )

    original.verify_existing_version(
        directory,
        identity,
    )

    verify_hashes(
        protected_hashes
    )

    verify_protected_hashes(
        project_hashes
    )

    print(
        "Expanded feature version publication: PASSED"
    )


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

    heading("EXPANDED STOCK FEATURE ENGINEERING V2")

    print(f"Stock: {symbol}")

    print(f"Market version: {as_of}")

    print(
        "Execution mode: "
        + (
            "EXECUTE"
            if args.execute
            else "DRY RUN"
        )
    )

    heading("FEATURE ORDERING SELF-TESTS")

    run_self_tests()

    protected_hashes = {}

    project_hashes = capture_protected_hashes()

    original.protect_file(
        Path(original.__file__),
        protected_hashes,
    )

    original.protect_file(
        Path(operational.__file__),
        protected_hashes,
    )

    original.protect_file(
        Path(__file__),
        protected_hashes,
    )

    try:

        history = original.load_corrected_stock(
            symbol,
            args.history_version,
            as_of,
            protected_hashes,
        )

        (
            baseline_raw,
            reference_features,
            feature_manifest,
        ) = original.load_reference_data(
            as_of,
            protected_hashes,
        )

        (
            candidates,
            selected,
            preprocessor,
        ) = original.load_feature_contract(
            feature_manifest,
            protected_hashes,
        )

        combined = original.prepare_expanded_inputs(
            baseline_raw,
            history,
            symbol,
        )

        features, order_changed = (
            generate_expanded_features(
                combined,
                candidates,
            )
        )

        # Strict comparison with every existing
        # reference feature value remains mandatory.

        original.verify_reference_consistency(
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
        ) = original.build_stock_feature_outputs(
            features,
            symbol,
            candidates,
            selected,
            preprocessor,
            as_of,
        )

        require(
            len(stock_features) == len(history),
            "Expanded feature observation count mismatch.",
        )

        identity = {
            "schema_version": SCHEMA_VERSION,
            "symbol": symbol,
            "corrected_history_version":
                args.history_version,
            "market_as_of":
                as_of.isoformat(),
            "candidate_features":
                candidates,
            "selected_features":
                selected,
            "feature_input_columns":
                original.CORE_COLUMNS,
            "feature_ordering_policy":
                ORDERING_POLICY,
            "input_hashes":
                protected_hashes,
            "publication_scope":
                "experimental_unseen_stock_features",
        }

        identifier = version_id(
            identity
        )

        directory = (
            OUTPUT_DIR
            / symbol
            / identifier
        )

        heading("EXPANDED FEATURE VERSION")

        print(f"Feature version: {identifier}")
        print(f"Output directory: {directory}")

        verify_hashes(
            protected_hashes
        )

        verify_protected_hashes(
            project_hashes
        )

        if directory.exists():

            original.verify_existing_version(
                directory,
                identity,
            )

            print(
                "Duplicate expanded feature version: PREVENTED"
            )

            print(
                "\nEXPANDED FEATURES V2: ALREADY AVAILABLE"
            )

            return

        if not args.execute:

            print("Feature generation: VERIFIED IN MEMORY")
            print("New artifacts published: NO")
            print("Model training: NOT PERFORMED")

            print(
                "\nEXPANDED FEATURES V2 DRY RUN: PASSED"
            )

            return

        heading("EXPANDED FEATURE VERSION PUBLICATION")

        publish_version(
            directory,
            identity,
            stock_features,
            latest,
            raw_completeness,
            selected_completeness,
            summary,
            order_changed,
            protected_hashes,
            project_hashes,
        )

        heading("FINAL SUMMARY")

        print(f"Stock: {symbol}")

        print(
            f"Historical feature observations: "
            f"{len(stock_features):,}"
        )

        print(
            f"Raw candidate features: {len(candidates)}"
        )

        print(
            f"Selected model features: {len(selected)}"
        )

        print(
            "Feature order normalization applied: "
            f"{order_changed}"
        )

        print("Original feature values: EXACTLY PRESERVED")
        print("Frozen model feature contract: PASSED")
        print("Prediction targets generated: NO")
        print("Model predictions generated: NO")
        print("Model retraining: NOT PERFORMED")
        print("Production approval: NOT GRANTED")
        print("Live forecasting: DISABLED")

        print(f"Expanded feature version: {identifier}")

        print(
            "\nEXPANDED STOCK FEATURES V2: PASSED"
        )

    finally:

        verify_hashes(
            protected_hashes
        )

        verify_protected_hashes(
            project_hashes
        )


if __name__ == "__main__":

    main()
    