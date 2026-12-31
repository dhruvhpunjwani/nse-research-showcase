from __future__ import annotations

import argparse
import subprocess
import sys

from datetime import date
from pathlib import Path
from dataclasses import dataclass

import pandas as pd

from src.ingestion import forecast_readiness as readiness
from src.ingestion import on_demand_history as acquisition
from src.ingestion import on_demand_reconciliation as reconciliation
from src.ingestion import history_recovery_review as recovery
from src.ingestion import corporate_action_validation as corporate
from src.ingestion import history_correction as correction

from src.features import expanded_features as features

from src.evaluation import unseen_stock_evaluation as evaluation

from src.forecasting import expanded_stock_forecast as forecast
from src.forecasting import watchlist_forecasts as dispatcher

from src.ingestion.on_demand_reconciliation import (
    ROOT,
    heading,
    require,
    read_json,
    file_sha256,
    version_id,
    verify_hashes,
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

@dataclass(frozen=True)
class Stage:

    name: str
    module: str
    output_dir: Path
    manifest_name: str
    verifier: object


RECONCILIATION = Stage(
    "historical_reconciliation",
    "src.ingestion.on_demand_reconciliation",
    reconciliation.OUTPUT_DIR,
    "reconciliation_manifest.json",
    reconciliation.verify_existing,
)

RECOVERY = Stage(
    "historical_recovery_review",
    "src.ingestion.history_recovery_review",
    recovery.OUTPUT_DIR,
    "recovery_manifest.json",
    recovery.verify_review,
)

CLEAN_RECOVERY = Stage(
    "historical_recovery_review",
    "src.ingestion.clean_history",
    recovery.OUTPUT_DIR,
    "recovery_manifest.json",
    recovery.verify_review,
)

CLEAN_CORRECTION = Stage(
    "historical_correction",
    "src.ingestion.clean_history",
    correction.OUTPUT_DIR,
    "correction_manifest.json",
    correction.verify_corrected_version,
)


CORPORATE = Stage(
    "corporate_action_validation",
    "src.ingestion.corporate_action_validation",
    corporate.OUTPUT_DIR,
    "corporate_action_manifest.json",
    corporate.verify_existing_version,
)

CORRECTION = Stage(
    "historical_correction",
    "src.ingestion.history_correction",
    correction.OUTPUT_DIR,
    "correction_manifest.json",
    correction.verify_corrected_version,
)

FEATURES = Stage(
    "expanded_feature_engineering",
    "src.features.expanded_features_v2",
    features.OUTPUT_DIR,
    "expanded_feature_manifest.json",
    features.verify_existing_version,
)

EVALUATION = Stage(
    "unseen_stock_evaluation",
    "src.evaluation.unseen_stock_evaluation",
    evaluation.OUTPUT_DIR,
    "evaluation_manifest.json",
    evaluation.verify_existing_evaluation,
)

FORECAST = Stage(
    "expanded_historical_forecast",
    "src.forecasting.expanded_stock_forecast",
    forecast.OUTPUT_DIR,
    "forecast_manifest.json",
    forecast.verify_existing_forecast,
)


# ============================================================
# Controlled onboarding interruption
# ============================================================

class OnboardingPause(Exception):

    def __init__(
        self,
        status,
        message,
    ):

        super().__init__(message)

        self.status = status


def pause(status, message):

    raise OnboardingPause(
        status,
        message,
    )


# ============================================================
# General utilities
# ============================================================

def normalize_date(value):

    return pd.Timestamp(value).date()


def matches_identity(
    identity,
    expected,
):

    return all(
        key in identity
        and identity[key] == value
        for key, value in expected.items()
    )


def validate_version(identifier):

    require(
        len(identifier) == 16
        and all(
            character in "0123456789abcdef"
            for character in identifier
        ),
        f"Invalid artifact version: {identifier}",
    )


def protect_artifact(
    directory,
    manifest_name,
    manifest,
    protected,
):

    path = directory / manifest_name

    protected[str(path)] = file_sha256(
        path
    )

    for filename, checksum in manifest[
        "output_hashes"
    ].items():

        require(
            Path(filename).name == filename
            and filename not in {".", ".."},
            "Invalid artifact filename.",
        )

        protected[
            str(directory / filename)
        ] = checksum

    verify_hashes(protected)


def record_stage(
    records,
    stage,
    status,
    identifier="",
    message="",
):

    records.append({
        "stage": stage,
        "status": status,
        "version": identifier,
        "message": message,
    })

    print(f"Stage: {stage}")
    print(f"Status: {status}")

    if identifier:

        print(f"Version: {identifier}")

    if message:

        print(f"Message: {message}")


# ============================================================
# Isolated command execution
# ============================================================

def build_command(
    module,
    arguments,
):

    return [
        sys.executable,
        "-u",
        "-m",
        module,
        *[str(value) for value in arguments],
        "--execute",
    ]


def run_command(
    module,
    arguments,
    execute,
    stage_name,
):

    command = build_command(
        module,
        arguments,
    )

    print(
        "Proposed command:"
    )

    print(
        subprocess.list2cmdline(command)
    )

    if not execute:

        pause(
            "execution_required",
            f"Stage '{stage_name}' requires execution. "
            "Run onboarding with --execute to continue.",
        )

    print(
        f"\nStarting stage: {stage_name}"
    )

    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        timeout=3600,
    )

    require(
        completed.returncode == 0,
        (
            f"Stage '{stage_name}' failed "
            f"with exit code {completed.returncode}."
        ),
    )

    print(
        f"Stage process completed: {stage_name}"
    )


# ============================================================
# Version discovery and validation
# ============================================================

def discover_versions(
    stage,
    symbol,
    expected_identity,
):

    directory = stage.output_dir / symbol

    if not directory.is_dir():

        return []

    matches = []

    for candidate_directory in sorted(
        directory.iterdir()
    ):

        if not candidate_directory.is_dir():

            continue

        identifier = candidate_directory.name

        if (
            len(identifier) != 16
            or any(
                character not in "0123456789abcdef"
                for character in identifier
            )
        ):

            # Ignore temporary publication directories.

            continue

        manifest_path = (
            candidate_directory
            / stage.manifest_name
        )

        require(
            manifest_path.is_file(),
            (
                "Incomplete published version: "
                f"{candidate_directory}"
            ),
        )

        manifest = read_json(
            manifest_path
        )

        identity = manifest["version_identity"]

        require(
            manifest["version_id"] == identifier,
            "Artifact version mismatch.",
        )

        require(
            identity["symbol"] == symbol,
            "Artifact symbol mismatch.",
        )

        require(
            version_id(identity) == identifier,
            "Artifact identity checksum mismatch.",
        )

        if matches_identity(
            identity,
            expected_identity,
        ):

            matches.append(
                (
                    candidate_directory,
                    manifest,
                )
            )

    return matches


def verify_stage(
    stage,
    directory,
    manifest,
    protected,
):

    identity = manifest["version_identity"]

    verify_hashes(
        identity["input_hashes"]
    )

    stage.verifier(
        directory,
        identity,
    )

    require(
        manifest["production_forecast_eligible"]
        is False,
        "Unexpected production eligibility.",
    )

    require(
        manifest["live_forecasting_enabled"]
        is False,
        "Unexpected live forecasting approval.",
    )

    if "official_source_hashes" in manifest:

        verify_hashes(
            manifest["official_source_hashes"]
        )

    protect_artifact(
        directory,
        stage.manifest_name,
        manifest,
        protected,
    )

    return manifest


def locate_existing(
    stage,
    symbol,
    expected_identity,
):

    matches = discover_versions(
        stage,
        symbol,
        expected_identity,
    )

    require(
        len(matches) <= 1,
        (
            "Multiple compatible versions for "
            f"{stage.name}. "
            "Explicit version review required."
        ),
    )

    return (
        matches[0]
        if matches
        else None
    )


def resolve_stage(
    stage,
    symbol,
    expected_identity,
    arguments,
    execute,
    records,
    protected,
):

    heading(
        stage.name.upper()
    )

    existing = locate_existing(
        stage,
        symbol,
        expected_identity,
    )

    created = False

    if existing is None:

        run_command(
            stage.module,
            arguments,
            execute,
            stage.name,
        )

        created = True

        existing = locate_existing(
            stage,
            symbol,
            expected_identity,
        )

        require(
            existing is not None,
            (
                "Successful process did not publish "
                f"the required version: {stage.name}"
            ),
        )

    directory, manifest = existing

    manifest = verify_stage(
        stage,
        directory,
        manifest,
        protected,
    )

    identifier = directory.name

    record_stage(
        records,
        stage.name,
        (
            "created_and_verified"
            if created
            else "existing_version_verified"
        ),
        identifier,
    )

    return identifier, manifest


# ============================================================
# Initial security and market readiness
# ============================================================

def validate_onboarding_request(
    symbol,
    snapshot_date,
):

    heading("ONBOARDING SECURITY AND MARKET READINESS")

    candidates, security_version = (
        readiness.load_current_security_master(
            snapshot_date
        )
    )

    market = readiness.inspect_market_history()

    inventory = readiness.build_readiness_inventory(
        candidates,
        market,
    )

    selected = inventory.loc[
        inventory["symbol"].eq(symbol)
    ]

    if selected.empty:

        pause(
            "unknown_symbol",
            f"{symbol} is not in the current catalogue.",
        )

    require(
        len(selected) == 1,
        "Ambiguous security identity.",
    )

    candidate = selected.iloc[0].to_dict()

    status = candidate["readiness_status"]

    print(f"Security master version: {security_version}")
    print(f"Official ISIN: {candidate['official_isin']}")
    print(f"Provider symbol: {candidate['provider_symbol']}")
    print(f"Readiness status: {status}")

    if status == (
        "existing_research_pilot_experimental"
    ):

        pause(
            "existing_research_stock",
            "Use the existing research-pilot "
            "forecasting pathway.",
        )

    if status != (
        "historical_data_acquisition_required"
    ):

        pause(
            status,
            "Security does not currently qualify "
            "for this onboarding pathway.",
        )

    dispatcher.validate_symbol_path(
        symbol
    )

    require(
        bool(candidate["official_isin"]),
        "Official security ISIN unavailable.",
    )

    latest = normalize_date(
        market["latest_market_date"]
    )

    expected = normalize_date(
        market["expected_market_date"]
    )

    if latest != expected:

        pause(
            "market_data_stale",
            "Complete the verified daily market update first.",
        )

    forecast_session = normalize_date(
        next_trading_session(latest)
    )

    return (
        candidate,
        latest,
        forecast_session,
    )


# ============================================================
# Stage 1: Historical acquisition
# ============================================================

def resolve_acquisition(
    symbol,
    snapshot_date,
    execute,
    records,
    protected,
):

    heading("HISTORICAL DATA ACQUISITION")

    request = acquisition.prepare_request(
        symbol,
        snapshot_date,
    )

    existing = (
        acquisition.verify_existing_acquisition(
            request
        )
    )

    if not existing:

        run_command(
            "src.ingestion.on_demand_history",
            [
                "--snapshot-date",
                snapshot_date.isoformat(),
                "--symbol",
                symbol,
            ],
            execute,
            "historical_acquisition",
        )

        require(
            acquisition.verify_existing_acquisition(
                request
            ),
            "Acquisition publication not verified.",
        )

    directory = request["directory"]

    manifest = read_json(
        directory / "history_manifest.json"
    )

    protect_artifact(
        directory,
        "history_manifest.json",
        manifest,
        protected,
    )

    identifier = request["version_id"]

    validate_version(identifier)

    record_stage(
        records,
        "historical_acquisition",
        (
            "existing_version_verified"
            if existing
            else "created_and_verified"
        ),
        identifier,
    )

    return identifier


# ============================================================
# Reconciliation quality protection
# ============================================================

def validate_reconciliation_gate(
    manifest,
):

    summary = manifest["summary"]

    require(
        manifest[
            "official_reference_checks_completed"
        ] is True,
        "Official reference assessment incomplete.",
    )

    if int(
        summary["overlap_sessions"]
    ) == 0:

        pause(
            "provider_overlap_required",
            "No three-source provider overlap available.",
        )

    if int(
        summary["three_source_matches"]
    ) != int(
        summary["overlap_sessions"]
    ):

        pause(
            "reconciliation_review_required",
            "Not all provider overlap sessions "
            "match the official reference.",
        )

    require(
        int(summary["official_isin_matches"])
        == int(summary["reference_sessions"]),
        "Official identity correspondence incomplete.",
    )

    print(
        "Reconciliation onboarding gate: PASSED"
    )


# ============================================================
# Recovery quality protection
# ============================================================

def validate_recovery_gate(
    manifest,
    missing,
    zero_volume,
):

    summary = manifest["summary"]

    total = len(
        set(missing) | set(zero_volume)
    )

    require(
        int(summary["recovery_candidates"]) == total,
        "Recovery candidate coverage mismatch.",
    )

    if int(
        summary["anchor_compatible_candidates"]
    ) != total:

        pause(
            "historical_recovery_review_required",
            "One or more recovery candidates "
            "lack compatible neighbouring references.",
        )

    print(
        "Recovery onboarding gate: PASSED"
    )


# ============================================================
# Complete stock onboarding workflow
# ============================================================

def onboard_stock(
    symbol,
    snapshot_date,
    execute=False,
    corporate_action_source=None,
    legacy_sessions=None,
    confirm_reference_formats=False,
):

    symbol = dispatcher.normalize_symbol(
        symbol
    )

    legacy_sessions = sorted(
        set(legacy_sessions or [])
    )

    records = []

    project_hashes = capture_protected_hashes()

    protected = {}

    forecast.protect_existing_forecasts(
        protected
    )

    final_status = "not_started"

    final_message = ""

    market_as_of = ""

    target_session = ""

    try:

        (
            candidate,
            latest,
            forecast_session,
        ) = validate_onboarding_request(
            symbol,
            snapshot_date,
        )

        market_as_of = latest.isoformat()

        target_session = forecast_session.isoformat()

        base_args = [
            "--symbol",
            symbol,
        ]

        # ----------------------------------------------------
        # Acquisition
        # ----------------------------------------------------

        acquisition_version = resolve_acquisition(
            symbol,
            snapshot_date,
            execute,
            records,
            protected,
        )

        (
            acquisition_identity,
            history,
            acquisition_hashes,
            expected_sessions,
            missing,
            unexpected,
            zero_volume,
        ) = reconciliation.load_acquisition(
            symbol,
            acquisition_version,
        )

        protected.update(
            acquisition_hashes
        )

        verify_hashes(protected)

        require(
            acquisition_identity[
                "expected_official_isin"
            ] == candidate["official_isin"],
            "Acquisition official ISIN mismatch.",
        )

        require(
            acquisition_identity[
                "global_datafeeds_symbol"
            ] == candidate["provider_symbol"],
            "Acquisition provider mapping mismatch.",
        )

        require(
            acquisition_identity[
                "requested_end_date"
            ] == market_as_of,
            "Acquisition market date mismatch.",
        )

        print(
            f"Historical records: {len(history):,}"
        )

        print(f"Missing sessions: {missing}")
        print(f"Zero-volume sessions: {zero_volume}")
        print(f"Unexpected sessions: {unexpected}")

        acquisition_args = [
            *base_args,
            "--acquisition-version",
            acquisition_version,
        ]

        # ----------------------------------------------------
        # Reconciliation
        # ----------------------------------------------------

        reconciliation_version, recon_manifest = (
            resolve_stage(
                RECONCILIATION,
                symbol,
                {
                    "acquisition_version":
                        acquisition_version,
                },
                acquisition_args,
                execute,
                records,
                protected,
            )
        )

        validate_reconciliation_gate(
            recon_manifest
        )

        # ----------------------------------------------------
        # Recovery review
        # ----------------------------------------------------

        targets = sorted(
            set(missing) | set(zero_volume)
        )

        require(
            set(legacy_sessions).issubset(
                set(targets)
            ),
            "Legacy reference dates must be actual "
            "historical anomaly dates.",
        )

        recovery_expected = {
            "acquisition_version":
                acquisition_version,
            "reconciliation_version":
                reconciliation_version,
        }

        existing_recovery = locate_existing(
            RECOVERY,
            symbol,
            recovery_expected,
        )

        if existing_recovery is None:

            if targets and not confirm_reference_formats:

                pause(
                    "reference_format_confirmation_required",
                    (
                        "Review the required official "
                        f"reference dates: {targets}. "
                        "Supply legacy-session dates where "
                        "appropriate and explicitly confirm "
                        "reference formats."
                    ),
                )

        else:

            existing_identity = (
                existing_recovery[1]["version_identity"]
            )

            recorded_legacy = sorted(
                item["target_session"]
                for item in existing_identity[
                    "review_plan"
                ]
                if item["reference_format"]
                == "legacy_bhavcopy"
            )

            if legacy_sessions:

                require(
                    legacy_sessions == recorded_legacy,
                    "Specified legacy sessions differ "
                    "from existing recovery evidence.",
                )

        recovery_args = [
            *acquisition_args,
            "--reconciliation-version",
            reconciliation_version,
        ]

        for session in legacy_sessions:

            recovery_args.extend([
                "--legacy-session",
                session,
            ])

        recovery_stage = (
            RECOVERY if targets else CLEAN_RECOVERY
        )

        if not targets:
            recovery_args.extend(["--stage", "recovery"])

        recovery_version, recovery_manifest = (
            resolve_stage(
                recovery_stage,
                symbol,
                recovery_expected,
                recovery_args,
                execute,
                records,
                protected,
            )
        )

        validate_recovery_gate(
            recovery_manifest,
            missing,
            zero_volume,
        )

        # ----------------------------------------------------
        # Corporate action validation
        # ----------------------------------------------------

        corporate_expected = {
            "acquisition_version":
                acquisition_version,
            "recovery_version":
                recovery_version,
        }

        existing_corporate = locate_existing(
            CORPORATE,
            symbol,
            corporate_expected,
        )

        source = None

        if corporate_action_source:

            source = Path(
                corporate_action_source
            ).resolve()

            require(
                source.is_file(),
                f"Corporate action source missing: {source}",
            )

            require(
                source.is_relative_to(
                    corporate.RAW_DIR.resolve()
                ),
                "Corporate action source must be inside "
                "the official raw reference directory.",
            )

        if existing_corporate is None:

            if source is None:

                pause(
                    "official_corporate_action_source_required",
                    "Provide the official NSE corporate "
                    "action CSV covering this stock "
                    "and its historical period.",
                )

        elif source is not None:

            require(
                existing_corporate[1][
                    "version_identity"
                ]["source_sha256"]
                == file_sha256(source),
                "Specified corporate action source "
                "differs from existing evidence.",
            )

        corporate_args = [
            *acquisition_args,
            "--recovery-version",
            recovery_version,
        ]

        if source is not None:

            corporate_args.extend([
                "--source",
                str(source),
            ])

        corporate_version, corporate_manifest = (
            resolve_stage(
                CORPORATE,
                symbol,
                corporate_expected,
                corporate_args,
                execute,
                records,
                protected,
            )
        )

        if not corporate_manifest[
            "reported_events_match_official_export"
        ]:

            pause(
                "corporate_action_review_required",
                "Reported corporate actions differ "
                "from official export evidence.",
            )

        if not corporate_manifest[
            "recovery_windows_clear_of_reported_actions"
        ]:

            pause(
                "recovery_event_review_required",
                "Corporate action events affect "
                "one or more recovery windows.",
            )

        # ----------------------------------------------------
        # Historical correction
        # ----------------------------------------------------

        correction_stage = (
            CORRECTION if targets else CLEAN_CORRECTION
        )

        correction_args = [
            *acquisition_args,
            "--corporate-action-version",
            corporate_version,
        ]

        if not targets:
            correction_args.extend(["--stage", "correction"])

        correction_version, correction_manifest = (
            resolve_stage(
                correction_stage,
                symbol,
                {
                    "acquisition_version":
                        acquisition_version,
                    "recovery_version":
                        recovery_version,
                    "corporate_action_version":
                        corporate_version,
                },
                correction_args,
                execute,
                records,
                protected,
            )
        )

        require(
            correction_manifest[
                "ohlcv_structural_validation_passed"
            ] is True,
            "Corrected OHLCV validation incomplete.",
        )

        require(
            correction_manifest[
                "trading_calendar_coverage_complete"
            ] is True,
            "Corrected calendar coverage incomplete.",
        )

        require(
            correction_manifest[
                "adjusted_close_values_imputed"
            ] is False,
            "Unexpected adjusted-close imputation.",
        )

        # ----------------------------------------------------
        # Expanded feature engineering
        # ----------------------------------------------------

        feature_version, feature_manifest = (
            resolve_stage(
                FEATURES,
                symbol,
                {
                    "corrected_history_version":
                        correction_version,
                    "market_as_of":
                        market_as_of,
                },
                [
                    *base_args,
                    "--history-version",
                    correction_version,
                    "--market-as-of",
                    market_as_of,
                ],
                execute,
                records,
                protected,
            )
        )

        for field in [
            "original_feature_values_preserved",
            "future_truncation_validation_passed",
            "market_context_alignment_passed",
            "latest_feature_contract_passed",
            "frozen_preprocessing_validation_passed",
        ]:

            require(
                feature_manifest[field] is True,
                f"Feature validation incomplete: {field}",
            )

        # ----------------------------------------------------
        # Retrospective unseen-stock evaluation
        # ----------------------------------------------------

        evaluation_version, evaluation_manifest = (
            resolve_stage(
                EVALUATION,
                symbol,
                {
                    "expanded_feature_version":
                        feature_version,
                },
                [
                    *base_args,
                    "--feature-version",
                    feature_version,
                ],
                execute,
                records,
                protected,
            )
        )

        require(
            evaluation_manifest[
                "chronology_validation_passed"
            ] is True,
            "Evaluation chronology validation incomplete.",
        )

        require(
            evaluation_manifest[
                "unseen_training_universe_verified"
            ] is True,
            "Unseen stock isolation incomplete.",
        )

        require(
            int(
                evaluation_manifest[
                    "observations_evaluated"
                ]
            ) > 0,
            "No retrospective evaluation observations.",
        )

        bundle_hash = evaluation_manifest[
            "version_identity"
        ]["model_bundle_sha256"]

        # ----------------------------------------------------
        # Expanded historical forecast
        # ----------------------------------------------------

        forecast_version, forecast_manifest = (
            resolve_stage(
                FORECAST,
                symbol,
                {
                    "feature_version":
                        feature_version,
                    "evaluation_version":
                        evaluation_version,
                    "data_as_of":
                        market_as_of,
                    "forecast_session":
                        target_session,
                    "model_bundle_sha256":
                        bundle_hash,
                },
                [
                    *base_args,
                    "--feature-version",
                    feature_version,
                    "--evaluation-version",
                    evaluation_version,
                ],
                execute,
                records,
                protected,
            )
        )

        require(
            forecast_manifest[
                "prospective_forecast"
            ] is False,
            "Unexpected prospective designation.",
        )

        require(
            forecast_manifest[
                "prospective_performance_eligible"
            ] is False,
            "Unexpected prospective performance approval.",
        )

        # ----------------------------------------------------
        # Final dispatcher compatibility test
        # ----------------------------------------------------

        heading("FINAL DISPATCHER COMPATIBILITY")

        row, identifier, status = (
            dispatcher.load_verified_expanded(
                candidate,
                latest,
                forecast_session,
            )
        )

        require(
            row is not None
            and status == "verified",
            "Expanded forecast unavailable to dispatcher.",
        )

        require(
            identifier == forecast_version,
            "Dispatcher selected a different forecast version.",
        )

        require(
            row["ticker"] == symbol,
            "Dispatcher forecast symbol mismatch.",
        )

        final_status = (
            "experimental_onboarding_complete"
        )

        final_message = (
            "All required stages verified. "
            "Historical demonstration available "
            "through the watchlist dispatcher."
        )

    except OnboardingPause as interruption:

        final_status = interruption.status

        final_message = str(interruption)

        print("\nONBOARDING PAUSED SAFELY")
        print(final_message)

    finally:

        heading("PROTECTED ARTIFACT VALIDATION")

        verify_hashes(protected)

        verify_protected_hashes(
            project_hashes
        )

        print("Original project artifacts: UNCHANGED")
        print("Original prospective forecasts: UNCHANGED")

    return {
        "symbol": symbol,
        "market_as_of": market_as_of,
        "forecast_session": target_session,
        "status": final_status,
        "message": final_message,
        "stages": records,
        "experimental_forecast_available": (
            final_status
            == "experimental_onboarding_complete"
        ),
        "production_forecast_eligible": False,
        "live_forecasting_enabled": False,
    }


# ============================================================
# Controller self-tests
# ============================================================

def run_self_tests():

    identity = {
        "symbol": "TEST",
        "acquisition_version":
            "0123456789abcdef",
    }

    require(
        matches_identity(
            identity,
            {"symbol": "TEST"},
        ),
        "Matching identity test failed.",
    )

    require(
        not matches_identity(
            identity,
            {"symbol": "OTHER"},
        ),
        "Incorrect identity match.",
    )

    require(
        not matches_identity(
            identity,
            {"missing_field": None},
        ),
        "Missing identity field test failed.",
    )

    command = build_command(
        FORECAST.module,
        [
            "--symbol",
            "M&M",
        ],
    )

    require(
        "M&M" in command,
        "Special-character symbol handling failed.",
    )

    require(
        command[-1] == "--execute",
        "Execution authorization handling failed.",
    )

    try:

        pause(
            "test_pause",
            "Synthetic interruption",
        )

    except OnboardingPause as interruption:

        require(
            interruption.status == "test_pause",
            "Controlled pause test failed.",
        )

    else:

        raise RuntimeError(
            "Controlled pause not raised."
        )

    print("Version identity matching: PASSED")
    print("Mismatched dependency rejection: PASSED")
    print("Missing identity protection: PASSED")
    print("Special-character command handling: PASSED")
    require(
        FEATURES.module == "src.features.expanded_features_v2",
        "Expanded V2 generator is not configured.",
    )

    require(
        CLEAN_RECOVERY.module == CLEAN_CORRECTION.module
        == "src.ingestion.clean_history",
        "Clean-history stages not configured.",
    )

    print("Controlled pause handling: PASSED")
    print("V2 feature generator routing: PASSED")
    print("Clean-history stage configuration: PASSED")


# ============================================================
# Report presentation
# ============================================================

def display_report(report):

    heading("STOCK ONBOARDING STAGE REGISTER")

    frame = pd.DataFrame(
        report["stages"],
        columns=[
            "stage",
            "status",
            "version",
            "message",
        ],
    )

    if frame.empty:

        print(
            "No processing stages completed."
        )

    else:

        print(
            frame[
                [
                    "stage",
                    "status",
                    "version",
                ]
            ].to_string(index=False)
        )

    heading("FINAL ONBOARDING SUMMARY")

    print(f"Stock: {report['symbol']}")

    print(
        "Market data as of: "
        f"{report['market_as_of']}"
    )

    print(
        "Forecast session: "
        f"{report['forecast_session']}"
    )

    print(
        "Verified processing stages: "
        f"{len(report['stages'])}"
    )

    print(
        "Onboarding status: "
        f"{report['status']}"
    )

    print(
        "Status message: "
        f"{report['message']}"
    )

    print(
        "Experimental forecast available: "
        f"{report['experimental_forecast_available']}"
    )

    print("Research universe modified: NO")
    print("Watchlist modified: NO")
    print("Model retraining: NOT PERFORMED")
    print("Production eligibility: NOT GRANTED")
    print("Live forecasting: DISABLED")

    if report["status"] == (
        "experimental_onboarding_complete"
    ):

        print(
            "\nSTOCK ONBOARDING: PASSED"
        )

    else:

        print(
            "\nSTOCK ONBOARDING: PAUSED"
        )


# ============================================================
# Command-line interface
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Controlled and resumable "
            "experimental stock onboarding."
        )
    )

    parser.add_argument(
        "--symbol",
        required=True,
    )

    parser.add_argument(
        "--snapshot-date",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--corporate-action-source",
        default=None,
    )

    parser.add_argument(
        "--legacy-session",
        action="append",
        default=[],
    )

    parser.add_argument(
        "--confirm-reference-formats",
        action="store_true",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    heading("AUTOMATED STOCK ONBOARDING CONTROLLER")

    print(
        "Execution mode: "
        + (
            "EXECUTE"
            if args.execute
            else "DRY RUN"
        )
    )

    print("Stock:", args.symbol)

    heading("ONBOARDING CONTROLLER SELF-TESTS")

    run_self_tests()

    report = onboard_stock(
        symbol=args.symbol,
        snapshot_date=args.snapshot_date,
        execute=args.execute,
        corporate_action_source=(
            args.corporate_action_source
        ),
        legacy_sessions=args.legacy_session,
        confirm_reference_formats=(
            args.confirm_reference_formats
        ),
    )

    display_report(report)


if __name__ == "__main__":

    main()