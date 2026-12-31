from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.ingestion import daily_update_preflight as preflight


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = preflight.PROJECT_ROOT

PROCESSED_DIR = preflight.PROCESSED_DIR

MARKET_VERSION_DIR = preflight.MARKET_VERSION_DIR

FEATURE_VERSION_DIR = preflight.FEATURE_VERSION_DIR

SHADOW_DIR = preflight.SHADOW_DIR

PROVENANCE_DIR = preflight.PROVENANCE_DIR

RECONCILIATION_DIR = (
    PROCESSED_DIR
    / "forecasts"
    / "shadow_reconciliation"
)

PERFORMANCE_DIR = (
    PROCESSED_DIR
    / "forecasts"
    / "shadow_performance"
)

CATALOGUE_VERSION_DIR = PROCESSED_DIR / "universe" / "watchlist_catalogue"
SECURITY_MASTER_VERSION_DIR = PROCESSED_DIR / "universe" / "security_master"
SECURITY_REFERENCE_DIR = PROJECT_ROOT / "data" / "raw" / "nse" / "security_master"
WATCHLIST_DATABASE_PATH = PROCESSED_DIR / "watchlists" / "watchlists.sqlite3"

# Exit codes consumed by daily_update_runner.
EXIT_SUCCESS = 0
EXIT_BLOCKED_MISSING_DATA = 2
EXIT_PARTIAL_WATCHLIST = 3

LOCK_PATH = (
    PROCESSED_DIR
    / "operational"
    / "daily_update.lock"
)

PROTECTED_RESEARCH_FILES = [

    PROJECT_ROOT
    / "config"
    / "universe.json",

    preflight.ORIGINAL_MARKET_PATH,

    PROCESSED_DIR
    / "features"
    / "daily_features_full.parquet",

    PROCESSED_DIR
    / "features"
    / "feature_manifest.json",

    PROCESSED_DIR
    / "model_data"
    / "latest_features.parquet",

    PROCESSED_DIR
    / "model_data"
    / "target_manifest.json",

    PROCESSED_DIR
    / "model_data"
    / "final_evaluation"
    / "final_evaluation_lock.json",

    PROCESSED_DIR
    / "model_data"
    / "final_evaluation"
    / "final_evaluation_manifest.json",

    PROJECT_ROOT
    / "models"
    / "final_evaluation"
    / "final_model_bundle.joblib",

]

PROTECTED_DIRECTORIES = [

    MARKET_VERSION_DIR,

    FEATURE_VERSION_DIR,

    SHADOW_DIR,

    PROVENANCE_DIR,

    RECONCILIATION_DIR,

    PERFORMANCE_DIR,

    CATALOGUE_VERSION_DIR,

    SECURITY_MASTER_VERSION_DIR,

    PROCESSED_DIR
    / "forecasts"
    / "historical_snapshots",

]


# ============================================================
# Utilities
# ============================================================

heading = preflight.heading

require = preflight.require

file_sha256 = preflight.file_sha256

normalize_date = preflight.normalize_date

discover_date_directories = (
    preflight.discover_date_directories
)


# ============================================================
# Exclusive execution protection
# ============================================================

def acquire_lock():

    LOCK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        descriptor = os.open(
            LOCK_PATH,
            os.O_CREAT
            | os.O_EXCL
            | os.O_WRONLY,
        )

    except FileExistsError as exc:

        raise RuntimeError(
            "Another daily update may be running. "
            f"Existing lock: {LOCK_PATH}. "
            "Do not remove the lock unless you "
            "have confirmed no update is active."
        ) from exc

    with os.fdopen(
        descriptor,
        "w",
        encoding="utf-8",
    ) as handle:

        handle.write(
            f"pid={os.getpid()}\n"
        )

        handle.write(
            "started="
            + datetime.now(
                preflight.MARKET_TIMEZONE
            ).isoformat()
            + "\n"
        )

    print("Exclusive execution lock: ACQUIRED")


# ============================================================
# Protected artifact integrity
# ============================================================

def capture_protected_hashes():

    paths = set(
        PROTECTED_RESEARCH_FILES
    )

    for directory in PROTECTED_DIRECTORIES:

        if not directory.exists():
            continue

        paths.update(
            path
            for path in directory.rglob("*")
            if path.is_file()
        )

    protected = {}

    for path in sorted(paths):

        require(
            path.is_file(),
            f"Protected source missing: {path}",
        )

        protected[path] = file_sha256(path)

    print(
        f"Protected existing files: {len(protected)}"
    )

    return protected


def verify_protected_hashes(protected):

    for path, expected_hash in (
        protected.items()
    ):

        require(
            path.is_file(),
            f"Protected file removed: {path}",
        )

        require(
            file_sha256(path) == expected_hash,
            f"Protected file modified: {path}",
        )

    print("Protected artifact integrity: PASSED")


# ============================================================
# Pipeline stage execution
# ============================================================

def run_stage(
    name,
    module,
    arguments,
    protected,
    completed_stages,
):

    heading(f"EXECUTING STAGE: {name}")

    verify_protected_hashes(protected)

    command = [
        sys.executable,
        "-m",
        module,
        *arguments,
    ]

    print(
        "Command: "
        + subprocess.list2cmdline(command)
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    verify_protected_hashes(protected)

    completed_stages.append(name)

    print(f"Stage {name}: COMPLETED")


# ============================================================
# Current market schedule
# ============================================================

def get_current_schedule():

    current_time = datetime.now(
        preflight.MARKET_TIMEZONE
    )

    expected = normalize_date(
        preflight.get_expected_completed_session(
            current_time
        )
    )

    forecast_session = normalize_date(
        preflight.next_trading_session(
            expected
        )
    )

    return (
        current_time,
        expected,
        forecast_session,
    )


# ============================================================
# Catalogue and security reference maintenance
# ============================================================

def select_reference_snapshot(root, required_files, as_of):
    """Choose a complete dated reference snapshot, never a future one.

    Retrieval date is metadata only; it is not a market-session date.
    Incomplete newer snapshots are reported, never silently used.
    """
    complete = []
    incomplete = []
    future = []
    for day, directory in sorted(discover_date_directories(root).items()):
        if day > as_of:
            future.append(day)
            continue
        missing = [
            filename for filename in required_files
            if not (directory / filename).is_file()
            or (directory / filename).stat().st_size == 0
        ]
        if missing:
            incomplete.append((day, missing))
        else:
            complete.append(day)
    return max(complete, default=None), incomplete, future


def inspect_reference_snapshot(as_of):
    from src.ingestion import security_master

    heading("SECURITY REFERENCE SNAPSHOT SELECTION")
    snapshot, incomplete, future = select_reference_snapshot(
        SECURITY_REFERENCE_DIR, security_master.ALL_FILES, as_of,
    )
    for day, missing in incomplete:
        print(f"Incomplete reference snapshot {day}: {', '.join(missing)}")
    for day in future:
        print(f"Future-dated reference snapshot ignored: {day}")
    if snapshot is None:
        print("Complete local NSE reference snapshot: NOT AVAILABLE")
    else:
        print(f"Selected NSE reference retrieval date: {snapshot}")
        print(f"Reference age in calendar days: {(as_of - snapshot).days}")
        print("Local files will be reused; no NSE reference download requested.")
    return snapshot


def verify_reference_sync(plan, snapshot):
    """Verify the exact catalogue and security-master identities just published."""
    from src.ingestion import watchlist_catalogue as catalogue
    from src.ingestion import watchlist_manager as manager
    from src.ingestion import security_master as master

    frame, catalogue_version = manager.load_current_catalogue()
    catalogue_dir = catalogue.OUTPUT_DIR / catalogue_version
    manifest = catalogue.load_json(catalogue_dir / "catalogue_manifest.json")
    require(manifest["latest_provider_session"] == str(plan["expected"]),
            "Current catalogue provider session does not match validated market data.")
    require(frame["latest_provider_session"].eq(str(plan["expected"])).all(),
            "Catalogue row date mismatch.")
    require(manifest["expanded_universe_approved"] is False
            and manifest["production_forecast_eligible"] is False
            and manifest["live_forecasting_enabled"] is False,
            "Unexpected catalogue approval status.")

    source_hashes = catalogue.capture_source_hashes()
    require(source_hashes == manifest["version_identity"]["source_hashes"],
            "Catalogue sources changed during reference synchronisation.")
    paths = [master.RAW_DIR / str(snapshot) / name for name in master.ALL_FILES]
    paths.extend([catalogue_dir / "watchlist_catalogue.csv",
                  catalogue_dir / "catalogue_manifest.json"])
    for path in paths:
        source_hashes[path.relative_to(PROJECT_ROOT).as_posix()] = file_sha256(path)
    identity = {
        "schema_version": master.SCHEMA_VERSION,
        "snapshot_retrieval_date": str(snapshot),
        "catalogue_version": catalogue_version,
        "source_hashes": source_hashes,
    }
    version = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    directory = master.OUTPUT_DIR / version
    security_manifest = catalogue.load_json(directory / "security_master_manifest.json")
    require(security_manifest["version_identity"] == identity
            and security_manifest["version_id"] == version,
            "Security master does not match current catalogue and reference snapshot.")
    expected_files = {
        "official_security_records.csv", "active_securities_reference.csv",
        "candidate_identity.csv", "symbol_changes.csv", "name_changes.csv",
    }
    require(set(security_manifest["output_hashes"]) == expected_files
            and set(security_manifest["row_counts"]) == expected_files,
            "Security master output inventory mismatch.")
    for name, digest in security_manifest["output_hashes"].items():
        require(file_sha256(directory / name) == digest,
                f"Security master output checksum mismatch: {name}")
    require(security_manifest["row_counts"]["candidate_identity.csv"] == len(frame),
            "Security master candidate count does not match current catalogue.")
    for key in ["cross_provider_identity_verified", "expanded_universe_approved",
                "production_model_approved", "live_forecasting_enabled"]:
        require(security_manifest[key] is False,
                f"Unexpected security master approval: {key}")
    catalogue.verify_source_hashes(source_hashes)
    print(f"Current watchlist catalogue: {catalogue_version}")
    print(f"Current security master: {version}")
    print(f"Reference retrieval date: {snapshot}")
    print(f"Catalogue provider session: {plan['expected']}")
    print(f"Searchable candidates: {len(frame):,}")
    print("Catalogue and security master synchronisation: VERIFIED")


def synchronise_security_references(plan, protected, completed_stages):
    """Maintain desktop references after the core forecast is safely archived.

    Both existing builders are content-addressed. Running them on an
    already-current session verifies existing versions instead of replacing them.
    """
    from src.ingestion import security_master

    heading("AUTOMATIC CATALOGUE AND SECURITY MASTER SYNCHRONISATION")
    snapshot = plan["reference_snapshot"]
    require(snapshot is not None,
            "No complete local NSE security master snapshot available. "
            "Core market/forecast stages already completed; reference maintenance requires attention.")
    # Lock down all selected raw files and the persistent watchlist for the
    # duration of this operation. The application should be closed while
    # maintenance is running; never rewrite its saved selections.
    for filename in security_master.ALL_FILES:
        path = SECURITY_REFERENCE_DIR / str(snapshot) / filename
        protected[path] = file_sha256(path)
    database_existed = WATCHLIST_DATABASE_PATH.exists()
    if database_existed:
        protected[WATCHLIST_DATABASE_PATH] = file_sha256(WATCHLIST_DATABASE_PATH)
    try:
        run_stage("Refresh watchlist catalogue", "src.ingestion.watchlist_catalogue",
                  [], protected, completed_stages)
        # Protect newly published catalogue files before the next stage.
        protected.update(capture_protected_hashes())
        run_stage("Refresh official security master", "src.ingestion.security_master",
                  ["--snapshot-date", str(snapshot)], protected, completed_stages)
        protected.update(capture_protected_hashes())
        verify_reference_sync(plan, snapshot)
    finally:
        require(WATCHLIST_DATABASE_PATH.exists() == database_existed,
                "Watchlist database unexpectedly created or removed.")
        verify_protected_hashes(protected)
    print("Saved watchlist database: UNCHANGED")
    print("Existing reference versions: PRESERVED")
    print("Reference source retrieval: NOT PERFORMED")


def run_reference_sync_self_tests():
    """Synthetic selection tests; no project data is accessed or modified."""
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        files = ["a.csv", "b.csv"]
        def make(day, payloads):
            folder = root / day
            folder.mkdir()
            for name, payload in payloads.items():
                (folder / name).write_text(payload, encoding="utf-8")
        make("2026-12-25", {"a.csv": "test", "b.csv": "test"})
        make("2026-12-27", {"a.csv": "test", "b.csv": "test"})
        make("2026-12-28", {"a.csv": "test"})
        make("2026-12-29", {"a.csv": "test", "b.csv": ""})
        make("2026-12-30", {"a.csv": "test", "b.csv": "test"})
        (root / "not-a-date").mkdir()
        snapshot, incomplete, future = select_reference_snapshot(root, files, date(2026, 12, 29))
        require(snapshot == date(2026, 12, 27), "Wrong reference snapshot selected.")
        require(incomplete == [(date(2026, 12, 28), ["b.csv"]),
                               (date(2026, 12, 29), ["b.csv"])],
                "Incomplete or empty reference not detected.")
        require(future == [date(2026, 12, 30)], "Future reference not excluded.")
        require(select_reference_snapshot(root, files, date(2026, 12, 24))[0] is None,
                "Missing snapshot not detected.")
        require(select_reference_snapshot(root, files, date(2026, 12, 30))[0] == date(2026, 12, 30),
                "New complete snapshot ignored.")
    print("Newest complete local reference selection: PASSED")
    print("Incomplete, empty and future reference protection: PASSED")
    print("Missing snapshot handling: PASSED")


# ============================================================
# Expanded watchlist maintenance (within the existing daily lock)
# ============================================================

EXPANDED_SUCCESS_STATUSES = frozenset({
    "updated", "already_current", "pilot_skipped",
})
EXPANDED_REVIEW_STATUSES = frozenset({
    "not_eligible", "onboarding_required",
    "corporate_action_source_required", "review_required",
})


def summarize_expanded_results(frame):
    """Validate the returned status contract; never disguise partial completion."""
    expected_columns = {"symbol", "status", "forecast_version", "message"}
    require(isinstance(frame, pd.DataFrame)
            and set(frame.columns) == expected_columns,
            "Expanded update returned an invalid result schema.")
    require(not frame.isna().any().any()
            and not frame["symbol"].duplicated().any(),
            "Expanded update returned incomplete or duplicate stock results.")
    require(frame["status"].isin(EXPANDED_SUCCESS_STATUSES | EXPANDED_REVIEW_STATUSES).all(),
            "Expanded update returned an unknown execution status.")
    available = frame["status"].isin({"updated", "already_current"})
    require(frame.loc[available, "forecast_version"].astype(str).str.fullmatch(
        r"[0-9a-f]{16}").all(), "Verified expanded forecast has no valid version.")
    return frame.loc[frame["status"].isin(EXPANDED_REVIEW_STATUSES)].copy()


def maintain_expanded_watchlist(plan, protected, completed_stages):
    """Run the validated updater under this controller's already-held lock.

    Do not call the updater CLI: it would attempt to acquire the same lock.
    Stock-level review statuses are returned by the updater. Unexpected
    exceptions and protected-data integrity violations remain hard failures.
    """
    heading("AUTOMATIC EXPANDED WATCHLIST MAINTENANCE")
    require(LOCK_PATH.is_file()
            and LOCK_PATH.read_text(encoding="utf-8").splitlines()[0] == f"pid={os.getpid()}",
            "Expanded watchlist maintenance requires the controller's exclusive lock.")
    require(plan["reference_snapshot"] is not None,
            "Verified security reference snapshot required for watchlist maintenance.")
    _, expected, target = get_current_schedule()
    require(expected == plan["expected"] and target == plan["forecast_session"],
            "Market schedule changed during the daily run; re-run with the current session.")
    verify_protected_hashes(protected)

    # Lazy import avoids circular initialisation (the updater itself imports
    # daily_update for lock/protection helpers).  run() does not acquire a lock.
    from src.ingestion import expanded_daily_update
    expanded_protected = expanded_daily_update.capture_protected()
    try:
        result = expanded_daily_update.run(
            snapshot_date=plan["reference_snapshot"],
            execute=True,
        )
        pending = summarize_expanded_results(result)
    finally:
        # Mandatory, including a top-level exception from the updater.
        verify_protected_hashes(expanded_protected)
        verify_protected_hashes(protected)

    if result.empty:
        print("Expanded watchlist: NO SAVED STOCKS")
    else:
        print(f"Saved watchlist selections assessed: {len(result)}")
        for status, count in result["status"].value_counts().sort_index().items():
            print(f"  {status}: {count}")
    if pending.empty:
        completed_stages.append("Expanded watchlist maintenance (verified)")
        print("Expanded watchlist maintenance: PASSED")
    else:
        print("Expanded watchlist maintenance: PARTIAL — stock review required")
        print(pending[["symbol", "status", "message"]].to_string(index=False))
        print("Core market, features and prospective archive: PRESERVED")
        completed_stages.append("Expanded watchlist maintenance (partial; review required)")
    print("Expanded forecasts: HISTORICAL DEMONSTRATIONS ONLY")
    return pending.empty


def run_expanded_integration_self_tests():
    """Exercise status classification without touching real project artifacts."""
    columns = ["symbol", "status", "forecast_version", "message"]
    rows = [
        ["ABB", "already_current", "0000000000000001", "verified"],
        ["YESBANK", "updated", "0000000000000002", "created"],
        ["RELIANCE", "pilot_skipped", "", "core"],
    ]
    frame = pd.DataFrame(rows, columns=columns)
    require(summarize_expanded_results(frame).empty, "Successful results misclassified.")
    require(summarize_expanded_results(pd.DataFrame(columns=columns)).empty,
            "Empty watchlist misclassified.")
    for status in sorted(EXPANDED_REVIEW_STATUSES):
        partial = pd.concat([frame, pd.DataFrame(
            [["M&M", status, "", "review"]], columns=columns)], ignore_index=True)
        require(summarize_expanded_results(partial)["symbol"].tolist() == ["M&M"],
                f"Review status misclassified: {status}")
    for invalid in [
        pd.concat([frame, frame], ignore_index=True),
        frame.assign(status="unknown_status"),
        frame.assign(forecast_version=""),
        frame.drop(columns=["message"]),
    ]:
        try:
            summarize_expanded_results(invalid)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Invalid expanded result accepted.")
    print("Expanded success and empty-watchlist classification: PASSED")
    print("Expanded partial-result classification and contract protection: PASSED")


# ============================================================
# Build daily execution plan
# ============================================================

def build_plan():

    heading("DAILY UPDATE PLANNING")

    (
        current_time,
        expected,
        forecast_session,
    ) = get_current_schedule()

    print(
        f"Assessment time: {current_time.isoformat()}"
    )

    print(f"Expected completed session: {expected}")

    print(f"Next forecast session: {forecast_session}")

    anchor, original_hash = (
        preflight.inspect_original_market()
    )

    require(
        expected >= anchor,
        "Current schedule predates research anchor.",
    )

    versions, latest = (
        preflight.inspect_market_versions(
            anchor,
            expected,
        )
    )

    extracted, archived = (
        preflight.discover_raw_sources()
    )

    (
        schedule,
        missing,
        new_sessions,
    ) = preflight.assess_required_sources(
        anchor,
        latest,
        expected,
        extracted,
        archived,
    )

    feature_exists = (
        preflight.inspect_feature_version(
            expected
        )
    )

    require(
        not feature_exists
        or expected in versions,
        "Feature version has no corresponding market version.",
    )

    (
        forecast_exists,
        pending_preservation,
    ) = preflight.inspect_shadow_archives(
        forecast_session
    )

    action = preflight.determine_action(
        latest,
        expected,
        missing,
        feature_exists,
        forecast_exists,
        pending_preservation,
    )

    require(
        file_sha256(
            preflight.ORIGINAL_MARKET_PATH
        ) == original_hash,
        "Original market changed during planning.",
    )

    reference_snapshot = inspect_reference_snapshot(current_time.date())

    return {

        "reference_snapshot": reference_snapshot,

        "assessment_time": current_time,

        "anchor": anchor,

        "expected": expected,

        "latest": latest,

        "forecast_session": forecast_session,

        "market_update_required": (
            latest < expected
        ),

        "feature_exists": feature_exists,

        "forecast_exists": forecast_exists,

        "pending_preservation": (
            pending_preservation
        ),

        "missing_sources": missing,

        "new_sessions": new_sessions,

        "action": action,

    }


# ============================================================
# Display proposed actions
# ============================================================

def display_plan(plan):

    heading("PROPOSED DAILY UPDATE ACTIONS")

    print(
        f"Preflight action: {plan['action']}"
    )

    print(
        "Market update required: "
        f"{plan['market_update_required']}"
    )

    print(
        "New trading sessions: "
        f"{len(plan['new_sessions'])}"
    )

    print(
        "Required source groups missing: "
        f"{len(plan['missing_sources'])}"
    )

    print(
        "Operational feature generation required: "
        f"{not plan['feature_exists']}"
    )

    print(
        "Existing next-session forecast: "
        f"{plan['forecast_exists']}"
    )

    print(
        "New provenance snapshots required: "
        f"{len(plan['pending_preservation'])}"
    )

    print("\nExecution sequence:")

    print("1. Verify existing forecast provenance.")

    if plan["market_update_required"]:

        print("2. Extract and validate source archives.")
        print("3. Refresh instrument registry and mapping.")
        print("4. Reconcile daily Global Datafeeds candles.")
        print("5. Validate Yahoo Finance reference data.")
        print("6. Validate official NSE reference data.")
        print("7. Create a new market dataset version.")

    else:

        print("2–7. SKIP — Market version already current.")

    if plan["feature_exists"]:

        print("8. SKIP — Feature version already available.")

    else:

        print("8. Generate operational feature version.")

    print("9. Verify historical version continuity.")

    print("10. Reconcile available shadow forecast actuals.")

    if plan["forecast_exists"]:

        print("11. SKIP — Next forecast already archived.")

    else:

        print("11. Generate next-session shadow forecast.")

    print("12. Verify and preserve forecast provenance.")

    print("13. Refresh experimental performance monitoring.")
    print("14. Refresh or verify current watchlist catalogue.")
    print("15. Refresh or verify official security master.")
    print("16. Maintain onboarded watchlist stocks incrementally.")
    print("    Existing verified forecasts will be reused; missing stock-specific")
    print("    evidence will pause only the affected stock. Historical demos only.")
    print("    Stock-level planning is deferred until current references are verified.")
    if plan["reference_snapshot"] is None:
        print("Reference maintenance: BLOCKED — no complete local snapshot.")
    else:
        print(f"Reference retrieval date selected: {plan['reference_snapshot']}")

    print("\nProduction model approval: NOT GRANTED")

    print("Live forecasting: DISABLED")


# ============================================================
# Append-only version continuity
# ============================================================

def compare_version_prefix(
    older_path,
    newer_path,
    older_date,
):

    older = pd.read_parquet(
        older_path
    )

    newer = pd.read_parquet(
        newer_path
    )

    keys = [
        "ticker",
        "trading_date",
    ]

    require(
        not older.duplicated(keys).any(),
        f"Duplicate historical rows: {older_path}",
    )

    require(
        not newer.duplicated(keys).any(),
        f"Duplicate new-version rows: {newer_path}",
    )

    newer_dates = newer[
        "trading_date"
    ].map(normalize_date)

    prefix = newer[
        newer_dates.le(older_date)
    ].copy()

    older = older.sort_values(
        keys
    ).reset_index(drop=True)

    prefix = prefix.sort_values(
        keys
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        older,
        prefix,
        check_dtype=True,
        check_exact=True,
    )

    print(
        f"Historical prefix through {older_date}: "
        f"{len(older):,} rows EXACTLY PRESERVED"
    )


def verify_version_continuity():

    heading("OPERATIONAL VERSION CONTINUITY")

    for (
        root,
        filename,
        description,
    ) in [

        (
            MARKET_VERSION_DIR,
            "daily_market_data.parquet",
            "Market data",
        ),

        (
            FEATURE_VERSION_DIR,
            "daily_features_full.parquet",
            "Feature data",
        ),

    ]:

        versions = sorted(
            discover_date_directories(
                root
            ).items()
        )

        for (
            older_date,
            older_directory,
        ), (
            newer_date,
            newer_directory,
        ) in zip(
            versions,
            versions[1:],
        ):

            print(
                f"{description}: "
                f"{older_date} -> {newer_date}"
            )

            compare_version_prefix(
                older_directory / filename,
                newer_directory / filename,
                older_date,
            )

        if len(versions) <= 1:

            print(
                f"{description}: "
                "No earlier operational version to compare."
            )

    print("Operational version continuity: PASSED")


# ============================================================
# Preserve all existing shadow forecasts
# ============================================================

def verify_shadow_provenance(
    protected,
    completed_stages,
):

    archives = discover_date_directories(
        SHADOW_DIR
    )

    for session in sorted(archives):

        run_stage(
            f"Shadow provenance {session}",
            "src.forecasting.shadow_provenance",
            [
                "--forecast-session",
                str(session),
            ],
            protected,
            completed_stages,
        )

    print(
        f"Shadow archives verified: {len(archives)}"
    )

    return len(archives)


# ============================================================
# Update operational market data
# ============================================================

def update_market_data(
    plan,
    protected,
    completed_stages,
):

    if not plan["market_update_required"]:

        print(
            "Market update: SKIPPED — Already current."
        )

        return

    require(
        plan["missing_sources"].empty,
        "Required market source data is missing.",
    )

    anchor = str(plan["anchor"])

    expected = str(plan["expected"])

    date_arguments = [
        "--anchor-date",
        anchor,
        "--end-date",
        expected,
    ]

    stages = [

        (
            "Archive extraction",
            "src.ingestion.archive_extraction",
            ["--apply"],
        ),

        (
            "Instrument universe registry",
            "src.ingestion.universe_registry",
            [],
        ),

        (
            "Provider symbol mapping",
            "src.ingestion.symbol_mapping",
            [],
        ),

        (
            "Multi-session reconciliation",
            "src.ingestion.multi_session_reconciliation",
            [
                "--start-date",
                anchor,
                "--end-date",
                expected,
            ],
        ),

        (
            "Independent Yahoo reference",
            "src.ingestion.new_session_reference",
            date_arguments,
        ),

        (
            "Official NSE reference",
            "src.ingestion.official_reference_validation",
            date_arguments,
        ),

        (
            "Versioned market dataset extension",
            "src.ingestion.market_dataset_extension",
            date_arguments,
        ),

    ]

    for name, module, arguments in stages:

        run_stage(
            name,
            module,
            arguments,
            protected,
            completed_stages,
        )

    versions, latest = (
        preflight.inspect_market_versions(
            plan["anchor"],
            plan["expected"],
        )
    )

    require(
        latest == plan["expected"],
        "Market update did not reach expected session.",
    )

    require(
        plan["expected"] in versions,
        "Expected operational market version missing.",
    )

    verify_version_continuity()

    print("Operational market update: COMPLETED")


# ============================================================
# Generate operational features
# ============================================================

def update_features(
    plan,
    protected,
    completed_stages,
):

    if plan["feature_exists"]:

        print(
            "Feature generation: SKIPPED — Already available."
        )

        return

    run_stage(
        "Operational feature generation",
        "src.features.operational_features",
        [
            "--as-of",
            str(plan["expected"]),
        ],
        protected,
        completed_stages,
    )

    require(
        preflight.inspect_feature_version(
            plan["expected"]
        ),
        "Operational feature version unavailable.",
    )

    verify_version_continuity()


# ============================================================
# Reconcile archived forecasts
# ============================================================

def reconcile_shadow_forecasts(
    market_as_of,
    protected,
    completed_stages,
):

    heading("SHADOW RECONCILIATION SCHEDULE")

    archives = discover_date_directories(
        SHADOW_DIR
    )

    for session in sorted(archives):

        report_root = (
            RECONCILIATION_DIR
            / str(session)
        )

        reports = discover_date_directories(
            report_root
        )

        completed_reports = [

            report_date

            for report_date in reports

            if report_date >= session

        ]

        if completed_reports:

            print(
                f"Forecast {session}: "
                "Existing post-session report available."
            )

            print(
                "Report validation deferred to "
                "performance monitoring."
            )

            continue

        run_stage(
            f"Reconcile shadow forecast {session}",
            "src.forecasting.shadow_reconciliation",
            [
                "--forecast-session",
                str(session),
                "--market-as-of",
                str(market_as_of),
            ],
            protected,
            completed_stages,
        )


# ============================================================
# Check archive against preserved version files
# ============================================================

def verify_current_archive_dependencies(plan):

    session = plan["forecast_session"]

    expected = str(plan["expected"])

    directory = (
        PROVENANCE_DIR
        / str(session)
        / "files"
    )

    required = [

        MARKET_VERSION_DIR
        / expected
        / "daily_market_data.parquet",

        MARKET_VERSION_DIR
        / expected
        / "market_version_manifest.json",

        FEATURE_VERSION_DIR
        / expected
        / "daily_features_full.parquet",

        FEATURE_VERSION_DIR
        / expected
        / "latest_features.parquet",

        FEATURE_VERSION_DIR
        / expected
        / "operational_feature_manifest.json",

    ]

    for working_path in required:

        preserved_path = (
            directory
            / working_path.relative_to(PROJECT_ROOT)
        )

        require(
            preserved_path.is_file(),
            "Current forecast dependency is not "
            f"preserved: {working_path}",
        )

        require(
            file_sha256(working_path)
            == file_sha256(preserved_path),
            "Current version differs from archived "
            f"forecast dependency: {working_path}",
        )

    print(
        "Current market and feature dependencies "
        "match preserved forecast: PASSED"
    )


# ============================================================
# Generate next-session shadow forecast
# ============================================================

def generate_shadow_forecast(
    plan,
    protected,
    completed_stages,
):

    heading("NEXT-SESSION SHADOW FORECAST")

    if plan["forecast_exists"]:

        verify_current_archive_dependencies(
            plan
        )

        print(
            f"Forecast {plan['forecast_session']}: "
            "ALREADY ARCHIVED"
        )

        print("Forecast regeneration: PREVENTED")

        return False

    (
        current_time,
        current_expected,
        current_forecast_session,
    ) = get_current_schedule()

    require(
        current_expected == plan["expected"],
        "Expected market session changed during execution. "
        "Run a new daily update assessment.",
    )

    require(
        current_forecast_session
        == plan["forecast_session"],
        "Forecast session changed during execution.",
    )

    run_stage(
        "Prospective shadow forecasting",
        "src.forecasting.shadow_forecasting",
        [
            "--as-of",
            str(plan["expected"]),
        ],
        protected,
        completed_stages,
    )

    forecast_directory = (
        SHADOW_DIR
        / str(plan["forecast_session"])
    )

    require(
        forecast_directory.is_dir(),
        "Expected shadow forecast was not published.",
    )

    return True


# ============================================================
# Execute daily pipeline
# ============================================================

def execute_daily_update(plan):

    if (
        plan["market_update_required"]
        and not plan["missing_sources"].empty
    ):

        heading("DAILY UPDATE BLOCKED")

        print(
            plan["missing_sources"].to_string(
                index=False
            )
        )

        print("Required market source data unavailable.")

        print("Market datasets updated: NO")

        print("Forecast generated: NO")

        return EXIT_BLOCKED_MISSING_DATA

    completed_stages = []

    protected = capture_protected_hashes()

    new_forecast_created = False
    expanded_complete = False

    try:

        # Preserve old forecasts before changing any
        # mutable ingestion or reconciliation artifacts.

        verify_shadow_provenance(
            protected,
            completed_stages,
        )

        protected = capture_protected_hashes()

        verify_version_continuity()

        # Verify previously published performance reports
        # before rebuilding any operational data.

        if discover_date_directories(SHADOW_DIR):

            run_stage(
                "Existing performance audit",
                "src.forecasting.shadow_performance",
                [],
                protected,
                completed_stages,
            )

        protected = capture_protected_hashes()

        update_market_data(
            plan,
            protected,
            completed_stages,
        )

        protected = capture_protected_hashes()

        update_features(
            plan,
            protected,
            completed_stages,
        )

        protected = capture_protected_hashes()

        verify_version_continuity()

        reconcile_shadow_forecasts(
            plan["expected"],
            protected,
            completed_stages,
        )

        protected = capture_protected_hashes()

        new_forecast_created = (
            generate_shadow_forecast(
                plan,
                protected,
                completed_stages,
            )
        )

        protected = capture_protected_hashes()

        if new_forecast_created:

            run_stage(
                "Preserve new forecast provenance",
                "src.forecasting.shadow_provenance",
                [
                    "--forecast-session",
                    str(plan["forecast_session"]),
                ],
                protected,
                completed_stages,
            )

            verify_current_archive_dependencies(
                plan
            )

            protected = capture_protected_hashes()

            run_stage(
                "Register new pending reconciliation",
                "src.forecasting.shadow_reconciliation",
                [
                    "--forecast-session",
                    str(plan["forecast_session"]),
                    "--market-as-of",
                    str(plan["expected"]),
                ],
                protected,
                completed_stages,
            )

        protected = capture_protected_hashes()

        run_stage(
            "Cumulative shadow performance monitoring",
            "src.forecasting.shadow_performance",
            [],
            protected,
            completed_stages,
        )

        protected = capture_protected_hashes()

        synchronise_security_references(
            plan,
            protected,
            completed_stages,
        )

        # The core forecast and its provenance have already been safely
        # published.  Any stock-specific issue must not undo those artifacts.
        protected.update(capture_protected_hashes())
        expanded_complete = maintain_expanded_watchlist(
            plan, protected, completed_stages,
        )

    finally:

        heading("FINAL PROTECTED SOURCE AUDIT")

        verify_protected_hashes(protected)

    heading("COMPLETED DAILY UPDATE STAGES")

    for number, name in enumerate(
        completed_stages,
        start=1,
    ):

        print(f"{number}. {name}")

    heading("FINAL SUMMARY")

    print(
        f"Market session: {plan['expected']}"
    )

    print(
        f"Forecast session: {plan['forecast_session']}"
    )

    print(
        "Market update performed: "
        f"{plan['market_update_required']}"
    )

    print(
        "Feature generation performed: "
        f"{not plan['feature_exists']}"
    )

    print(
        "New prospective forecast created: "
        f"{new_forecast_created}"
    )

    print(
        f"Completed execution stages: {len(completed_stages)}"
    )

    print("Historical version continuity: PASSED")

    print("Catalogue and security master synchronisation: PASSED")
    print("Core daily pipeline: PASSED")
    print("Expanded watchlist maintenance: "
          + ("PASSED" if expanded_complete else "PARTIAL — review required"))

    print("Protected artifact integrity: PASSED")

    print("Original research datasets: UNCHANGED")

    print("Model retraining: NOT PERFORMED")

    print("Held-out evaluation: NOT RERUN")

    print("Production approval: NOT GRANTED")

    print("Live forecasting: DISABLED")

    print("Automatic trade execution: NOT SUPPORTED")

    if not expanded_complete:
        print("\nDAILY UPDATE PIPELINE: PARTIAL — core completed; stock review required")
        return EXIT_PARTIAL_WATCHLIST

    print("\nDAILY UPDATE PIPELINE: PASSED")
    return EXIT_SUCCESS


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Experimental daily market update "
            "and shadow forecasting controller."
        )
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Execute the proposed validated "
            "daily update stages."
        ),
    )

    parser.add_argument(
        "--self-test", action="store_true",
        help="Test reference selection and expanded result classification without project data.",
    )
    args = parser.parse_args()

    if args.self_test:
        require(not args.execute, "Self-test cannot be combined with --execute.")
        run_reference_sync_self_tests()
        run_expanded_integration_self_tests()
        return

    heading("AUTOMATED DAILY MARKET UPDATE")

    print(
        "Execution mode: "
        + (
            "EXECUTE"
            if args.execute
            else "DRY RUN"
        )
    )

    if not args.execute:

        plan = build_plan()

        display_plan(plan)

        print("\nOriginal sources: UNCHANGED")

        print("Pipeline stages executed: 0")

        print("Market data updated: NO")

        print("Forecast generated: NO")

        print("\nDAILY UPDATE DRY RUN: COMPLETE")

        return

    acquire_lock()

    try:

        plan = build_plan()

        display_plan(plan)

        exit_code = execute_daily_update(plan)
        if exit_code != EXIT_SUCCESS:
            raise SystemExit(exit_code)

    finally:

        LOCK_PATH.unlink(
            missing_ok=True
        )

        print(
            "Exclusive execution lock: RELEASED"
        )


if __name__ == "__main__":
    main()
