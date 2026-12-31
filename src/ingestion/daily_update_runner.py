from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
import uuid

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DIR = (
    PROJECT_ROOT
    / "logs"
    / "daily_update"
)

PIPELINE_MODULE = "src.ingestion.daily_update"

SCHEMA_VERSION = 1


# ============================================================
# Utilities
# ============================================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def heading(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def create_run_directory():

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    suffix = uuid.uuid4().hex[:8]

    run_id = f"{timestamp}_{suffix}"

    directory = LOG_DIR / run_id

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_id, directory


def save_report(report, path):

    temporary_path = path.with_suffix(
        ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def emit(message, log_handle):

    print(
        message,
        end="",
        flush=True,
    )

    log_handle.write(message)

    log_handle.flush()


# ============================================================
# Execution status classification
# ============================================================

def classify_exit_code(
    exit_code,
    execute,
):

    if exit_code == 0:

        return (
            "SUCCESS"
            if execute
            else "DRY_RUN_COMPLETE"
        )

    if exit_code == 2 and execute:

        return "BLOCKED_MISSING_DATA"

    if exit_code == 3 and execute:

        return "PARTIAL_WATCHLIST_REVIEW_REQUIRED"

    return "FAILED"


def run_self_tests():

    assert classify_exit_code(
        0,
        True,
    ) == "SUCCESS"

    assert classify_exit_code(
        0,
        False,
    ) == "DRY_RUN_COMPLETE"

    assert classify_exit_code(
        2,
        True,
    ) == "BLOCKED_MISSING_DATA"

    assert classify_exit_code(
        2,
        False,
    ) == "FAILED"

    assert classify_exit_code(
        1,
        True,
    ) == "FAILED"

    assert classify_exit_code(
        130,
        True,
    ) == "FAILED"

    assert classify_exit_code(
        3,
        True,
    ) == "PARTIAL_WATCHLIST_REVIEW_REQUIRED"

    assert classify_exit_code(
        3,
        False,
    ) == "FAILED"

    print(
        "Execution status classification: PASSED"
    )


# ============================================================
# Construct execution command
# ============================================================

def build_command(execute):

    command = [
        sys.executable,
        "-u",
        "-m",
        PIPELINE_MODULE,
    ]

    if execute:

        command.append(
            "--execute"
        )

    return command


# ============================================================
# Daily execution runner
# ============================================================

def run_daily_update(execute):

    heading("DAILY UPDATE EXECUTION RUNNER")

    run_self_tests()

    run_id, directory = (
        create_run_directory()
    )

    log_path = (
        directory
        / "execution.log"
    )

    report_path = (
        directory
        / "execution_report.json"
    )

    command = build_command(
        execute
    )

    started = utc_now()

    start_counter = perf_counter()

    mode = (
        "EXECUTE"
        if execute
        else "DRY_RUN"
    )

    report = {

        "schema_version": SCHEMA_VERSION,

        "run_id": run_id,

        "execution_mode": mode,

        "status": "RUNNING",

        "started_utc": started,

        "completed_utc": None,

        "duration_seconds": None,

        "runner_pid": os.getpid(),

        "pipeline_pid": None,

        "pipeline_exit_code": None,

        "runner_exit_code": None,

        "command": command,

        "log_file": str(
            log_path.relative_to(
                PROJECT_ROOT
            )
        ),

        "error": None,

        "production_approval_granted": False,

        "live_forecasting_enabled": False,

    }

    save_report(
        report,
        report_path,
    )

    print(f"Run identifier: {run_id}")

    print(f"Execution mode: {mode}")

    print(f"Execution log: {log_path}")

    print(f"Execution report: {report_path}")

    environment = os.environ.copy()

    environment["PYTHONIOENCODING"] = "utf-8"

    environment["PYTHONUNBUFFERED"] = "1"

    process = None

    runner_exit_code = 1

    with log_path.open(
        "x",
        encoding="utf-8",
    ) as log_handle:

        emit(
            f"Run identifier: {run_id}\n"
            f"Execution mode: {mode}\n"
            f"Started UTC: {started}\n"
            f"Command: "
            f"{subprocess.list2cmdline(command)}\n\n",
            log_handle,
        )

        try:

            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            report["pipeline_pid"] = (
                process.pid
            )

            save_report(
                report,
                report_path,
            )

            if process.stdout is None:

                raise RuntimeError(
                    "Pipeline output stream unavailable."
                )

            for line in process.stdout:

                emit(
                    line,
                    log_handle,
                )

            process.stdout.close()

            exit_code = process.wait()

            report["pipeline_exit_code"] = (
                exit_code
            )

            report["status"] = (
                classify_exit_code(
                    exit_code,
                    execute,
                )
            )

            runner_exit_code = exit_code

        except KeyboardInterrupt:

            report["status"] = "INTERRUPTED"

            report["error"] = (
                "Execution interrupted by operator. "
                "Verify whether the pipeline is still "
                "active before starting another run."
            )

            runner_exit_code = 130

            if process is not None:

                report["pipeline_exit_code"] = (
                    process.poll()
                )

            emit(
                "\nExecution interrupted.\n",
                log_handle,
            )

            emit(
                "Do not manually delete the pipeline lock "
                "until process termination is confirmed.\n",
                log_handle,
            )

        except Exception as exc:

            report["status"] = "FAILED"

            report["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

            if process is not None:

                report["pipeline_exit_code"] = (
                    process.poll()
                )

            runner_exit_code = 1

            emit(
                "\nEXECUTION RUNNER ERROR\n",
                log_handle,
            )

            emit(
                traceback.format_exc(),
                log_handle,
            )

        finally:

            report["completed_utc"] = (
                utc_now()
            )

            report["duration_seconds"] = round(
                perf_counter() - start_counter,
                3,
            )

            report["runner_exit_code"] = (
                runner_exit_code
            )

            save_report(
                report,
                report_path,
            )

            emit(
                "\n"
                + "=" * 75
                + "\nEXECUTION RUNNER FINAL SUMMARY\n"
                + "=" * 75
                + "\n",
                log_handle,
            )

            emit(
                f"Run ID: {run_id}\n"
                f"Execution mode: {mode}\n"
                f"Execution status: "
                f"{report['status']}\n"
                f"Pipeline exit code: "
                f"{report['pipeline_exit_code']}\n"
                f"Runner exit code: "
                f"{runner_exit_code}\n"
                f"Duration seconds: "
                f"{report['duration_seconds']}\n"
                f"Execution log: {log_path}\n"
                f"Execution report: {report_path}\n",
                log_handle,
            )

    return runner_exit_code


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Execute and record the daily market "
            "update pipeline with persistent logs."
        )
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Execute validated pipeline stages. "
            "Default mode is dry run."
        ),
    )

    args = parser.parse_args()

    exit_code = run_daily_update(
        args.execute
    )

    raise SystemExit(
        exit_code
    )


if __name__ == "__main__":
    main()
