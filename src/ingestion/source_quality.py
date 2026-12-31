from __future__ import annotations

import hashlib
import json
import re
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.global_datafeeds import (
    load_market_data,
    validate_market_data,
)

from src.trading_calendar import is_trading_session


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUALITY_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "source_quality"
    / "global_datafeeds"
)

SOURCE_PATTERN = re.compile(
    r"^GFDLCM_(STOCK|INDICES)_(\d{8})\.csv$",
    re.IGNORECASE,
)

POLICY_VERSION = 1

PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
]

SESSION_KEY = [
    "ticker",
    "trading_date",
]


# ============================================================
# Utilities
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


# ============================================================
# Source date validation
# ============================================================

def validate_source_date(frame, path):

    match = SOURCE_PATTERN.fullmatch(
        path.name
    )

    require(
        match is not None,
        f"Unexpected source filename: {path.name}",
    )

    expected_date = datetime.strptime(
        match.group(2),
        "%d%m%Y",
    ).date()

    observed_dates = pd.to_datetime(
        frame["trading_date"],
        errors="raise",
    ).dt.date

    require(
        observed_dates.eq(expected_date).all(),
        f"Unexpected trading date in {path.name}",
    )

    require(
        is_trading_session(
            pd.Timestamp(expected_date)
        ),
        "Source date is not a trading session.",
    )

    expected_group = (
        "security"
        if match.group(1).upper() == "STOCK"
        else "index"
    )

    require(
        frame["instrument_group"].eq(
            expected_group
        ).all(),
        "Unexpected source instrument group.",
    )

    return expected_date.isoformat()


# ============================================================
# Structural anomaly detection
# ============================================================

def detect_invalid_observations(frame):

    require(
        not frame.empty,
        "Market source is empty.",
    )

    require(
        frame[SESSION_KEY + ["timestamp"]]
        .notna().all().all(),
        "Missing observation keys cannot be safely quarantined.",
    )

    prices = frame[PRICE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    volume = pd.to_numeric(
        frame["volume"],
        errors="coerce",
    )

    flags = pd.DataFrame(
        index=frame.index
    )

    flags["invalid_nonfinite_price"] = (
        ~np.isfinite(
            prices.to_numpy(
                dtype=float,
                na_value=np.nan,
            )
        )
    ).any(axis=1)

    flags["invalid_nonpositive_price"] = (
        prices.le(0)
    ).any(axis=1)

    flags["invalid_high"] = (
        prices["high"]
        < prices[
            ["open", "close", "low"]
        ].max(axis=1)
    )

    flags["invalid_low"] = (
        prices["low"]
        > prices[
            ["open", "close", "high"]
        ].min(axis=1)
    )

    flags["invalid_duplicate_key"] = (
        frame.duplicated(
            ["ticker", "timestamp"],
            keep=False,
        )
    )

    flags["invalid_missing_value"] = (
        frame.isna().any(axis=1)
    )

    flags["invalid_volume"] = (
        ~np.isfinite(
            volume.to_numpy(
                dtype=float,
                na_value=np.nan,
            )
        )
        | volume.lt(0).to_numpy()
    )

    flags = flags.fillna(True).astype(bool)

    flags["invalid_observation"] = (
        flags.any(axis=1)
    )

    return flags


# ============================================================
# Instrument-session quarantine
# ============================================================

def quarantine_invalid_sessions(frame):

    flags = detect_invalid_observations(
        frame
    )

    invalid = flags[
        "invalid_observation"
    ]

    affected_sessions = (
        frame.loc[
            invalid,
            SESSION_KEY,
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if affected_sessions.empty:

        clean = frame.copy()

        quarantine = frame.iloc[0:0].copy()

        for column in flags.columns:

            quarantine[column] = (
                flags[column].iloc[0:0]
            )

    else:

        all_keys = pd.MultiIndex.from_frame(
            frame[SESSION_KEY]
        )

        affected_keys = pd.MultiIndex.from_frame(
            affected_sessions
        )

        quarantine_mask = all_keys.isin(
            affected_keys
        )

        clean = frame.loc[
            ~quarantine_mask
        ].copy()

        quarantine = frame.loc[
            quarantine_mask
        ].copy()

        quarantine = quarantine.join(
            flags.loc[
                quarantine_mask
            ]
        )

    require(
        len(clean) + len(quarantine) == len(frame),
        "Source row conservation failed.",
    )

    require(
        not clean.empty,
        "No usable instrument sessions remain.",
    )

    clean = clean.reset_index(
        drop=True
    )

    quarantine = quarantine.reset_index(
        drop=True
    )

    # The original strict validator remains unchanged.

    validate_market_data(clean)

    clean_keys = pd.MultiIndex.from_frame(
        clean[SESSION_KEY]
    )

    quarantine_keys = pd.MultiIndex.from_frame(
        quarantine[SESSION_KEY]
    )

    require(
        len(
            clean_keys.intersection(
                quarantine_keys
            )
        ) == 0,
        "Quarantined session leaked into clean data.",
    )

    invalid_count = int(
        invalid.sum()
    )

    report = {
        "original_records": len(frame),
        "structurally_valid_observations": (
            len(frame) - invalid_count
        ),
        "invalid_observations": invalid_count,
        "usable_records": len(clean),
        "quarantined_records": len(quarantine),
        "quarantined_instrument_sessions": (
            len(affected_sessions)
        ),
        "affected_sessions": [
            {
                "ticker": str(row.ticker),
                "trading_date": str(
                    row.trading_date
                ),
            }
            for row in affected_sessions.itertuples(
                index=False
            )
        ],
        "anomaly_counts": {
            column: int(flags[column].sum())
            for column in flags.columns
        },
        "quarantine_policy": (
            "exclude_entire_affected_instrument_session"
        ),
        "automatic_price_repair_performed": False,
        "production_ingestion_approved": False,
    }

    return clean, quarantine, report


# ============================================================
# Persist quality audit
# ============================================================

def save_quality_audit(
    path,
    source_hash,
    quarantine,
    report,
):

    audit_dir = (
        QUALITY_DIR
        / f"policy_v{POLICY_VERSION}"
        / path.stem
        / source_hash
    )

    manifest_path = (
        audit_dir
        / "source_quality_manifest.json"
    )

    quarantine_path = (
        audit_dir
        / "quarantined_records.parquet"
    )

    if audit_dir.exists():

        require(
            manifest_path.is_file(),
            "Existing source quality manifest missing.",
        )

        existing = json.loads(
            manifest_path.read_text(
                encoding="utf-8-sig"
            )
        )

        require(
            existing["source_sha256"] == source_hash,
            "Existing quality audit source hash mismatch.",
        )

        require(
            existing["policy_version"] == POLICY_VERSION,
            "Existing quality audit policy mismatch.",
        )

        require(
            existing["quality_assessment"] == report,
            "Existing quality assessment changed.",
        )

        if not quarantine.empty:

            require(
                quarantine_path.is_file(),
                "Stored quarantined records are missing.",
            )

            require(
                file_sha256(quarantine_path)
                == existing["quarantine_sha256"],
                "Stored quarantine integrity failure.",
            )

        else:

            require(
                existing["quarantine_sha256"] is None,
                "Unexpected stored quarantine hash.",
            )

            require(
                not quarantine_path.exists(),
                "Unexpected stored quarantine file.",
            )

        return audit_dir

    audit_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".quality_",
        dir=audit_dir.parent,
    ) as temporary_root:

        temporary_dir = (
            Path(temporary_root)
            / "audit"
        )

        temporary_dir.mkdir()

        quarantine_hash = None

        if not quarantine.empty:

            temporary_quarantine = (
                temporary_dir
                / "quarantined_records.parquet"
            )

            quarantine.to_parquet(
                temporary_quarantine,
                index=False,
                compression="zstd",
            )

            reloaded = pd.read_parquet(
                temporary_quarantine
            )

            pd.testing.assert_frame_equal(
                quarantine,
                reloaded,
                check_dtype=False,
                check_exact=True,
            )

            quarantine_hash = file_sha256(
                temporary_quarantine
            )

        manifest = {
            "policy_version": POLICY_VERSION,
            "generated_at_utc": utc_now(),
            "source_filename": path.name,
            "source_sha256": source_hash,
            "quality_assessment": report,
            "quarantine_sha256": quarantine_hash,
            "original_source_modified": False,
        }

        (
            temporary_dir
            / "source_quality_manifest.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=4,
            ),
            encoding="utf-8",
        )

        require(
            not audit_dir.exists(),
            "Quality audit already exists.",
        )

        temporary_dir.rename(
            audit_dir
        )

    return audit_dir


# ============================================================
# Production-facing source loader
# ============================================================

def load_quality_checked_market_data(path):

    path = Path(path)

    original_hash = file_sha256(
        path
    )

    frame = load_market_data(path)

    trading_date = validate_source_date(
        frame,
        path,
    )

    clean, quarantine, report = (
        quarantine_invalid_sessions(frame)
    )

    report["trading_date"] = trading_date

    require(
        file_sha256(path) == original_hash,
        "Original source changed during quality validation.",
    )

    audit_dir = save_quality_audit(
        path,
        original_hash,
        quarantine,
        report,
    )

    print(
        "Original observations: "
        f"{report['original_records']:,}"
    )

    print(
        "Invalid observations: "
        f"{report['invalid_observations']:,}"
    )

    if not quarantine.empty:

        print(
            "Quarantined instrument sessions: "
            f"{report['quarantined_instrument_sessions']}"
        )

        print(
            "Quarantined observations: "
            f"{report['quarantined_records']:,}"
        )

        print(
            "Affected sessions: "
            f"{report['affected_sessions']}"
        )

        print(
            f"Quarantine audit: {audit_dir}"
        )

    print(
        "Usable observations: "
        f"{report['usable_records']:,}"
    )

    print("Strict usable-data validation: PASSED")

    print("Instrument-session isolation: PASSED")

    print("Original source: UNCHANGED")

    return clean


# ============================================================
# Self-tests
# ============================================================

def run_self_tests():

    timestamp = pd.to_datetime(
        [
            "2026-12-10 09:15:59",
            "2026-12-10 09:16:59",
            "2026-12-10 09:15:59",
            "2026-12-10 09:16:59",
        ]
    ).tz_localize(
        "Asia/Kolkata"
    )

    frame = pd.DataFrame(
        {
            "ticker": [
                "GOOD.NSE",
                "GOOD.NSE",
                "BAD.NSE",
                "BAD.NSE",
            ],
            "timestamp": timestamp,
            "trading_date": timestamp.date,
            "open": [
                100.0,
                101.0,
                100.0,
                105.0,
            ],
            "high": [
                102.0,
                103.0,
                102.0,
                100.0,
            ],
            "low": [
                99.0,
                100.0,
                99.0,
                99.0,
            ],
            "close": [
                101.0,
                102.0,
                101.0,
                100.0,
            ],
            "volume": [
                10,
                20,
                30,
                40,
            ],
            "open_interest": [
                0,
                0,
                0,
                0,
            ],
            "instrument_group": [
                "security"
            ] * 4,
            "source": [
                "global_datafeeds"
            ] * 4,
        }
    )

    clean, quarantine, report = (
        quarantine_invalid_sessions(frame)
    )

    require(
        len(clean) == 2,
        "Valid record preservation failed.",
    )

    require(
        len(quarantine) == 2,
        "Full instrument-session quarantine failed.",
    )

    require(
        report["invalid_observations"] == 1,
        "Anomaly count validation failed.",
    )

    require(
        set(clean["ticker"]) == {"GOOD.NSE"},
        "Valid instrument isolation failed.",
    )

    require(
        set(quarantine["ticker"]) == {"BAD.NSE"},
        "Quarantine instrument isolation failed.",
    )

    print("Anomaly detection: PASSED")
    print("Valid observation preservation: PASSED")
    print("Entire affected session quarantine: PASSED")
    print("Row count conservation: PASSED")
    print("Strict validator preservation: PASSED")

    print(
        "\nSOURCE QUALITY SELF-TESTS: PASSED"
    )


if __name__ == "__main__":
    run_self_tests()