
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DATA_DIR = (
    PROJECT_ROOT / "data/processed/model_data"
)

INPUT_PATH = (
    MODEL_DATA_DIR / "training_dataset.parquet"
)

TARGET_MANIFEST_PATH = (
    MODEL_DATA_DIR / "target_manifest.json"
)

OUTPUT_DIR = MODEL_DATA_DIR / "splits"

SPLIT_MANIFEST_PATH = (
    OUTPUT_DIR / "split_manifest.json"
)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

KEY_COLUMNS = [
    "ticker",
    "trading_date",
]

DATE_COLUMNS = [
    "trading_date",
    "target_date",
]


# ============================================================
# LOAD MODEL DATA
# ============================================================

def load_model_data():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    if not TARGET_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            TARGET_MANIFEST_PATH
        )

    df = pd.read_parquet(INPUT_PATH)

    with open(
        TARGET_MANIFEST_PATH,
        encoding="utf-8",
    ) as file:

        manifest = json.load(file)

    feature_columns = manifest[
        "candidate_features"
    ]

    target_columns = (
        manifest["regression_targets"]
        + [manifest["classification_target"]]
    )

    required_columns = (
        KEY_COLUMNS
        + ["close", "target_date"]
        + feature_columns
        + target_columns
        + manifest["actual_price_columns"]
    )

    missing = (
        set(required_columns)
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    assert len(feature_columns) == len(
        set(feature_columns)
    )

    assert len(feature_columns) == (
        manifest["candidate_feature_count"]
    )

    assert not any(
        column.startswith("target_")
        for column in feature_columns
    )

    assert set(feature_columns).isdisjoint(
        KEY_COLUMNS + ["close"]
    )

    assert not df[
        KEY_COLUMNS + DATE_COLUMNS
    ].isna().any().any()

    for column in DATE_COLUMNS:

        df[column] = pd.to_datetime(
            df[column]
        ).astype("datetime64[ms]")

    df = df.sort_values(
        ["trading_date", "ticker"]
    ).reset_index(drop=True)

    assert not df.empty

    assert not df.duplicated(
        KEY_COLUMNS
    ).any()

    assert (
        df["target_date"]
        > df["trading_date"]
    ).all()

    assert df[
        target_columns
    ].notna().all().all()

    for column in feature_columns:

        assert pd.api.types.is_numeric_dtype(
            df[column]
        ), column

    assert not np.isinf(
        df[feature_columns]
        .to_numpy(dtype=float)
    ).any()

    assert np.isfinite(
        df[manifest["regression_targets"]]
        .to_numpy(dtype=float)
    ).all()

    assert df[
        manifest["classification_target"]
    ].isin([0, 1, 2]).all()

    return df, manifest


# ============================================================
# CHRONOLOGICAL SPLITTING
# ============================================================

def create_splits(df):

    dates = pd.DatetimeIndex(
        df["trading_date"]
        .unique()
    ).sort_values()

    total_dates = len(dates)

    train_end = int(
        total_dates * TRAIN_RATIO
    )

    validation_end = int(
        total_dates
        * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    if not (
        0 < train_end
        < validation_end
        < total_dates
    ):
        raise ValueError(
            "Insufficient historical sessions."
        )

    validation_start = dates[train_end]

    test_start = dates[validation_end]

    # Before purging boundary observations.

    train_original = df.loc[
        df["trading_date"] < validation_start
    ].copy()

    validation_original = df.loc[
        (
            df["trading_date"] >= validation_start
        )
        & (
            df["trading_date"] < test_start
        )
    ].copy()

    test = df.loc[
        df["trading_date"] >= test_start
    ].copy()

    # Purge training observations whose
    # labels reach into the validation period.

    train = train_original.loc[
        train_original["target_date"]
        < validation_start
    ].copy()

    # Purge validation observations whose
    # labels reach into the test period.

    validation = validation_original.loc[
        validation_original["target_date"]
        < test_start
    ].copy()

    train_purged = (
        len(train_original) - len(train)
    )

    validation_purged = (
        len(validation_original)
        - len(validation)
    )

    splits = {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(
            drop=True
        ),
        "test": test.reset_index(drop=True),
    }

    purge_information = {
        "training_rows_purged": train_purged,
        "validation_rows_purged": (
            validation_purged
        ),
        "total_rows_purged": (
            train_purged + validation_purged
        ),
    }

    return splits, purge_information


# ============================================================
# SPLIT VALIDATION
# ============================================================

def validate_splits(
    original,
    splits,
    purge_information,
):

    print("\nSPLIT VALIDATION")
    print("=" * 65)

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    for name, frame in splits.items():

        assert not frame.empty, (
            f"Empty {name} dataset."
        )

        assert not frame.duplicated(
            KEY_COLUMNS
        ).any()

    print("Non-empty datasets: PASSED")
    print("Duplicate validation: PASSED")

    # Feature-date boundaries.

    assert (
        train["trading_date"].max()
        < validation["trading_date"].min()
    )

    assert (
        validation["trading_date"].max()
        < test["trading_date"].min()
    )

    print("Chronological ordering: PASSED")

    # Target-date boundary purging.

    assert (
        train["target_date"].max()
        < validation["trading_date"].min()
    )

    assert (
        validation["target_date"].max()
        < test["trading_date"].min()
    )

    print("Target boundary isolation: PASSED")

    # No overlapping trading dates.

    train_dates = set(
        train["trading_date"]
    )

    validation_dates = set(
        validation["trading_date"]
    )

    test_dates = set(
        test["trading_date"]
    )

    assert train_dates.isdisjoint(
        validation_dates
    )

    assert train_dates.isdisjoint(
        test_dates
    )

    assert validation_dates.isdisjoint(
        test_dates
    )

    print("Trading date isolation: PASSED")

    # No overlapping ticker-date records.

    combined = pd.concat(
        list(splits.values()),
        ignore_index=True,
    )

    assert not combined.duplicated(
        KEY_COLUMNS
    ).any()

    print("Record isolation: PASSED")

    # Validate record accounting.

    accounted_records = (
        len(combined)
        + purge_information["total_rows_purged"]
    )

    assert accounted_records == len(original)

    print("Record accounting: PASSED")

    # Validate instrument coverage for
    # our current fixed pilot universe.

    original_tickers = set(
        original["ticker"]
    )

    for name, frame in splits.items():

        assert set(
            frame["ticker"]
        ) == original_tickers, (
            f"Missing instruments in {name}"
        )

    print("Instrument coverage: PASSED")

    # Verify that every retained record
    # is unchanged from the original data.

    original_indexed = original.set_index(
        KEY_COLUMNS
    )

    combined_indexed = combined.set_index(
        KEY_COLUMNS
    )

    expected = original_indexed.loc[
        combined_indexed.index
    ]

    pd.testing.assert_frame_equal(
        expected,
        combined_indexed,
    )

    print("Original data integrity: PASSED")


# ============================================================
# SPLIT SUMMARY
# ============================================================

def print_split_summary(
    original,
    splits,
    purge_information,
    manifest,
):

    print("\nCHRONOLOGICAL DATASET SUMMARY")
    print("=" * 85)

    rows = []

    for name, frame in splits.items():

        rows.append({
            "dataset": name,
            "records": len(frame),
            "sessions": frame[
                "trading_date"
            ].nunique(),
            "instruments": frame[
                "ticker"
            ].nunique(),
            "start_date": str(
                frame["trading_date"]
                .min().date()
            ),
            "end_date": str(
                frame["trading_date"]
                .max().date()
            ),
            "latest_target": str(
                frame["target_date"]
                .max().date()
            ),
        })

    summary = pd.DataFrame(rows)

    print(
        summary.to_string(index=False)
    )

    print("\nRECORD ACCOUNTING")
    print("=" * 65)

    print(
        f"Original records: {len(original):,}"
    )

    for name, frame in splits.items():

        print(
            f"{name.capitalize()} records: "
            f"{len(frame):,}"
        )

    print(
        "Purged training records:",
        purge_information[
            "training_rows_purged"
        ],
    )

    print(
        "Purged validation records:",
        purge_information[
            "validation_rows_purged"
        ],
    )

    print(
        "Total records purged:",
        purge_information[
            "total_rows_purged"
        ],
    )

    print(
        "Candidate features:",
        manifest["candidate_feature_count"],
    )

    print("\nTest performance: NOT EVALUATED")


# ============================================================
# SAVE DATASETS
# ============================================================

def save_splits(
    splits,
    purge_information,
    target_manifest,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_details = {}

    for name, frame in splits.items():

        path = OUTPUT_DIR / f"{name}.parquet"

        temp_path = path.with_suffix(
            ".tmp.parquet"
        )

        frame.to_parquet(
            temp_path,
            engine="pyarrow",
            compression="zstd",
            index=False,
        )

        reloaded = pd.read_parquet(
            temp_path
        )

        for column in DATE_COLUMNS:

            reloaded[column] = (
                reloaded[column]
                .astype("datetime64[ms]")
            )

        pd.testing.assert_frame_equal(
            frame,
            reloaded,
            check_dtype=True,
            check_exact=True,
        )

        temp_path.replace(path)

        split_details[name] = {
            "filename": path.name,
            "records": len(frame),
            "sessions": int(
                frame["trading_date"].nunique()
            ),
            "start_date": str(
                frame["trading_date"]
                .min().date()
            ),
            "end_date": str(
                frame["trading_date"]
                .max().date()
            ),
            "latest_target_date": str(
                frame["target_date"]
                .max().date()
            ),
        }

        print(
            f"{path.name}: saved and verified"
        )

    source_hash = hashlib.sha256(
        INPUT_PATH.read_bytes()
    ).hexdigest()

    manifest = {
        "split_method": (
            "chronological_with_target_purge"
        ),
        "train_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": (
            1 - TRAIN_RATIO - VALIDATION_RATIO
        ),
        "source_sha256": source_hash,
        "candidate_features": (
            target_manifest["candidate_features"]
        ),
        "regression_targets": (
            target_manifest["regression_targets"]
        ),
        "classification_target": (
            target_manifest["classification_target"]
        ),
        "sideways_threshold": (
            target_manifest["sideways_threshold"]
        ),
        "purge_information": purge_information,
        "splits": split_details,
        "preprocessing_completed": False,
        "test_evaluated": False,
    }

    temporary_manifest = (
        SPLIT_MANIFEST_PATH.with_suffix(".tmp")
    )

    temporary_manifest.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    temporary_manifest.replace(
        SPLIT_MANIFEST_PATH
    )

    print("split_manifest.json: saved")

    print("Parquet round-trip validation: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nCHRONOLOGICAL DATASET SPLITTING")
    print("=" * 65)

    original, manifest = load_model_data()

    print(
        f"Historical labeled records: "
        f"{len(original):,}"
    )

    print(
        f"Instruments: "
        f"{original['ticker'].nunique()}"
    )

    splits, purge_information = (
        create_splits(original)
    )

    validate_splits(
        original,
        splits,
        purge_information,
    )

    print_split_summary(
        original,
        splits,
        purge_information,
        manifest,
    )

    print("\nSAVING DATASETS")
    print("=" * 65)

    save_splits(
        splits,
        purge_information,
        manifest,
    )

    print("\nOriginal dataset: UNCHANGED")
    print("CHRONOLOGICAL DATASET SPLITTING: PASSED")


if __name__ == "__main__":
    main()
