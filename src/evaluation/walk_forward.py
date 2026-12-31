from pathlib import Path

import numpy as np
import pandas as pd

from src.models.preprocessing import (
    fit_preprocessor,
    prepare_labelled_dataset,
    validate_dataset,
    validate_preprocessed,
    validate_transform_consistency,
    save_parquet,
    save_json,
    load_json,
    file_sha256,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_DATA_DIR = (
    ROOT / "data" / "processed" / "model_data"
)

SPLIT_DIR = MODEL_DATA_DIR / "splits"

PREPROCESSED_DIR = (
    MODEL_DATA_DIR / "preprocessed"
)

OUTPUT_DIR = (
    MODEL_DATA_DIR / "walk_forward"
)

FOLD_DIR = OUTPUT_DIR / "folds"


# ============================================================
# WALK-FORWARD CONFIGURATION
# ============================================================

N_FOLDS = 5

VALIDATION_SESSIONS = 100

MIN_TRAINING_SESSIONS = 500


# ============================================================
# LOAD DEVELOPMENT DATA
# ============================================================

def load_development_data():

    split_manifest = load_json(
        SPLIT_DIR / "split_manifest.json"
    )

    preprocessing_manifest = load_json(
        PREPROCESSED_DIR
        / "preprocessing_manifest.json"
    )

    candidates = list(
        split_manifest["candidate_features"]
    )

    source_hashes = {}

    frames = []

    # Only load the original training and
    # validation partitions.

    for name in ["train", "validation"]:

        filename = f"{name}.parquet"

        path = SPLIT_DIR / filename

        actual_hash = file_sha256(path)

        expected_hash = (
            preprocessing_manifest[
                "source_files"
            ][filename]
        )

        if actual_hash != expected_hash:

            raise ValueError(
                f"Source dataset changed: {filename}"
            )

        source_hashes[filename] = actual_hash

        frame = pd.read_parquet(path)

        validate_dataset(
            frame,
            candidates,
            name.upper(),
        )

        for column in [
            "trading_date",
            "target_date",
        ]:

            frame[column] = pd.to_datetime(
                frame[column]
            ).astype("datetime64[ms]")

        frames.append(frame)

    original_train, original_validation = frames

    if (
        original_train["target_date"].max()
        >= original_validation[
            "trading_date"
        ].min()
    ):

        raise ValueError(
            "Original chronological boundary invalid."
        )

    development = pd.concat(
        frames,
        ignore_index=True,
    ).sort_values(
        [
            "trading_date",
            "ticker",
        ]
    ).reset_index(drop=True)

    if development.duplicated(
        ["ticker", "trading_date"]
    ).any():

        raise ValueError(
            "Duplicate stock-session observations."
        )

    source_hashes[
        "split_manifest.json"
    ] = file_sha256(
        SPLIT_DIR / "split_manifest.json"
    )

    expected_split_hash = (
        preprocessing_manifest[
            "source_files"
        ]["split_manifest.json"]
    )

    if (
        source_hashes["split_manifest.json"]
        != expected_split_hash
    ):

        raise ValueError(
            "Original split manifest changed."
        )

    print(
        "Development dataset integrity: PASSED"
    )

    print(
        f"Development records: "
        f"{len(development):,}"
    )

    print(
        f"Development trading sessions: "
        f"{development['trading_date'].nunique()}"
    )

    print(
        f"Development stocks: "
        f"{development['ticker'].nunique()}"
    )

    return (
        development,
        candidates,
        source_hashes,
        split_manifest,
    )


# ============================================================
# VALIDATE CROSS-SECTIONAL COVERAGE
# ============================================================

def validate_stock_coverage(frame):

    expected_tickers = set(
        frame["ticker"].unique()
    )

    grouped = frame.groupby(
        "trading_date"
    )["ticker"]

    for date, tickers in grouped:

        actual_tickers = set(tickers)

        if (
            actual_tickers != expected_tickers
            or len(tickers) != len(expected_tickers)
        ):

            raise ValueError(
                f"Inconsistent stock coverage: {date}"
            )

    print(
        "Cross-sectional stock coverage: PASSED"
    )


# ============================================================
# CREATE FOLD SCHEDULE
# ============================================================

def create_fold_schedule(development):

    dates = pd.DatetimeIndex(
        development["trading_date"].unique()
    ).sort_values()

    total_sessions = len(dates)

    total_validation_sessions = (
        N_FOLDS * VALIDATION_SESSIONS
    )

    initial_training_sessions = (
        total_sessions
        - total_validation_sessions
    )

    if (
        initial_training_sessions
        < MIN_TRAINING_SESSIONS
    ):

        raise ValueError(
            "Insufficient history for walk-forward "
            "validation configuration."
        )

    schedule = []

    for index in range(N_FOLDS):

        validation_start_index = (
            initial_training_sessions
            + index * VALIDATION_SESSIONS
        )

        validation_end_index = (
            validation_start_index
            + VALIDATION_SESSIONS
        )

        training_dates = dates[
            :validation_start_index
        ]

        validation_dates = dates[
            validation_start_index:
            validation_end_index
        ]

        schedule.append({
            "fold": index + 1,

            "potential_training_dates":
                training_dates,

            "validation_dates":
                validation_dates,
        })

    return schedule


# ============================================================
# CONSTRUCT ONE FOLD
# ============================================================

def construct_fold(
    development,
    schedule,
):

    potential_training_dates = schedule[
        "potential_training_dates"
    ]

    validation_dates = schedule[
        "validation_dates"
    ]

    validation_start = validation_dates.min()

    train_before_purge = development.loc[
        development["trading_date"].isin(
            potential_training_dates
        )
    ].copy()

    # Remove labels that are not yet available
    # before the validation window starts.

    purge_mask = (
        train_before_purge["target_date"]
        >= validation_start
    )

    purged = train_before_purge.loc[
        purge_mask
    ].copy()

    train = train_before_purge.loc[
        ~purge_mask
    ].copy()

    validation = development.loc[
        development["trading_date"].isin(
            validation_dates
        )
    ].copy()

    train = train.reset_index(drop=True)

    validation = validation.reset_index(
        drop=True
    )

    if train.empty or validation.empty:

        raise ValueError(
            "Empty walk-forward fold."
        )

    return train, validation, purged


# ============================================================
# VALIDATE FOLD BOUNDARIES
# ============================================================

def validate_fold_boundaries(
    train,
    validation,
):

    train_dates = set(
        train["trading_date"]
    )

    validation_dates = set(
        validation["trading_date"]
    )

    if train_dates & validation_dates:

        raise ValueError(
            "Overlapping training and validation dates."
        )

    if (
        train["trading_date"].max()
        >= validation["trading_date"].min()
    ):

        raise ValueError(
            "Chronological order invalid."
        )

    if (
        train["target_date"].max()
        >= validation["trading_date"].min()
    ):

        raise ValueError(
            "Training labels overlap validation."
        )

    if (
        len(validation_dates)
        != VALIDATION_SESSIONS
    ):

        raise ValueError(
            "Unexpected validation session count."
        )

    if (
        len(train_dates)
        < MIN_TRAINING_SESSIONS
    ):

        raise ValueError(
            "Insufficient training sessions after purge."
        )

    if (
        set(train["ticker"])
        != set(validation["ticker"])
    ):

        raise ValueError(
            "Training and validation universe mismatch."
        )

    print(
        "Chronological fold boundaries: PASSED"
    )

    print(
        "Target-date purging: PASSED"
    )

    print(
        "Cross-sectional universe consistency: PASSED"
    )


# ============================================================
# FOLD SUMMARY
# ============================================================

def date_string(value):

    return str(
        pd.Timestamp(value).date()
    )


def summarize_fold(
    fold_number,
    train,
    validation,
    purged,
    preprocessor,
):

    return {
        "fold": fold_number,

        "training_rows": len(train),

        "training_sessions":
            train["trading_date"].nunique(),

        "training_start": date_string(
            train["trading_date"].min()
        ),

        "training_end": date_string(
            train["trading_date"].max()
        ),

        "latest_training_target": date_string(
            train["target_date"].max()
        ),

        "validation_rows": len(validation),

        "validation_sessions":
            validation["trading_date"].nunique(),

        "validation_start": date_string(
            validation["trading_date"].min()
        ),

        "validation_end": date_string(
            validation["trading_date"].max()
        ),

        "latest_validation_target": date_string(
            validation["target_date"].max()
        ),

        "purged_rows": len(purged),

        "purged_sessions":
            purged["trading_date"].nunique(),

        "feature_count":
            preprocessor["selected_feature_count"],

        "stock_count":
            train["ticker"].nunique(),
    }


# ============================================================
# SAVE FOLD DATA
# ============================================================

def save_fold(
    fold_number,
    train,
    validation,
    train_processed,
    validation_processed,
    preprocessor,
    summary,
    source_hashes,
):

    path = FOLD_DIR / (
        f"fold_{fold_number:02d}"
    )

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_parquet(
        train_processed,
        path / "train.parquet",
    )

    save_parquet(
        validation_processed,
        path / "validation.parquet",
    )

    preprocessor["fold"] = fold_number

    preprocessor["source_files"] = (
        source_hashes.copy()
    )

    preprocessor["validation_rows"] = len(
        validation
    )

    preprocessor["walk_forward"] = True

    save_json(
        preprocessor,
        path / "preprocessing_manifest.json",
    )

    # Preserve the exact raw-data split definition.

    fold_manifest = {
        **summary,

        "training_dates": [
            date_string(date)

            for date in sorted(
                train["trading_date"].unique()
            )
        ],

        "validation_dates": [
            date_string(date)

            for date in sorted(
                validation["trading_date"].unique()
            )
        ],

        "source_files": source_hashes.copy(),

        "output_files": {
            filename: file_sha256(
                path / filename
            )

            for filename in [
                "train.parquet",
                "validation.parquet",
                "preprocessing_manifest.json",
            ]
        },

        "preprocessing_fitted_on":
            "fold_training_only",

        "test_evaluated": False,
    }

    save_json(
        fold_manifest,
        path / "fold_manifest.json",
    )

    print(
        f"Fold {fold_number}: saved and verified"
    )


# ============================================================
# VALIDATE COMPLETE FOLD SCHEDULE
# ============================================================

def validate_complete_schedule(
    summaries,
    validation_history,
    training_history,
):

    if len(summaries) != N_FOLDS:

        raise ValueError(
            "Incorrect number of folds."
        )

    if len(validation_history) != (
        N_FOLDS * VALIDATION_SESSIONS
    ):

        raise ValueError(
            "Repeated or missing validation sessions."
        )

    for index in range(1, len(training_history)):

        previous_training = training_history[
            index - 1
        ]

        current_training = training_history[
            index
        ]

        if not previous_training.issubset(
            current_training
        ):

            raise ValueError(
                "Training windows are not expanding."
            )

    print(
        "Non-overlapping validation windows: PASSED"
    )

    print(
        "Expanding training windows: PASSED"
    )

    print(
        "Complete fold schedule: PASSED"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("WALK-FORWARD VALIDATION FRAMEWORK")

    print("=" * 75)

    (
        development,
        candidates,
        source_hashes,
        split_manifest,
    ) = load_development_data()

    validate_stock_coverage(
        development
    )

    schedule = create_fold_schedule(
        development
    )

    summaries = []

    validation_history = set()

    training_history = []

    # --------------------------------------------------------
    # Construct and preprocess each fold independently
    # --------------------------------------------------------

    for definition in schedule:

        fold_number = definition["fold"]

        print("\n" + "=" * 75)

        print(
            f"WALK-FORWARD FOLD {fold_number}"
        )

        print("=" * 75)

        (
            train,
            validation,
            purged,
        ) = construct_fold(
            development,
            definition,
        )

        validate_fold_boundaries(
            train,
            validation,
        )

        current_validation_dates = set(
            validation["trading_date"]
        )

        if (
            current_validation_dates
            & validation_history
        ):

            raise ValueError(
                "Validation dates repeated across folds."
            )

        validation_history.update(
            current_validation_dates
        )

        training_history.append(
            set(train["trading_date"])
        )

        # Fit preprocessing exclusively on this
        # fold's training partition.

        preprocessor = fit_preprocessor(
            train,
            candidates,
        )

        train_processed = (
            prepare_labelled_dataset(
                train,
                preprocessor,
            )
        )

        validation_processed = (
            prepare_labelled_dataset(
                validation,
                preprocessor,
            )
        )

        validate_preprocessed(
            train,
            train_processed,
            preprocessor,
            "TRAIN",
        )

        validate_preprocessed(
            validation,
            validation_processed,
            preprocessor,
            "VALIDATION",
        )

        validate_transform_consistency(
            validation,
            preprocessor,
        )

        summary = summarize_fold(
            fold_number,
            train,
            validation,
            purged,
            preprocessor,
        )

        summaries.append(summary)

        print(
            f"Training records: "
            f"{summary['training_rows']:,}"
        )

        print(
            f"Validation records: "
            f"{summary['validation_rows']:,}"
        )

        print(
            f"Purged records: "
            f"{summary['purged_rows']:,}"
        )

        print(
            f"Selected features: "
            f"{summary['feature_count']}"
        )

        save_fold(
            fold_number,
            train,
            validation,
            train_processed,
            validation_processed,
            preprocessor,
            summary,
            source_hashes,
        )

    # --------------------------------------------------------
    # Validate entire schedule
    # --------------------------------------------------------

    validate_complete_schedule(
        summaries,
        validation_history,
        training_history,
    )

    # Verify source files remain unchanged.

    for filename, expected_hash in (
        source_hashes.items()
    ):

        actual_hash = file_sha256(
            SPLIT_DIR / filename
        )

        assert actual_hash == expected_hash

    print(
        "Original source integrity: PASSED"
    )

    # --------------------------------------------------------
    # Save consolidated schedule
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_frame = pd.DataFrame(
        summaries
    )

    summary_path = (
        OUTPUT_DIR / "fold_summary.csv"
    )

    summary_frame.to_csv(
        summary_path,
        index=False,
    )

    manifest = {
        "version": 1,

        "validation_method":
            "expanding_window_walk_forward",

        "fold_count": N_FOLDS,

        "validation_sessions_per_fold":
            VALIDATION_SESSIONS,

        "minimum_training_sessions":
            MIN_TRAINING_SESSIONS,

        "development_rows": len(development),

        "development_sessions":
            development["trading_date"].nunique(),

        "development_stocks":
            development["ticker"].nunique(),

        "candidate_features": candidates,

        "sideways_threshold": float(
            split_manifest["sideways_threshold"]
        ),

        "total_validation_sessions":
            len(validation_history),

        "total_validation_rows": int(
            summary_frame["validation_rows"].sum()
        ),

        "source_files": source_hashes,

        "folds": summaries,

        "preprocessing_policy":
            "refit_independently_for_each_fold",

        "target_purging_enabled": True,

        "model_training_completed": False,

        "test_evaluated": False,
    }

    save_json(
        manifest,
        OUTPUT_DIR / "walk_forward_manifest.json",
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nWALK-FORWARD FOLD SUMMARY")

    print("=" * 75)

    print(
        summary_frame[
            [
                "fold",
                "training_start",
                "training_end",
                "training_rows",
                "validation_start",
                "validation_end",
                "validation_rows",
                "purged_rows",
                "feature_count",
            ]
        ].to_string(index=False)
    )

    print("\nFINAL SUMMARY")

    print("=" * 75)

    print(
        f"Walk-forward folds: {N_FOLDS}"
    )

    print(
        "Unique validation sessions: "
        f"{len(validation_history)}"
    )

    print(
        "Total validation observations: "
        f"{manifest['total_validation_rows']:,}"
    )

    print(
        "Independent fold preprocessing: PASSED"
    )

    print(
        "Original datasets: UNCHANGED"
    )

    print(
        "Held-out test dataset: NOT ACCESSED"
    )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )

    print(
        "\nWALK-FORWARD FRAMEWORK: PASSED"
    )


if __name__ == "__main__":
    main()