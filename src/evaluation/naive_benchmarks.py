import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_DATA_DIR = (
    ROOT
    / "data"
    / "processed"
    / "model_data"
)

SPLIT_DIR = MODEL_DATA_DIR / "splits"

OUTPUT_DIR = MODEL_DATA_DIR / "benchmarks"

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

RETURN_TARGETS = [
    f"target_{name}_return"
    for name in PRICE_NAMES
]

PRICE_TARGETS = [
    f"target_{name}"
    for name in PRICE_NAMES
]

DIRECTION_LABELS = {
    0: "bearish",
    1: "sideways",
    2: "bullish",
}

BENCHMARK_NAMES = [
    "price_persistence",
    "market_median",
    "stock_median",
    "momentum_persistence",
]


# ============================================================
# UTILITIES
# ============================================================

def load_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def file_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def classify_direction(returns, threshold):

    returns = np.asarray(
        returns,
        dtype=float,
    )

    return np.where(
        returns < -threshold,
        0,
        np.where(
            returns > threshold,
            2,
            1,
        ),
    ).astype(int)


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_dataset(
    frame,
    name,
    threshold,
):

    required = [
        "ticker",
        "trading_date",
        "target_date",
        "close",
        "return_1d",
        "target_direction",
    ] + PRICE_TARGETS + RETURN_TARGETS

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: missing columns: {missing}"
        )

    if frame.empty:
        raise ValueError(
            f"{name}: empty dataset."
        )

    if frame.duplicated(
        ["ticker", "trading_date"]
    ).any():
        raise ValueError(
            f"{name}: duplicate records."
        )

    numeric_columns = (
        ["close"]
        + PRICE_TARGETS
        + RETURN_TARGETS
    )

    values = frame[
        numeric_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name}: invalid numeric targets."
        )

    if (
        frame[["close"] + PRICE_TARGETS] <= 0
    ).any().any():
        raise ValueError(
            f"{name}: invalid prices."
        )

    if not (
        pd.to_datetime(frame["target_date"])
        > pd.to_datetime(frame["trading_date"])
    ).all():
        raise ValueError(
            f"{name}: invalid target dates."
        )

    # Verify return targets against actual prices

    close = frame[
        "close"
    ].to_numpy(dtype=float)

    for price_name in PRICE_NAMES:

        actual = frame[
            f"target_{price_name}"
        ].to_numpy(dtype=float)

        expected_return = (
            actual / close
        ) - 1

        np.testing.assert_allclose(
            frame[
                f"target_{price_name}_return"
            ].to_numpy(dtype=float),
            expected_return,
            rtol=1e-7,
            atol=1e-9,
        )

    # Verify direction labels

    expected_direction = classify_direction(
        frame["target_close_return"],
        threshold,
    )

    np.testing.assert_array_equal(
        frame[
            "target_direction"
        ].to_numpy(dtype=int),
        expected_direction,
    )

    print(f"{name} dataset validation: PASSED")


# ============================================================
# BUILD PRICE BENCHMARKS
# ============================================================

def generate_benchmarks(
    train,
    validation,
):

    rows = len(validation)

    predictions = {}

    # --------------------------------------------------------
    # 1. Price persistence
    # --------------------------------------------------------

    predictions["price_persistence"] = np.zeros(
        (rows, len(PRICE_NAMES)),
        dtype=float,
    )

    # --------------------------------------------------------
    # 2. Historical market median
    #
    # Pooled median for the pilot universe.
    # Calculated exclusively from training labels.
    # --------------------------------------------------------

    market_medians = train[
        RETURN_TARGETS
    ].median()

    predictions["market_median"] = np.tile(
        market_medians.to_numpy(dtype=float),
        (rows, 1),
    )

    # --------------------------------------------------------
    # 3. Historical stock median
    # --------------------------------------------------------

    stock_medians = train.groupby(
        "ticker"
    )[RETURN_TARGETS].median()

    mapped = stock_medians.reindex(
        validation["ticker"].tolist()
    )

    # Unseen stocks fall back to market-wide medians

    mapped = mapped.fillna(market_medians)

    predictions["stock_median"] = (
        mapped.to_numpy(dtype=float)
    )

    # --------------------------------------------------------
    # 4. Momentum persistence
    #
    # Repeat the latest observed one-day return.
    # Use the implied price for all four OHLC estimates.
    # --------------------------------------------------------

    latest_return = pd.to_numeric(
        validation["return_1d"],
        errors="raise",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0)

    momentum = latest_return.to_numpy(
        dtype=float
    )

    predictions["momentum_persistence"] = (
        np.repeat(
            momentum[:, None],
            len(PRICE_NAMES),
            axis=1,
        )
    )

    return (
        predictions,
        market_medians,
        stock_medians,
    )


# ============================================================
# VERIFY PREDICTIONS
# ============================================================

def validate_predictions(
    returns,
    close,
    name,
):

    if returns.shape != (
        len(close),
        len(PRICE_NAMES),
    ):
        raise ValueError(
            f"{name}: invalid prediction shape."
        )

    if not np.isfinite(returns).all():
        raise ValueError(
            f"{name}: non-finite predictions."
        )

    prices = close[:, None] * (
        1 + returns
    )

    if (prices <= 0).any():
        raise ValueError(
            f"{name}: non-positive predicted prices."
        )

    predicted_open = prices[:, 0]
    predicted_high = prices[:, 1]
    predicted_low = prices[:, 2]
    predicted_close = prices[:, 3]

    tolerance = 1e-8

    if (
        predicted_high + tolerance
        < np.maximum(
            predicted_open,
            predicted_close,
        )
    ).any():
        raise ValueError(
            f"{name}: predicted high is invalid."
        )

    if (
        predicted_low - tolerance
        > np.minimum(
            predicted_open,
            predicted_close,
        )
    ).any():
        raise ValueError(
            f"{name}: predicted low is invalid."
        )

    if (
        predicted_high + tolerance
        < predicted_low
    ).any():
        raise ValueError(
            f"{name}: invalid high-low range."
        )

    return prices


# ============================================================
# REGRESSION METRICS
# ============================================================

def regression_metrics(
    actual_price,
    predicted_price,
    actual_return,
    predicted_return,
):

    price_error = (
        predicted_price - actual_price
    )

    return_error = (
        predicted_return - actual_return
    )

    return {
        "records": len(actual_price),

        "price_mae": float(
            np.mean(np.abs(price_error))
        ),

        "price_rmse": float(
            np.sqrt(
                np.mean(price_error ** 2)
            )
        ),

        "price_mape_pct": float(
            np.mean(
                np.abs(
                    price_error / actual_price
                )
            ) * 100
        ),

        "return_mae_bps": float(
            np.mean(
                np.abs(return_error)
            ) * 10000
        ),

        "return_rmse_bps": float(
            np.sqrt(
                np.mean(return_error ** 2)
            ) * 10000
        ),

        "return_bias_bps": float(
            np.mean(return_error) * 10000
        ),
    }


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    actual,
    predicted,
):

    actual = np.asarray(
        actual,
        dtype=int,
    )

    predicted = np.asarray(
        predicted,
        dtype=int,
    )

    recalls = []
    f1_scores = []

    result = {
        "records": len(actual),

        "accuracy_pct": float(
            np.mean(actual == predicted) * 100
        ),
    }

    for label, name in DIRECTION_LABELS.items():

        tp = int(
            np.sum(
                (actual == label)
                & (predicted == label)
            )
        )

        fp = int(
            np.sum(
                (actual != label)
                & (predicted == label)
            )
        )

        fn = int(
            np.sum(
                (actual == label)
                & (predicted != label)
            )
        )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        if tp + fn > 0:
            recalls.append(recall)

        f1_scores.append(f1)

        result[
            f"{name}_precision"
        ] = float(precision)

        result[
            f"{name}_recall"
        ] = float(recall)

        result[
            f"{name}_f1"
        ] = float(f1)

        result[
            f"{name}_support"
        ] = tp + fn

    result["balanced_accuracy_pct"] = float(
        np.mean(recalls) * 100
    )

    result["macro_f1"] = float(
        np.mean(f1_scores)
    )

    return result


# ============================================================
# EVALUATE BENCHMARKS
# ============================================================

def evaluate_benchmarks(
    train,
    validation,
    predictions,
    threshold,
):

    close = validation[
        "close"
    ].to_numpy(dtype=float)

    actual_prices = validation[
        PRICE_TARGETS
    ].to_numpy(dtype=float)

    actual_returns = validation[
        RETURN_TARGETS
    ].to_numpy(dtype=float)

    actual_direction = validation[
        "target_direction"
    ].to_numpy(dtype=int)

    tickers = validation[
        "ticker"
    ].to_numpy()

    regression_results = []

    ticker_results = []

    direction_results = []

    prediction_frames = []

    # --------------------------------------------------------
    # Price and direction benchmarks
    # --------------------------------------------------------

    for name, predicted_returns in (
        predictions.items()
    ):

        predicted_prices = validate_predictions(
            predicted_returns,
            close,
            name,
        )

        predicted_direction = classify_direction(
            predicted_returns[:, 3],
            threshold,
        )

        # Aggregate price performance

        for index, price_name in enumerate(
            PRICE_NAMES
        ):

            metrics = regression_metrics(
                actual_prices[:, index],
                predicted_prices[:, index],
                actual_returns[:, index],
                predicted_returns[:, index],
            )

            regression_results.append({
                "benchmark": name,
                "target": price_name,
                **metrics,
            })

            # Per-stock price performance

            for ticker in sorted(
                set(tickers)
            ):

                mask = tickers == ticker

                stock_metrics = regression_metrics(
                    actual_prices[mask, index],
                    predicted_prices[mask, index],
                    actual_returns[mask, index],
                    predicted_returns[mask, index],
                )

                ticker_results.append({
                    "benchmark": name,
                    "ticker": ticker,
                    "target": price_name,
                    **stock_metrics,
                })

        # Direction performance

        direction_results.append({
            "benchmark": name,
            **classification_metrics(
                actual_direction,
                predicted_direction,
            ),
        })

        # Preserve record-level results

        output = validation[
            [
                "ticker",
                "trading_date",
                "target_date",
                "close",
            ]
            + PRICE_TARGETS
            + RETURN_TARGETS
            + ["target_direction"]
        ].copy()

        output["benchmark"] = name

        for index, price_name in enumerate(
            PRICE_NAMES
        ):

            output[
                f"predicted_{price_name}"
            ] = predicted_prices[:, index]

            output[
                f"predicted_{price_name}_return"
            ] = predicted_returns[:, index]

        output[
            "predicted_direction"
        ] = predicted_direction

        prediction_frames.append(output)

        print(
            f"{name}: OHLC and direction "
            "evaluation PASSED"
        )

    # --------------------------------------------------------
    # Majority-class direction-only benchmark
    # --------------------------------------------------------

    class_counts = np.bincount(
        train[
            "target_direction"
        ].to_numpy(dtype=int),
        minlength=3,
    )

    majority_class = int(
        np.argmax(class_counts)
    )

    majority_predictions = np.full(
        len(validation),
        majority_class,
        dtype=int,
    )

    direction_results.append({
        "benchmark": "majority_direction",
        **classification_metrics(
            actual_direction,
            majority_predictions,
        ),
    })

    direction_predictions = validation[
        [
            "ticker",
            "trading_date",
            "target_date",
            "target_direction",
        ]
    ].copy()

    direction_predictions[
        "predicted_direction"
    ] = majority_predictions

    print(
        "majority_direction: evaluation PASSED"
    )

    return {
        "regression": pd.DataFrame(
            regression_results
        ),

        "by_ticker": pd.DataFrame(
            ticker_results
        ),

        "direction": pd.DataFrame(
            direction_results
        ),

        "predictions": pd.concat(
            prediction_frames,
            ignore_index=True,
        ),

        "majority_predictions": (
            direction_predictions
        ),

        "majority_class": majority_class,

        "training_class_counts": {
            DIRECTION_LABELS[index]: int(count)
            for index, count in enumerate(
                class_counts
            )
        },
    }


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_results(
    results,
    manifest,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_outputs = {
        "validation_regression_metrics.csv": (
            results["regression"]
        ),

        "validation_metrics_by_ticker.csv": (
            results["by_ticker"]
        ),

        "validation_direction_metrics.csv": (
            results["direction"]
        ),
    }

    for filename, frame in csv_outputs.items():

        path = OUTPUT_DIR / filename

        frame.to_csv(
            path,
            index=False,
        )

        restored = pd.read_csv(path)

        assert len(restored) == len(frame)

        print(f"{filename}: saved and verified")

    parquet_outputs = {
        "validation_predictions.parquet": (
            results["predictions"]
        ),

        "majority_direction_predictions.parquet": (
            results["majority_predictions"]
        ),
    }

    for filename, frame in parquet_outputs.items():

        frame = frame.copy()

        for column in [
            "trading_date",
            "target_date",
        ]:

            frame[column] = pd.to_datetime(
                frame[column]
            ).astype("datetime64[ms]")

        path = OUTPUT_DIR / filename

        frame.to_parquet(
            path,
            index=False,
        )

        restored = pd.read_parquet(path)

        pd.testing.assert_frame_equal(
            frame,
            restored,
            check_exact=True,
        )

        print(f"{filename}: saved and verified")

    with open(
        OUTPUT_DIR / "benchmark_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            allow_nan=False,
        )

    print("benchmark_manifest.json: saved")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NAIVE PREDICTION BENCHMARKS")
    print("=" * 75)

    split_manifest = load_json(
        SPLIT_DIR / "split_manifest.json"
    )

    threshold = float(
        split_manifest["sideways_threshold"]
    )

    train_path = SPLIT_DIR / "train.parquet"

    validation_path = (
        SPLIT_DIR / "validation.parquet"
    )

    original_hashes = {
        "train.parquet": file_sha256(
            train_path
        ),

        "validation.parquet": file_sha256(
            validation_path
        ),
    }

    train = pd.read_parquet(train_path)

    validation = pd.read_parquet(
        validation_path
    )

    validate_dataset(
        train,
        "TRAIN",
        threshold,
    )

    validate_dataset(
        validation,
        "VALIDATION",
        threshold,
    )

    assert (
        pd.to_datetime(
            train["target_date"]
        ).max()

        < pd.to_datetime(
            validation["trading_date"]
        ).min()
    )

    print(
        "Chronological separation: PASSED"
    )

    print(
        f"Training records: {len(train):,}"
    )

    print(
        f"Validation records: {len(validation):,}"
    )

    print(
        f"Sideways threshold: "
        f"+/- {threshold * 100:.2f}%"
    )

    print("\nBUILDING BENCHMARKS")
    print("=" * 75)

    (
        predictions,
        market_medians,
        stock_medians,
    ) = generate_benchmarks(
        train,
        validation,
    )

    results = evaluate_benchmarks(
        train,
        validation,
        predictions,
        threshold,
    )

    # --------------------------------------------------------
    # Regression summary
    # --------------------------------------------------------

    print("\nREGRESSION METRICS -- VALIDATION")
    print("=" * 75)

    print(
        results["regression"][
            [
                "benchmark",
                "target",
                "price_mae",
                "price_mape_pct",
                "return_mae_bps",
                "return_rmse_bps",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Close prediction comparison
    # --------------------------------------------------------

    print("\nCLOSE PRICE BENCHMARK RANKING")
    print("=" * 75)

    close_results = results[
        "regression"
    ].loc[
        results["regression"]["target"]
        == "close"
    ].sort_values(
        "return_mae_bps"
    )

    print(
        close_results[
            [
                "benchmark",
                "price_mae",
                "price_mape_pct",
                "return_mae_bps",
                "return_rmse_bps",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Classification summary
    # --------------------------------------------------------

    print("\nDIRECTION CLASSIFICATION METRICS")
    print("=" * 75)

    direction_results = results[
        "direction"
    ].sort_values(
        "macro_f1",
        ascending=False,
    )

    print(
        direction_results[
            [
                "benchmark",
                "accuracy_pct",
                "balanced_accuracy_pct",
                "macro_f1",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nTRAINING DIRECTION DISTRIBUTION")
    print("=" * 75)

    for label, count in (
        results["training_class_counts"].items()
    ):

        print(
            f"{label}: {count:,} "
            f"({count / len(train) * 100:.2f}%)"
        )

    print(
        "Majority direction: "
        f"{DIRECTION_LABELS[results['majority_class']]}"
    )

    # --------------------------------------------------------
    # Record count validation
    # --------------------------------------------------------

    assert len(
        results["regression"]
    ) == len(BENCHMARK_NAMES) * len(PRICE_NAMES)

    assert len(
        results["predictions"]
    ) == len(validation) * len(BENCHMARK_NAMES)

    assert len(
        results["direction"]
    ) == len(BENCHMARK_NAMES) + 1

    expected_ticker_metrics = (
        len(BENCHMARK_NAMES)
        * len(PRICE_NAMES)
        * validation["ticker"].nunique()
    )

    assert len(
        results["by_ticker"]
    ) == expected_ticker_metrics

    print("\nBenchmark record counts: PASSED")

    # --------------------------------------------------------
    # Preserve source integrity
    # --------------------------------------------------------

    assert file_sha256(
        train_path
    ) == original_hashes["train.parquet"]

    assert file_sha256(
        validation_path
    ) == original_hashes["validation.parquet"]

    print("Source dataset integrity: PASSED")

    # --------------------------------------------------------
    # Benchmark manifest
    # --------------------------------------------------------

    manifest = {
        "version": 1,

        "benchmark_names": (
            BENCHMARK_NAMES
            + ["majority_direction"]
        ),

        "fitted_on": "training_only",

        "evaluated_on": "validation_only",

        "forecast_horizon_sessions": 1,

        "sideways_threshold": threshold,

        "training_rows": len(train),

        "validation_rows": len(validation),

        "training_start": str(
            pd.to_datetime(
                train["trading_date"]
            ).min().date()
        ),

        "training_end": str(
            pd.to_datetime(
                train["trading_date"]
            ).max().date()
        ),

        "validation_start": str(
            pd.to_datetime(
                validation["trading_date"]
            ).min().date()
        ),

        "validation_end": str(
            pd.to_datetime(
                validation["trading_date"]
            ).max().date()
        ),

        "market_median_returns": (
            market_medians.to_dict()
        ),

        "stock_median_returns": (
            stock_medians.to_dict(
                orient="index"
            )
        ),

        "majority_class": (
            results["majority_class"]
        ),

        "majority_class_label": (
            DIRECTION_LABELS[
                results["majority_class"]
            ]
        ),

        "training_direction_distribution": (
            results["training_class_counts"]
        ),

        "source_file_hashes": original_hashes,

        "close_ranking_metric": "return_mae_bps",

        "direction_ranking_metric": "macro_f1",

        "test_evaluated": False,
    }

    print("\nSAVING BENCHMARK RESULTS")
    print("=" * 75)

    save_results(
        results,
        manifest,
    )

    print("\nFINAL SUMMARY")
    print("=" * 75)

    print("Price benchmarks: 4")
    print("Direction benchmarks: 5")

    print(
        f"Validation sessions: "
        f"{validation['trading_date'].nunique()}"
    )

    print(
        f"Price prediction records: "
        f"{len(results['predictions']):,}"
    )

    print("Training-only benchmark fitting: PASSED")
    print("Held-out test dataset: NOT ACCESSED")
    print("Original datasets: UNCHANGED")

    print(f"Output directory: {OUTPUT_DIR}")

    print(
        "\nNAIVE PREDICTION BENCHMARKS: PASSED"
    )


if __name__ == "__main__":
    main()