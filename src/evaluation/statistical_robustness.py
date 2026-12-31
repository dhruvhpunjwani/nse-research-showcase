from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WALK_FORWARD_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_data"
    / "walk_forward"
)

SOURCE_DIR = (
    WALK_FORWARD_DIR / "ensemble_experiments"
)

OUTPUT_DIR = (
    WALK_FORWARD_DIR / "statistical_robustness"
)

REGRESSION_PATH = (
    SOURCE_DIR / "regression_predictions.parquet"
)

DIRECTION_PATH = (
    SOURCE_DIR / "direction_predictions.parquet"
)

MANIFEST_PATH = (
    SOURCE_DIR / "ensemble_manifest.json"
)

KEY_COLUMNS = [
    "fold",
    "trading_date",
    "ticker",
    "target_date",
]

PRICE_TARGETS = [
    "open",
    "high",
    "low",
    "close",
]

PROBABILITY_COLUMNS = [
    "probability_bearish",
    "probability_sideways",
    "probability_bullish",
]

PRICE_BENCHMARKS = {
    "open": "stock_median",
    "high": "volatility_scaled_range",
    "low": "stock_median",
    "close": "price_persistence",
}

REGRESSION_CANDIDATES = [
    "hybrid_regression_25",
    "hybrid_regression_50",
]

PROBABILITY_CANDIDATES = [
    "random_forest_probability_ensemble",
    "hybrid_probability_25",
    "hybrid_probability_50",
]

BOOTSTRAP_REPLICATIONS = 3000

BLOCK_LENGTHS = [5, 10, 20]

PRIMARY_BLOCK_LENGTH = 10

RANDOM_SEED = 42

NUMERICAL_TOLERANCE = 1e-10

EXPECTED_RECORDS = 5000

EXPECTED_DAYS = 500

STOCKS_PER_DAY = 10

EXPECTED_FOLDS = {1, 2, 3, 4, 5}


# ============================================================
# UTILITIES
# ============================================================

def heading(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def source_hashes():

    return {
        path.name: file_sha256(path)
        for path in [
            REGRESSION_PATH,
            DIRECTION_PATH,
            MANIFEST_PATH,
        ]
    }


def get_model(frame, model_name):

    output = (
        frame.loc[
            frame["model"] == model_name
        ]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    require(
        len(output) == EXPECTED_RECORDS,
        f"Incorrect record count: {model_name}",
    )

    require(
        not output.duplicated(
            KEY_COLUMNS
        ).any(),
        f"Duplicate observations: {model_name}",
    )

    return output


def validate_alignment(
    reference,
    candidate,
    columns,
):

    pd.testing.assert_frame_equal(
        reference[columns].reset_index(
            drop=True
        ),
        candidate[columns].reset_index(
            drop=True
        ),
        check_dtype=False,
        check_exact=True,
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_inputs():

    regression = pd.read_parquet(
        REGRESSION_PATH
    )

    direction = pd.read_parquet(
        DIRECTION_PATH
    )

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:

        manifest = json.load(handle)

    require(
        manifest["held_out_test_accessed"]
        is False,
        "Held-out test isolation not confirmed.",
    )

    require(
        len(regression) == 80000,
        "Unexpected source regression count.",
    )

    require(
        len(direction) == 170000,
        "Unexpected source direction count.",
    )

    reference = get_model(
        regression,
        "price_persistence",
    )

    require(
        set(reference["fold"]) == EXPECTED_FOLDS,
        "Unexpected fold coverage.",
    )

    require(
        reference["ticker"].nunique()
        == STOCKS_PER_DAY,
        "Unexpected stock universe.",
    )

    require(
        reference["trading_date"].nunique()
        == EXPECTED_DAYS,
        "Unexpected trading date count.",
    )

    daily_counts = reference.groupby(
        ["fold", "trading_date"],
        sort=False,
    ).size()

    require(
        len(daily_counts) == EXPECTED_DAYS,
        "Unexpected daily group count.",
    )

    require(
        (daily_counts == STOCKS_PER_DAY).all(),
        "Incomplete daily stock coverage.",
    )

    require(
        (
            daily_counts.groupby(level=0)
            .size()
            == 100
        ).all(),
        "Unexpected fold session count.",
    )

    require(
        (
            reference["target_date"]
            > reference["trading_date"]
        ).all(),
        "Invalid chronology.",
    )

    tickers = set(reference["ticker"])

    for _, group in reference.groupby(
        ["fold", "trading_date"],
        sort=False,
    ):

        require(
            set(group["ticker"]) == tickers,
            "Daily stock universe mismatch.",
        )

        require(
            group["target_date"].nunique() == 1,
            "Inconsistent next-session dates.",
        )

    direction_reference = get_model(
        direction,
        "training_class_prior",
    )

    validate_alignment(
        reference,
        direction_reference,
        KEY_COLUMNS + ["target_direction"],
    )

    for name in regression["model"].unique():

        candidate = get_model(
            regression,
            name,
        )

        validate_alignment(
            reference,
            candidate,
            KEY_COLUMNS
            + ["close", "target_direction"]
            + [
                f"target_{target}_return"
                for target in PRICE_TARGETS
            ],
        )

    for name in direction["model"].unique():

        candidate = get_model(
            direction,
            name,
        )

        validate_alignment(
            direction_reference,
            candidate,
            KEY_COLUMNS + ["target_direction"],
        )

    print("Regression source integrity: PASSED")
    print("Direction source integrity: PASSED")
    print("Cross-sectional alignment: PASSED")
    print("Chronological alignment: PASSED")
    print("Fold coverage: PASSED")
    print("Held-out test isolation: VERIFIED")

    return regression, direction, reference


# ============================================================
# MOVING-BLOCK BOOTSTRAP
# ============================================================

def build_bootstrap_weights(
    daily_folds,
    block_length,
):

    rng = np.random.default_rng(
        RANDOM_SEED + block_length
    )

    weights = np.zeros(
        (
            BOOTSTRAP_REPLICATIONS,
            len(daily_folds),
        ),
        dtype=np.int16,
    )

    for fold in sorted(EXPECTED_FOLDS):

        positions = np.flatnonzero(
            daily_folds == fold
        )

        sessions = len(positions)

        require(
            block_length <= sessions,
            "Bootstrap block exceeds fold size.",
        )

        blocks_needed = int(
            np.ceil(
                sessions / block_length
            )
        )

        for replication in range(
            BOOTSTRAP_REPLICATIONS
        ):

            starts = rng.integers(
                low=0,
                high=sessions - block_length + 1,
                size=blocks_needed,
            )

            sampled_positions = (
                starts[:, None]
                + np.arange(block_length)
            ).reshape(-1)[:sessions]

            counts = np.bincount(
                sampled_positions,
                minlength=sessions,
            )

            weights[
                replication,
                positions,
            ] = counts

    require(
        (
            weights.sum(axis=1)
            == EXPECTED_DAYS
        ).all(),
        "Incorrect bootstrap sample sizes.",
    )

    for fold in EXPECTED_FOLDS:

        mask = daily_folds == fold

        require(
            (
                weights[:, mask].sum(axis=1)
                == mask.sum()
            ).all(),
            "Bootstrap fold size mismatch.",
        )

    print(
        f"Block length {block_length}: "
        f"{BOOTSTRAP_REPLICATIONS:,} "
        "replications generated"
    )

    return weights


# ============================================================
# SCORING FUNCTIONS
# ============================================================

def probability_losses(frame, metric):

    probabilities = frame[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    actual = frame[
        "target_direction"
    ].to_numpy(dtype=int)

    require(
        np.isin(actual, [0, 1, 2]).all(),
        "Invalid class labels.",
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities.",
    )

    require(
        (
            (probabilities >= -1e-8)
            & (probabilities <= 1 + 1e-8)
        ).all(),
        "Invalid probability bounds.",
    )

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=0,
        ),
        "Probability sum validation failed.",
    )

    probabilities = np.clip(
        probabilities,
        0.0,
        1.0,
    )

    probabilities /= probabilities.sum(
        axis=1,
        keepdims=True,
    )

    if metric == "log_loss":

        return -np.log(
            np.clip(
                probabilities[
                    np.arange(len(actual)),
                    actual,
                ],
                1e-15,
                1.0,
            )
        )

    if metric == "multiclass_brier":

        one_hot = np.eye(3)[actual]

        return np.sum(
            (probabilities - one_hot) ** 2,
            axis=1,
        )

    raise ValueError(
        f"Unknown probability metric: {metric}"
    )


def confusion_contributions(frame):

    actual = frame[
        "target_direction"
    ].to_numpy(dtype=int)

    predicted = frame[
        "predicted_direction"
    ].to_numpy(dtype=int)

    require(
        np.isin(actual, [0, 1, 2]).all(),
        "Invalid actual classes.",
    )

    require(
        np.isin(predicted, [0, 1, 2]).all(),
        "Invalid predicted classes.",
    )

    confusion_indices = (
        actual * 3 + predicted
    )

    return np.eye(9)[confusion_indices]


def macro_f1_from_confusion(counts):

    counts = np.asarray(
        counts,
        dtype=float,
    )

    matrices = counts.reshape(
        counts.shape[:-1] + (3, 3)
    )

    true_positive = np.diagonal(
        matrices,
        axis1=-2,
        axis2=-1,
    )

    actual_support = matrices.sum(
        axis=-1
    )

    predicted_support = matrices.sum(
        axis=-2
    )

    denominator = (
        actual_support
        + predicted_support
    )

    f1 = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(true_positive),
        where=denominator > 0,
    )

    return f1.mean(axis=-1)


def score(values, metric):

    if metric == "macro_f1":

        return float(
            macro_f1_from_confusion(
                values.sum(axis=0)
            )
        )

    return float(
        values.mean()
    )


def improvement(
    benchmark_score,
    candidate_score,
    metric,
):

    if metric == "macro_f1":

        return (
            candidate_score
            - benchmark_score
        )

    return (
        benchmark_score
        - candidate_score
    )


# ============================================================
# BUILD PAIRED COMPARISONS
# ============================================================

def build_comparisons(
    regression,
    direction,
):

    comparisons = []

    for candidate_name in REGRESSION_CANDIDATES:

        candidate = get_model(
            regression,
            candidate_name,
        )

        for target in PRICE_TARGETS:

            benchmark_name = (
                PRICE_BENCHMARKS[target]
            )

            benchmark = get_model(
                regression,
                benchmark_name,
            )

            actual_column = (
                f"target_{target}_return"
            )

            predicted_column = (
                f"predicted_{target}_return"
            )

            validate_alignment(
                benchmark,
                candidate,
                KEY_COLUMNS + [actual_column],
            )

            actual = candidate[
                actual_column
            ].to_numpy(dtype=float)

            benchmark_loss = (
                10000 * np.abs(
                    benchmark[predicted_column]
                    .to_numpy(dtype=float)
                    - actual
                )
            )

            candidate_loss = (
                10000 * np.abs(
                    candidate[predicted_column]
                    .to_numpy(dtype=float)
                    - actual
                )
            )

            comparisons.append({
                "candidate": candidate_name,
                "benchmark": benchmark_name,
                "target": target,
                "metric": "return_mae_bps",
                "benchmark_values": benchmark_loss,
                "candidate_values": candidate_loss,
            })

    benchmark = get_model(
        direction,
        "training_class_prior",
    )

    for candidate_name in PROBABILITY_CANDIDATES:

        candidate = get_model(
            direction,
            candidate_name,
        )

        validate_alignment(
            benchmark,
            candidate,
            KEY_COLUMNS + ["target_direction"],
        )

        for metric in [
            "log_loss",
            "multiclass_brier",
        ]:

            comparisons.append({
                "candidate": candidate_name,
                "benchmark": "training_class_prior",
                "target": "direction",
                "metric": metric,
                "benchmark_values":
                    probability_losses(
                        benchmark,
                        metric,
                    ),
                "candidate_values":
                    probability_losses(
                        candidate,
                        metric,
                    ),
            })

    benchmark = get_model(
        direction,
        "momentum_persistence",
    )

    candidate = get_model(
        direction,
        "balanced_random_forest_classifier",
    )

    validate_alignment(
        benchmark,
        candidate,
        KEY_COLUMNS + ["target_direction"],
    )

    comparisons.append({
        "candidate":
            "balanced_random_forest_classifier",
        "benchmark": "momentum_persistence",
        "target": "direction",
        "metric": "macro_f1",
        "benchmark_values":
            confusion_contributions(benchmark),
        "candidate_values":
            confusion_contributions(candidate),
    })

    require(
        len(comparisons) == 15,
        "Unexpected comparison count.",
    )

    for comparison in comparisons:

        for column in [
            "benchmark_values",
            "candidate_values",
        ]:

            require(
                len(comparison[column])
                == EXPECTED_RECORDS,
                "Incorrect comparison length.",
            )

            require(
                np.isfinite(
                    comparison[column]
                ).all(),
                "Non-finite comparison values.",
            )

    print(
        f"Paired comparisons: "
        f"{len(comparisons)}"
    )

    return comparisons


# ============================================================
# BOOTSTRAP STATISTICS
# ============================================================

def calculate_bootstrap_improvements(
    comparison,
    weights,
):

    benchmark = comparison[
        "benchmark_values"
    ]

    candidate = comparison[
        "candidate_values"
    ]

    metric = comparison["metric"]

    if metric == "macro_f1":

        benchmark_daily = benchmark.reshape(
            EXPECTED_DAYS,
            STOCKS_PER_DAY,
            9,
        ).sum(axis=1)

        candidate_daily = candidate.reshape(
            EXPECTED_DAYS,
            STOCKS_PER_DAY,
            9,
        ).sum(axis=1)

        benchmark_bootstrap = (
            macro_f1_from_confusion(
                weights @ benchmark_daily
            )
        )

        candidate_bootstrap = (
            macro_f1_from_confusion(
                weights @ candidate_daily
            )
        )

        return (
            candidate_bootstrap
            - benchmark_bootstrap
        )

    daily_difference = (
        benchmark - candidate
    ).reshape(
        EXPECTED_DAYS,
        STOCKS_PER_DAY,
    ).mean(axis=1)

    return (
        weights @ daily_difference
    ) / EXPECTED_DAYS


def classify_interval(lower, upper):

    if lower > NUMERICAL_TOLERANCE:

        return "positive_interval"

    if upper < -NUMERICAL_TOLERANCE:

        return "negative_interval"

    return "inconclusive"


def run_bootstrap(
    comparisons,
    weights_by_length,
):

    results = []

    for comparison in comparisons:

        metric = comparison["metric"]

        baseline_score = score(
            comparison["benchmark_values"],
            metric,
        )

        candidate_score = score(
            comparison["candidate_values"],
            metric,
        )

        observed_improvement = improvement(
            baseline_score,
            candidate_score,
            metric,
        )

        relative_improvement = (
            100 * observed_improvement
            / baseline_score
            if abs(baseline_score)
            > NUMERICAL_TOLERANCE
            else np.nan
        )

        for block_length, weights in (
            weights_by_length.items()
        ):

            bootstrap_improvements = (
                calculate_bootstrap_improvements(
                    comparison,
                    weights,
                )
            )

            lower, upper = np.quantile(
                bootstrap_improvements,
                [0.025, 0.975],
            )

            positive_fraction = np.mean(
                bootstrap_improvements
                > NUMERICAL_TOLERANCE
            )

            results.append({
                "candidate":
                    comparison["candidate"],
                "benchmark":
                    comparison["benchmark"],
                "target":
                    comparison["target"],
                "metric": metric,
                "block_length": block_length,
                "replications":
                    BOOTSTRAP_REPLICATIONS,
                "benchmark_score":
                    baseline_score,
                "candidate_score":
                    candidate_score,
                "observed_improvement":
                    observed_improvement,
                "relative_improvement_pct":
                    relative_improvement,
                "ci_lower_95":
                    float(lower),
                "ci_upper_95":
                    float(upper),
                "bootstrap_positive_fraction":
                    float(positive_fraction),
                "interpretation":
                    classify_interval(
                        lower,
                        upper,
                    ),
            })

    output = pd.DataFrame(results)

    require(
        len(output) == 45,
        "Unexpected bootstrap result count.",
    )

    return output


# ============================================================
# FOLD AND STOCK STABILITY
# ============================================================

def calculate_stability(
    comparisons,
    reference,
    group_column,
):

    results = []

    groups = reference[
        group_column
    ].to_numpy()

    for comparison in comparisons:

        metric = comparison["metric"]

        for group in sorted(
            np.unique(groups)
        ):

            mask = groups == group

            baseline_score = score(
                comparison[
                    "benchmark_values"
                ][mask],
                metric,
            )

            candidate_score = score(
                comparison[
                    "candidate_values"
                ][mask],
                metric,
            )

            difference = improvement(
                baseline_score,
                candidate_score,
                metric,
            )

            results.append({
                "candidate":
                    comparison["candidate"],
                "benchmark":
                    comparison["benchmark"],
                "target":
                    comparison["target"],
                "metric": metric,
                group_column: group,
                "observations":
                    int(mask.sum()),
                "benchmark_score":
                    baseline_score,
                "candidate_score":
                    candidate_score,
                "improvement": difference,
                "beats_benchmark": bool(
                    difference
                    > NUMERICAL_TOLERANCE
                ),
            })

    return pd.DataFrame(results)


def summarize_stability(
    fold_stability,
    ticker_stability,
):

    group_columns = [
        "candidate",
        "benchmark",
        "target",
        "metric",
    ]

    fold_summary = (
        fold_stability.groupby(
            group_columns,
            as_index=False,
        )["beats_benchmark"]
        .sum()
        .rename(
            columns={
                "beats_benchmark":
                    "folds_won"
            }
        )
    )

    ticker_summary = (
        ticker_stability.groupby(
            group_columns,
            as_index=False,
        )["beats_benchmark"]
        .sum()
        .rename(
            columns={
                "beats_benchmark":
                    "stocks_won"
            }
        )
    )

    return fold_summary.merge(
        ticker_summary,
        on=group_columns,
        validate="one_to_one",
    )


# ============================================================
# RESULT PRESENTATION
# ============================================================

def print_results(
    bootstrap_results,
    stability_summary,
):

    primary = bootstrap_results.loc[
        bootstrap_results["block_length"]
        == PRIMARY_BLOCK_LENGTH
    ].copy()

    primary = primary.merge(
        stability_summary,
        on=[
            "candidate",
            "benchmark",
            "target",
            "metric",
        ],
        validate="one_to_one",
    )

    heading("PRICE PREDICTION ROBUSTNESS")

    print(
        primary.loc[
            primary["metric"]
            == "return_mae_bps",
            [
                "candidate",
                "target",
                "observed_improvement",
                "ci_lower_95",
                "ci_upper_95",
                "folds_won",
                "stocks_won",
                "interpretation",
            ],
        ]
        .round(6)
        .to_string(index=False)
    )

    heading("DIRECTION AND PROBABILITY ROBUSTNESS")

    print(
        primary.loc[
            primary["metric"]
            != "return_mae_bps",
            [
                "candidate",
                "metric",
                "observed_improvement",
                "ci_lower_95",
                "ci_upper_95",
                "folds_won",
                "stocks_won",
                "interpretation",
            ],
        ]
        .round(6)
        .to_string(index=False)
    )

    heading("BLOCK LENGTH SENSITIVITY")

    sensitivity = bootstrap_results.pivot(
        index=[
            "candidate",
            "target",
            "metric",
        ],
        columns="block_length",
        values="interpretation",
    )

    print(
        sensitivity.to_string()
    )

    print(
        "\nPositive improvement always "
        "favours the candidate."
    )

    print(
        "Intervals are exploratory and "
        "not adjusted for multiple comparisons."
    )

    return primary


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    heading("STATISTICAL ROBUSTNESS TESTING")

    original_hashes = source_hashes()

    regression, direction, reference = (
        load_inputs()
    )

    heading("BOOTSTRAP SAMPLING")

    daily_folds = (
        reference[
            ["fold", "trading_date"]
        ]
        .drop_duplicates()
        ["fold"]
        .to_numpy()
    )

    weights_by_length = {
        length: build_bootstrap_weights(
            daily_folds,
            length,
        )
        for length in BLOCK_LENGTHS
    }

    heading("BUILDING PAIRED COMPARISONS")

    comparisons = build_comparisons(
        regression,
        direction,
    )

    heading("RUNNING BOOTSTRAP ANALYSIS")

    bootstrap_results = run_bootstrap(
        comparisons,
        weights_by_length,
    )

    fold_stability = calculate_stability(
        comparisons,
        reference,
        "fold",
    )

    ticker_stability = calculate_stability(
        comparisons,
        reference,
        "ticker",
    )

    require(
        len(fold_stability) == 75,
        "Unexpected fold stability count.",
    )

    require(
        len(ticker_stability) == 150,
        "Unexpected stock stability count.",
    )

    stability_summary = summarize_stability(
        fold_stability,
        ticker_stability,
    )

    primary_results = print_results(
        bootstrap_results,
        stability_summary,
    )

    require(
        original_hashes == source_hashes(),
        "Original source files were modified.",
    )

    heading("SAVING ROBUSTNESS RESULTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "bootstrap_results.csv":
            bootstrap_results,
        "primary_results.csv":
            primary_results,
        "fold_stability.csv":
            fold_stability,
        "ticker_stability.csv":
            ticker_stability,
        "stability_summary.csv":
            stability_summary,
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

        print(f"{filename}: saved")

    manifest = {
        "experiment":
            "paired_moving_block_bootstrap",
        "evaluation_type":
            "exploratory_development_analysis",
        "source_hashes":
            original_hashes,
        "random_seed":
            RANDOM_SEED,
        "bootstrap_replications":
            BOOTSTRAP_REPLICATIONS,
        "block_lengths":
            BLOCK_LENGTHS,
        "primary_block_length":
            PRIMARY_BLOCK_LENGTH,
        "confidence_level":
            0.95,
        "numerical_tolerance":
            NUMERICAL_TOLERANCE,
        "walk_forward_folds":
            5,
        "validation_sessions":
            EXPECTED_DAYS,
        "stocks_per_session":
            STOCKS_PER_DAY,
        "paired_comparisons":
            len(comparisons),
        "bootstrap_result_records":
            len(bootstrap_results),
        "resampled_within_folds":
            True,
        "cross_sectional_dependence_preserved":
            True,
        "multiple_comparison_adjustment":
            False,
        "post_selection_analysis":
            True,
        "held_out_test_accessed":
            False,
        "production_model_selected":
            False,
    }

    with (
        OUTPUT_DIR / "robustness_manifest.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            manifest,
            handle,
            indent=4,
        )

    print("robustness_manifest.json: saved")

    heading("FINAL SUMMARY")

    print("Walk-forward folds: 5")
    print("Validation trading sessions: 500")
    print("Validation observations: 5,000")
    print("Paired comparisons: 15")
    print("Block length configurations: 3")
    print("Bootstrap replications per length: 3,000")
    print("Bootstrap result records: 45")
    print("Fold stability records: 75")
    print("Stock stability records: 150")

    print("Paired alignment: PASSED")
    print("Bootstrap sample validation: PASSED")
    print("Original datasets: UNCHANGED")
    print("Held-out test dataset: NOT ACCESSED")
    print("Production model selection: DEFERRED")

    print(
        f"Results saved to: {OUTPUT_DIR}"
    )

    print(
        "\nSTATISTICAL ROBUSTNESS TESTING: PASSED"
    )


if __name__ == "__main__":
    main()