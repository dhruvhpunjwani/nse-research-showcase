from __future__ import annotations

import argparse
import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.source_quality import load_quality_checked_market_data

from src.trading_calendar import is_trading_session


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "global_datafeeds"
)

UNIVERSE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "universe"
)

MARKET_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consolidated"
    / "daily_market_data.parquet"
)

EQUITY_MAPPING_PATH = (
    UNIVERSE_DIR
    / "configured_equity_mapping.csv"
)

INDEX_MAPPING_PATH = (
    UNIVERSE_DIR
    / "required_index_mapping.csv"
)

OUTPUT_DIR = (
    UNIVERSE_DIR
    / "source_reconciliation"
)

PRICE_NAMES = [
    "open",
    "high",
    "low",
    "close",
]

PRICE_MATCH_TOLERANCE_BPS = 5.0

SCALE_DISPERSION_TOLERANCE_BPS = 10.0


# ============================================================
# Utilities
# ============================================================

def heading(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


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


def save_csv(frame, path):

    temporary_path = path.with_suffix(".tmp.csv")

    frame.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)


def save_json(data, path):

    temporary_path = path.with_suffix(".tmp.json")

    temporary_path.write_text(
        json.dumps(
            data,
            indent=4,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


# ============================================================
# Configured symbol mappings
# ============================================================

def load_configured_mapping():

    equities = pd.read_csv(
        EQUITY_MAPPING_PATH
    )

    equities = equities[
        equities["universe"].eq("research")
    ].copy()

    require(
        not equities.empty,
        "Research mapping is empty.",
    )

    require(
        equities["mapping_status"].eq(
            "unique_equity_candidate"
        ).all(),
        "Unresolved research equity mapping.",
    )

    indices = pd.read_csv(
        INDEX_MAPPING_PATH
    )

    require(
        not indices.empty,
        "Required index mapping is empty.",
    )

    require(
        indices["mapping_status"].eq(
            "unique_index_candidate"
        ).all(),
        "Unresolved required index mapping.",
    )

    equities["instrument_group"] = "security"

    indices["instrument_group"] = "index"

    columns = [
        "canonical_symbol",
        "provider_symbol",
        "instrument_group",
    ]

    mapping = pd.concat(
        [
            equities[columns],
            indices[columns],
        ],
        ignore_index=True,
    )

    require(
        not mapping.isna().any().any(),
        "Missing configured symbol mappings.",
    )

    require(
        not mapping["canonical_symbol"]
        .duplicated().any(),
        "Duplicate canonical symbols.",
    )

    require(
        not mapping.duplicated(
            ["provider_symbol", "instrument_group"]
        ).any(),
        "Duplicate provider symbol mappings.",
    )

    print(
        "Configured research equities: "
        f"{len(equities)}"
    )

    print(f"Configured indices: {len(indices)}")
    print("Configured mapping integrity: PASSED")

    return mapping


# ============================================================
# Global Datafeeds source discovery
# ============================================================

def locate_source_files(trading_date):

    date_suffix = pd.Timestamp(
        trading_date
    ).strftime("%d%m%Y")

    expected_names = [
        f"GFDLCM_STOCK_{date_suffix}.csv",
        f"GFDLCM_INDICES_{date_suffix}.csv",
    ]

    sources = []

    for filename in expected_names:

        matches = sorted(
            RAW_DIR.rglob(filename)
        )

        require(
            bool(matches),
            f"Missing Global Datafeeds source: {filename}",
        )

        hashes = {
            file_sha256(path)
            for path in matches
        }

        require(
            len(hashes) == 1,
            f"Conflicting copies of source: {filename}",
        )

        sources.append(matches[0])

    return sources


# ============================================================
# Intraday source loading
# ============================================================

def load_intraday_sources(
    sources,
    mapping,
    trading_date,
):

    observations = []

    for path in sources:

        print(f"\nLoading: {path.name}")

        frame = load_quality_checked_market_data(path)

        frame["trading_date"] = pd.to_datetime(
            frame["trading_date"]
        ).dt.strftime("%Y-%m-%d")

        frame = frame[
            frame["trading_date"].eq(trading_date)
        ].copy()

        require(
            not frame.empty,
            f"No observations for {trading_date}.",
        )

        frame = frame.merge(
            mapping,
            left_on=[
                "ticker",
                "instrument_group",
            ],
            right_on=[
                "provider_symbol",
                "instrument_group",
            ],
            how="inner",
            validate="many_to_one",
        )

        frame["source_file"] = path.name

        observations.append(frame)

        print(
            "Selected observations: "
            f"{len(frame):,}"
        )

        print(
            "Selected instruments: "
            f"{frame['canonical_symbol'].nunique()}"
        )

    intraday = pd.concat(
        observations,
        ignore_index=True,
    )

    require(
        not intraday.empty,
        "No mapped intraday observations found.",
    )

    require(
        not intraday.duplicated(
            [
                "canonical_symbol",
                "timestamp",
            ]
        ).any(),
        "Duplicate mapped intraday observations.",
    )

    require(
        set(intraday["canonical_symbol"])
        == set(mapping["canonical_symbol"]),
        "Incomplete configured instrument coverage.",
    )

    price_values = intraday[
        PRICE_NAMES
    ].to_numpy(dtype=float)

    require(
        np.isfinite(price_values).all(),
        "Non-finite intraday prices.",
    )

    require(
        np.isfinite(
            intraday["volume"].to_numpy(dtype=float)
        ).all(),
        "Non-finite intraday volume.",
    )

    print("\nMapped intraday uniqueness: PASSED")
    print("Mapped instrument coverage: PASSED")
    print("Mapped numeric integrity: PASSED")

    return intraday


# ============================================================
# Daily candle aggregation
# ============================================================

def aggregate_daily_candles(intraday):

    ordered = intraday.sort_values(
        [
            "canonical_symbol",
            "trading_date",
            "timestamp",
        ]
    ).copy()

    daily = (
        ordered.groupby(
            [
                "canonical_symbol",
                "provider_symbol",
                "instrument_group",
                "trading_date",
            ],
            as_index=False,
        )
        .agg(
            provider_open=("open", "first"),
            provider_high=("high", "max"),
            provider_low=("low", "min"),
            provider_close=("close", "last"),
            provider_volume_sum=("volume", "sum"),
            provider_volume_first=("volume", "first"),
            provider_volume_last=("volume", "last"),
            intraday_records=("timestamp", "size"),
            first_timestamp=("timestamp", "first"),
            last_timestamp=("timestamp", "last"),
        )
    )

    require(
        not daily.duplicated(
            [
                "canonical_symbol",
                "trading_date",
            ]
        ).any(),
        "Duplicate aggregated daily candles.",
    )

    require(
        (
            daily["provider_high"]
            >= daily[
                [
                    "provider_open",
                    "provider_close",
                    "provider_low",
                ]
            ].max(axis=1)
        ).all(),
        "Invalid aggregated daily high.",
    )

    require(
        (
            daily["provider_low"]
            <= daily[
                [
                    "provider_open",
                    "provider_close",
                    "provider_high",
                ]
            ].min(axis=1)
        ).all(),
        "Invalid aggregated daily low.",
    )

    return daily


# ============================================================
# Existing daily market reference
# ============================================================

def load_reference_market_data(
    trading_date,
    mapping,
):

    market = pd.read_parquet(
        MARKET_DATA_PATH
    )

    required_columns = [
        "ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in market.columns
    ]

    require(
        not missing_columns,
        f"Missing market columns: {missing_columns}",
    )

    market["trading_date"] = pd.to_datetime(
        market["trading_date"]
    ).dt.strftime("%Y-%m-%d")

    reference = market[
        market["trading_date"].eq(trading_date)
        & market["ticker"].isin(
            mapping["canonical_symbol"]
        )
    ].copy()

    require(
        not reference.duplicated(
            ["ticker", "trading_date"]
        ).any(),
        "Duplicate reference market observations.",
    )

    require(
        set(reference["ticker"])
        == set(mapping["canonical_symbol"]),
        "Incomplete reference market coverage.",
    )

    optional_columns = [
        column
        for column in ["source", "price_basis"]
        if column in reference.columns
    ]

    reference = reference[
        required_columns + optional_columns
    ]

    reference = reference.rename(
        columns={
            "ticker": "canonical_symbol",
            **{
                column: f"reference_{column}"
                for column in (
                    PRICE_NAMES
                    + ["volume"]
                    + optional_columns
                )
            },
        }
    )

    reference_prices = reference[
        [
            f"reference_{target}"
            for target in PRICE_NAMES
        ]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(reference_prices).all()
        and (reference_prices > 0).all(),
        "Invalid reference OHLC prices.",
    )

    print(
        f"Reference instruments: {len(reference)}"
    )

    print("Reference market coverage: PASSED")
    print("Reference price integrity: PASSED")

    return reference


# ============================================================
# Cross-source price comparison
# ============================================================

def compare_sources(daily, reference):

    compared = daily.merge(
        reference,
        on=[
            "canonical_symbol",
            "trading_date",
        ],
        how="inner",
        validate="one_to_one",
    )

    require(
        len(compared) == len(daily) == len(reference),
        "Cross-source reconciliation lost records.",
    )

    ratio_columns = []

    difference_columns = []

    for target in PRICE_NAMES:

        provider = compared[
            f"provider_{target}"
        ]

        reference_price = compared[
            f"reference_{target}"
        ]

        ratio_column = f"{target}_price_ratio"

        difference_column = (
            f"{target}_difference_bps"
        )

        compared[ratio_column] = (
            provider / reference_price
        )

        compared[difference_column] = (
            (
                compared[ratio_column] - 1.0
            ) * 10000.0
        )

        ratio_columns.append(ratio_column)

        difference_columns.append(
            difference_column
        )

    compared["maximum_price_difference_bps"] = (
        compared[difference_columns]
        .abs()
        .max(axis=1)
    )

    compared["median_price_ratio"] = (
        compared[ratio_columns]
        .median(axis=1)
    )

    compared["ratio_dispersion_bps"] = (
        (
            compared[ratio_columns].max(axis=1)
            - compared[ratio_columns].min(axis=1)
        )
        / compared["median_price_ratio"]
        * 10000.0
    )

    compared["price_correspondence"] = np.select(
        [
            compared[
                "maximum_price_difference_bps"
            ].le(PRICE_MATCH_TOLERANCE_BPS),

            compared[
                "ratio_dispersion_bps"
            ].le(SCALE_DISPERSION_TOLERANCE_BPS),
        ],
        [
            "within_price_tolerance",
            "possible_consistent_scale_difference",
        ],
        default="price_difference_requires_review",
    )

    is_security = compared[
        "instrument_group"
    ].eq("security")

    reference_volume_valid = (
        compared["reference_volume"].notna()
        & np.isfinite(compared["reference_volume"])
        & compared["reference_volume"].gt(0)
    )

    compared["volume_sum_ratio"] = np.nan

    valid_volume = (
        is_security
        & reference_volume_valid
    )

    compared.loc[
        valid_volume,
        "volume_sum_ratio",
    ] = (
        compared.loc[
            valid_volume,
            "provider_volume_sum",
        ]
        / compared.loc[
            valid_volume,
            "reference_volume",
        ]
    )

    # --------------------------------------------------------
    # No automatic approval
    # --------------------------------------------------------

    compared["volume_semantics_verified"] = False

    compared["session_completeness_verified"] = False

    compared["price_basis_verified"] = False

    compared["instrument_identity_verified"] = False

    compared["production_ingestion_approved"] = False

    print("Cross-source ticker alignment: PASSED")
    print("Cross-source session alignment: PASSED")
    print("Price difference calculation: PASSED")

    return compared


# ============================================================
# Self-tests
# ============================================================

def run_self_tests():

    timestamps = pd.to_datetime(
        [
            "2026-12-11 09:15:00",
            "2026-12-11 09:16:00",
            "2026-12-11 09:17:00",
        ]
    ).tz_localize("Asia/Kolkata")

    synthetic = pd.DataFrame(
        {
            "canonical_symbol": ["TEST"] * 3,
            "provider_symbol": ["TEST.NSE"] * 3,
            "instrument_group": ["security"] * 3,
            "trading_date": ["2026-12-11"] * 3,
            "timestamp": timestamps,
            "open": [100.0, 101.0, 103.0],
            "high": [102.0, 104.0, 105.0],
            "low": [99.0, 100.0, 102.0],
            "close": [101.0, 103.0, 104.0],
            "volume": [10, 20, 30],
        }
    )

    daily = aggregate_daily_candles(
        synthetic.sample(
            frac=1,
            random_state=42,
        )
    )

    row = daily.iloc[0]

    require(
        row["provider_open"] == 100.0,
        "First-open aggregation failed.",
    )

    require(
        row["provider_high"] == 105.0,
        "Maximum-high aggregation failed.",
    )

    require(
        row["provider_low"] == 99.0,
        "Minimum-low aggregation failed.",
    )

    require(
        row["provider_close"] == 104.0,
        "Last-close aggregation failed.",
    )

    require(
        row["provider_volume_sum"] == 60,
        "Volume sum aggregation failed.",
    )

    reference = pd.DataFrame(
        {
            "canonical_symbol": ["TEST"],
            "trading_date": ["2026-12-11"],
            "reference_open": [100.0],
            "reference_high": [105.0],
            "reference_low": [99.0],
            "reference_close": [104.0],
            "reference_volume": [60],
        }
    )

    compared = compare_sources(
        daily,
        reference,
    )

    require(
        compared["price_correspondence"].iloc[0]
        == "within_price_tolerance",
        "Matching price detection failed.",
    )

    scaled_reference = reference.copy()

    for target in PRICE_NAMES:

        scaled_reference[
            f"reference_{target}"
        ] *= 0.5

    scaled = compare_sources(
        daily,
        scaled_reference,
    )

    require(
        scaled["price_correspondence"].iloc[0]
        == "possible_consistent_scale_difference",
        "Scale difference detection failed.",
    )

    require(
        not scaled[
            "production_ingestion_approved"
        ].any(),
        "Unverified data incorrectly approved.",
    )

    print("Chronological OHLC aggregation: PASSED")
    print("Volume sum calculation: PASSED")
    print("Matching price detection: PASSED")
    print("Scale difference detection: PASSED")
    print("Automatic ingestion protection: PASSED")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare Global Datafeeds intraday data "
            "against existing daily market observations."
        )
    )

    parser.add_argument(
        "--trading-date",
        required=True,
    )

    args = parser.parse_args()

    trading_date = pd.Timestamp(
        args.trading_date
    ).strftime("%Y-%m-%d")

    require(
        is_trading_session(
            pd.Timestamp(trading_date)
        ),
        "Requested date is not a trading session.",
    )

    heading("CROSS-SOURCE MARKET DATA RECONCILIATION")

    print(f"Trading session: {trading_date}")

    heading("AGGREGATION AND RECONCILIATION SELF-TESTS")

    run_self_tests()

    heading("CONFIGURED SYMBOL MAPPING")

    mapping = load_configured_mapping()

    sources = locate_source_files(
        trading_date
    )

    protected_paths = [
        MARKET_DATA_PATH,
        EQUITY_MAPPING_PATH,
        INDEX_MAPPING_PATH,
        *sources,
    ]

    original_hashes = {
        path: file_sha256(path)
        for path in protected_paths
    }

    heading("GLOBAL DATAFEEDS INTRADAY OBSERVATIONS")

    intraday = load_intraday_sources(
        sources,
        mapping,
        trading_date,
    )

    heading("DAILY CANDLE AGGREGATION")

    daily = aggregate_daily_candles(
        intraday
    )

    print(
        "Intraday observations: "
        f"{len(intraday):,}"
    )

    print(
        "Daily candles generated: "
        f"{len(daily)}"
    )

    print("Daily OHLC aggregation: PASSED")

    heading("EXISTING MARKET DATA REFERENCE")

    reference = load_reference_market_data(
        trading_date,
        mapping,
    )

    heading("CROSS-SOURCE MARKET COMPARISON")

    compared = compare_sources(
        daily,
        reference,
    )

    heading("CLOSING PRICE COMPARISON")

    print(
        compared[
            [
                "canonical_symbol",
                "provider_close",
                "reference_close",
                "close_difference_bps",
                "maximum_price_difference_bps",
                "price_correspondence",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    heading("INTRADAY COVERAGE COMPARISON")

    print(
        daily[
            [
                "canonical_symbol",
                "intraday_records",
                "first_timestamp",
                "last_timestamp",
            ]
        ].to_string(index=False)
    )

    heading("VOLUME COMPARISON")

    equities = compared[
        compared["instrument_group"].eq("security")
    ]

    print(
        equities[
            [
                "canonical_symbol",
                "provider_volume_sum",
                "provider_volume_last",
                "reference_volume",
                "volume_sum_ratio",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    heading("PRICE CORRESPONDENCE SUMMARY")

    status_counts = (
        compared["price_correspondence"]
        .value_counts()
    )

    print(status_counts.to_string())

    heading("SOURCE INTEGRITY")

    for path, original_hash in original_hashes.items():

        require(
            file_sha256(path) == original_hash,
            f"Source file modified: {path}",
        )

    print("Original Global Datafeeds files: UNCHANGED")
    print("Original market dataset: UNCHANGED")
    print("Original mapping files: UNCHANGED")

    heading("SAVING RECONCILIATION RESULTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    daily_path = (
        OUTPUT_DIR
        / f"daily_candidates_{trading_date}.csv"
    )

    comparison_path = (
        OUTPUT_DIR
        / f"source_comparison_{trading_date}.csv"
    )

    report_path = (
        OUTPUT_DIR
        / f"reconciliation_manifest_{trading_date}.json"
    )

    save_csv(
        daily,
        daily_path,
    )

    save_csv(
        compared,
        comparison_path,
    )

    report = {
        "generated_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "trading_date": trading_date,
        "configured_instruments": len(mapping),
        "intraday_observations": len(intraday),
        "daily_candles_generated": len(daily),
        "price_match_tolerance_bps": (
            PRICE_MATCH_TOLERANCE_BPS
        ),
        "scale_dispersion_tolerance_bps": (
            SCALE_DISPERSION_TOLERANCE_BPS
        ),
        "price_correspondence_counts": {
            str(key): int(value)
            for key, value in status_counts.items()
        },
        "session_completeness_verified": False,
        "volume_semantics_verified": False,
        "price_basis_verified": False,
        "instrument_identity_verified": False,
        "production_ingestion_approved": False,
        "expanded_universe_approved": False,
        "live_forecasting_enabled": False,
        "original_source_files_unchanged": True,
        "source_hashes": {
            str(path.relative_to(PROJECT_ROOT)): digest
            for path, digest in original_hashes.items()
        },
    }

    save_json(
        report,
        report_path,
    )

    print(f"{daily_path.name}: saved")
    print(f"{comparison_path.name}: saved")
    print(f"{report_path.name}: saved")

    heading("FINAL SUMMARY")

    print(f"Trading session: {trading_date}")

    print(
        "Instruments reconciled: "
        f"{len(compared)}"
    )

    print(
        "Intraday observations: "
        f"{len(intraday):,}"
    )

    print(
        "Daily candles generated: "
        f"{len(daily)}"
    )

    print("Intraday aggregation: PASSED")
    print("Cross-source alignment: PASSED")
    print("Original datasets: UNCHANGED")
    print("Session completeness: NOT VERIFIED")
    print("Volume semantics: NOT VERIFIED")
    print("Price basis compatibility: NOT VERIFIED")
    print("Production ingestion approval: NOT GRANTED")

    print(
        "\nCROSS-SOURCE RECONCILIATION: PASSED"
    )


if __name__ == "__main__":
    main()
    