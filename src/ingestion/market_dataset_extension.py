"""
Versioned market dataset extension.

Creates an independently verified operational market dataset
without modifying the original research dataset.

Production ingestion and live forecasting remain disabled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.trading_calendar import get_trading_sessions


BASE_DIR = Path("data/processed")

ORIGINAL_MARKET_PATH = (
    BASE_DIR
    / "consolidated"
    / "daily_market_data.parquet"
)

REFERENCE_DIR = BASE_DIR / "reference_validation"

OUTPUT_DIR = (
    BASE_DIR
    / "operational"
    / "market_versions"
)

PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
]

KEY_COLUMNS = [
    "ticker",
    "trading_date",
]

PRICE_TOLERANCE_BPS = 5.0
VOLUME_TOLERANCE = 0.01

SCHEMA_VERSION = 1


def heading(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    path = Path(path)

    require(
        path.is_file(),
        f"Required file does not exist: {path}",
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def normalize_dates(frame):
    result = frame.copy()

    result["trading_date"] = pd.to_datetime(
        result["trading_date"],
        errors="raise",
    ).dt.date

    require(
        result["trading_date"].notna().all(),
        "Missing trading dates detected.",
    )

    return result


def reference_paths(anchor_date, end_date):
    period = f"{anchor_date}_to_{end_date}"

    yahoo_dir = (
        REFERENCE_DIR
        / "yahoo_finance"
        / period
    )

    official_dir = (
        REFERENCE_DIR
        / "official_nse"
        / period
    )

    paths = {
        "original_market": ORIGINAL_MARKET_PATH,
        "yahoo_reference": (
            yahoo_dir
            / "downloaded_reference.parquet"
        ),
        "yahoo_manifest": (
            yahoo_dir
            / "reference_validation_manifest.json"
        ),
        "official_reference": (
            official_dir
            / "official_reference.parquet"
        ),
        "official_manifest": (
            official_dir
            / "official_validation_manifest.json"
        ),
        "candidate_data": (
            BASE_DIR
            / "universe"
            / "multi_session_reconciliation"
            / "all_daily_candidates.csv"
        ),
        "research_configuration": (
            Path("config") / "universe.json"
        ),
    }
    manifest = load_json(paths["official_manifest"])
    if manifest.get("volume_resolution_policy") is not None:
        paths["authority_evidence"] = official_dir / "authority_volume_resolutions.csv"
        paths["three_source_comparison"] = official_dir / "three_source_comparison.csv"
    prior = []
    if OUTPUT_DIR.exists():
        for directory in OUTPUT_DIR.iterdir():
            if not directory.is_dir():
                continue
            try:
                day = date.fromisoformat(directory.name)
            except ValueError:
                continue
            if anchor_date < day < end_date:
                prior.append((day, directory))
    if prior:
        _, directory = max(prior)
        paths["prior_market"] = directory / "daily_market_data.parquet"
        paths["prior_manifest"] = directory / "market_version_manifest.json"
    return paths


def calculate_source_hashes(paths):
    return {
        str(path.as_posix()): file_sha256(path)
        for path in paths.values()
    }


def verify_manifest_source_hashes(manifest):
    recorded = manifest.get("source_hashes", {})

    require(
        bool(recorded),
        "Manifest contains no source hashes.",
    )

    for filename, expected_hash in recorded.items():
        path = Path(filename.replace("\\", "/"))

        require(
            file_sha256(path) == expected_hash,
            f"Source provenance mismatch: {path}",
        )


def verify_manifest_link(manifest, path):
    recorded = {
        name.replace("\\", "/"): digest
        for name, digest in
        manifest.get("source_hashes", {}).items()
    }

    key = Path(path).as_posix()

    require(
        key in recorded,
        f"Required provenance link missing: {key}",
    )

    require(
        recorded[key] == file_sha256(path),
        f"Required provenance link changed: {key}",
    )


def validate_reference_manifests(
    paths,
    anchor_date,
    end_date,
):
    yahoo = load_json(paths["yahoo_manifest"])
    official = load_json(paths["official_manifest"])

    for manifest in [yahoo, official]:
        require(
            manifest["anchor_date"] == str(anchor_date),
            "Reference anchor date mismatch.",
        )

        require(
            manifest["end_date"] == str(end_date),
            "Reference end date mismatch.",
        )

        require(
            manifest["original_sources_unchanged"] is True,
            "Reference source preservation not confirmed.",
        )

        require(
            manifest["consolidated_dataset_updated"] is False,
            "Original dataset modification detected.",
        )

        require(
            manifest["production_ingestion_approved"] is False,
            "Unexpected production approval state.",
        )

        if manifest is official or "authority_evidence" not in paths:
            require(
                manifest["review_required_records"] == 0,
                "Reference validation contains unresolved records.",
            )

        require(
            manifest["reported_corporate_actions"] == 0,
            "Corporate action review required.",
        )

        verify_manifest_source_hashes(manifest)

        for key in [
            "original_market",
            "candidate_data",
            "research_configuration",
        ]:
            verify_manifest_link(
                manifest,
                paths[key],
            )

    require(
        yahoo["anchor_compatible"] is True,
        "Yahoo price-basis anchor is incompatible.",
    )

    if "authority_evidence" in paths:
        from src.ingestion.official_reference_validation import AUTHORITY_VOLUME_POLICY
        require(official.get("volume_resolution_policy") == AUTHORITY_VOLUME_POLICY,
                "Unknown volume resolution policy.")
        require(official["all_authority_checks_passed"] is True
                and official["new_session_authority_checks_passed"] ==
                    official["new_session_observations"],
                "Incomplete authority validation.")
        require(official["authority_volume_evidence_sha256"] ==
                file_sha256(paths["authority_evidence"]),
                "Authority evidence checksum failure.")
        require(official["three_source_comparison_sha256"] ==
                file_sha256(paths["three_source_comparison"]),
                "Raw comparison checksum failure.")
    else:
        require(yahoo["all_new_session_reference_checks_passed"] is True,
                "Yahoo reference checks did not pass.")
        require(official["all_three_source_checks_passed"] is True,
                "Three-source validation did not pass.")
        require(official["new_session_checks_passed"] ==
                official["new_session_observations"],
                "Incomplete official new-session validation.")

    require(
        yahoo["reference_parquet_sha256"]
        == file_sha256(paths["yahoo_reference"]),
        "Yahoo reference file integrity failure.",
    )

    require(
        official["official_reference_sha256"]
        == file_sha256(paths["official_reference"]),
        "Official reference file integrity failure.",
    )

    verify_manifest_link(
        official,
        paths["yahoo_manifest"],
    )

    verify_manifest_link(
        official,
        paths["yahoo_reference"],
    )

    print("Yahoo reference manifest: VERIFIED")
    print("Official reference manifest: VERIFIED")
    print("Three-source provenance: VERIFIED")
    print("Reference Parquet integrity: PASSED")

    return yahoo, official


def verify_authority_resolutions(paths, yahoo, official, sessions, anchor_date,
                                 yahoo_manifest, official_manifest):
    """Independently reconstruct the narrowly scoped authority decision."""
    if "authority_evidence" not in paths:
        return {}
    from src.ingestion import official_reference_validation as authority

    candidates = authority.load_daily_candidates(
        [str(day) for day in sessions], authority.load_universe()
    )
    compared = authority.build_authority_comparison(
        candidates, authority.normalize_dates(official),
        authority.normalize_dates(yahoo), str(anchor_date), yahoo_manifest,
    )
    new = compared.loc[compared["trading_date"].gt(str(anchor_date))]
    expected = {
        "three_source_observations": len(compared),
        "three_source_checks_passed": int(compared["three_source_checks_passed"].sum()),
        "all_three_source_checks_passed": bool(compared["three_source_checks_passed"].all()),
        "new_session_checks_passed": int(new["three_source_checks_passed"].sum()),
        "authority_checks_passed": int(compared["authority_checks_passed"].sum()),
        "all_authority_checks_passed": bool(compared["authority_checks_passed"].all()),
        "new_session_authority_checks_passed": int(new["authority_checks_passed"].sum()),
        "authority_volume_resolution_records": int(compared["authority_volume_resolved"].sum()),
        "review_required_records": int((~compared["authority_checks_passed"]).sum()),
        "reported_corporate_actions": int(compared["reported_corporate_action"].sum()),
    }
    for key, value in expected.items():
        require(official_manifest[key] == value, f"Authority manifest mismatch: {key}")
    require(expected["all_authority_checks_passed"] and
            expected["reported_corporate_actions"] == 0,
            "Unresolved authority checks.")

    evidence = authority.authority_evidence(compared)
    saved = pd.read_csv(paths["authority_evidence"])
    require(list(saved.columns) == list(evidence.columns),
            "Authority evidence schema mismatch.")
    for column in evidence.columns:
        if column in ["provider_volume_sum", "yahoo_volume", "reference_volume"]:
            require(pd.to_numeric(saved[column], errors="raise").tolist() ==
                    evidence[column].tolist(), f"Authority evidence mismatch: {column}")
        else:
            require(saved[column].astype(str).tolist() == evidence[column].astype(str).tolist(),
                    f"Authority evidence mismatch: {column}")
    result = {}
    for row in evidence.itertuples(index=False):
        key = (row.canonical_symbol, date.fromisoformat(row.trading_date))
        require(key not in result and key[1] > anchor_date, "Invalid resolution identity.")
        require(row.provider_volume_sum == row.reference_volume > 0,
                "Official and provider volume do not agree exactly.")
        result[key] = (int(row.yahoo_volume), int(row.reference_volume))
    print(f"Independently reconstructed authority volume resolutions: {len(result)}")
    return result


def verify_prior_market_prefix(paths, extended):
    """Reject a changed historical version before publishing any new version."""
    if "prior_market" not in paths:
        return
    prior_path = paths["prior_market"]
    manifest = load_json(paths["prior_manifest"])
    require(manifest["market_dataset_sha256"] == file_sha256(prior_path),
            "Previous operational market checksum mismatch.")
    require(manifest["original_observations_preserved"] is True
            and manifest["production_ingestion_approved"] is False
            and manifest["live_forecasting_enabled"] is False,
            "Previous operational market approval or integrity mismatch.")
    prior = pd.read_parquet(prior_path)
    day = date.fromisoformat(prior_path.parent.name)
    require(prior["trading_date"].max() == day and
            len(prior) == manifest["total_observations"],
            "Previous operational market date or count mismatch.")
    prefix = extended.loc[extended["trading_date"].le(day)]
    pd.testing.assert_frame_equal(
        prior.sort_values(KEY_COLUMNS).reset_index(drop=True),
        prefix.sort_values(KEY_COLUMNS).reset_index(drop=True),
        check_dtype=True, check_exact=True,
    )
    print("Previous operational market observations: EXACTLY PRESERVED")


VOLUME_HISTORY_FIELDS = ["volume", "volume_source", "original_volume", "official_volume"]


def reconcile_published_overlap(published, reconstructed, official, candidates):
    """Audit differences without modifying any already-published observation.

    Only previously accepted volume/provenance differences are eligible.
    Every price, identity, corporate action and other field must match exactly.
    """
    require(list(published.columns) == list(reconstructed.columns)
            and published.dtypes.equals(reconstructed.dtypes),
            "Published overlap schema mismatch.")
    left = published.set_index(KEY_COLUMNS, verify_integrity=True).sort_index()
    right = reconstructed.set_index(KEY_COLUMNS, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(left.index, right.index, exact=True)
    non_volume = [col for col in left.columns if col not in VOLUME_HISTORY_FIELDS]
    pd.testing.assert_frame_equal(left[non_volume], right[non_volume],
                                  check_dtype=True, check_exact=True)
    a, b = left[VOLUME_HISTORY_FIELDS], right[VOLUME_HISTORY_FIELDS]
    same = a.eq(b).fillna(False) | (a.isna() & b.isna())
    changed = ~same.all(axis=1)
    if not changed.any():
        return []

    authority = official.set_index(KEY_COLUMNS, verify_integrity=True)
    gfd = candidates.rename(columns={"canonical_symbol": "ticker"})
    gfd = gfd.set_index(KEY_COLUMNS, verify_integrity=True)
    audit = []

    def as_number(value, *, positive=False):
        require(pd.notna(value), "Missing volume evidence.")
        number = float(value)
        require(np.isfinite(number) and number == int(number)
                and (number > 0 if positive else number >= 0),
                "Invalid volume evidence.")
        return int(number)

    def volume_evidence(row):
        return {
            "volume": as_number(row["volume"]),
            "volume_source": str(row["volume_source"]),
            "original_volume": (None if pd.isna(row["original_volume"])
                                else as_number(row["original_volume"])),
            "official_volume": (None if pd.isna(row["official_volume"])
                                else as_number(row["official_volume"])),
        }

    for key in left.index[changed]:
        old, fresh = left.loc[key], right.loc[key]
        require(key in authority.index and key in gfd.index,
                f"Missing overlap authority evidence: {key}")
        official_row, gfd_row = authority.loc[key], gfd.loc[key]
        group = old["instrument_group"]
        require(group == official_row["instrument_group"]
                and group == gfd_row["instrument_group"],
                f"Overlap classification mismatch: {key}")
        prior = volume_evidence(old)
        rebuilt = volume_evidence(fresh)
        require(old["dividends"] == 0 and old["stock_splits"] == 0,
                f"Corporate action in overlap: {key}")

        if group == "security":
            official_volume = as_number(official_row["volume"], positive=True)
            gfd_volume = as_number(gfd_row["provider_volume_sum"], positive=True)
            require(gfd_volume == official_volume,
                    f"GFD/NSE overlap volumes differ: {key}")
            for evidence in (prior, rebuilt):
                accepted = as_number(evidence["volume"], positive=True)
                if evidence["volume_source"] == "official_nse":
                    require(accepted == official_volume == evidence["official_volume"]
                            and evidence["original_volume"] is not None
                            and evidence["original_volume"] > 0,
                            f"Published authority volume provenance changed: {key}")
                else:
                    require(evidence["volume_source"] == "yahoo_finance"
                            and evidence["original_volume"] is None
                            and evidence["official_volume"] is None
                            and abs(accepted / official_volume - 1.0) <= VOLUME_TOLERANCE,
                            f"Overlap Yahoo volume outside existing tolerance: {key}")
            reason = "existing_equity_volume_and_provenance_retained"
        else:
            require(group == "index", f"Unsupported overlap instrument: {key}")
            for evidence in (prior, rebuilt):
                require(evidence["volume_source"] == "yahoo_finance"
                        and evidence["original_volume"] is None
                        and evidence["official_volume"] is None,
                        f"Unexpected index volume substitution: {key}")
            official_volume = None
            gfd_volume = None
            reason = "index_volume_not_comparable_published_value_retained"

        event = {
            "ticker": str(key[0]),
            "trading_date": str(key[1]),
            "instrument_group": str(group),
            "published": prior,
            "reconstructed": rebuilt,
            "official_equity_volume": official_volume,
            "gfd_equity_volume": gfd_volume,
            "differing_fields": same.columns[~same.loc[key]].tolist(),
            "decision": reason,
        }
        audit.append(event)
        print(f"{key[0]} {key[1]}: {reason} | "
              f"published volume={prior['volume']} | rebuilt volume={rebuilt['volume']}")
    return audit


def preserve_published_market_history(paths, original, new_records, official,
                                      anchor_date, end_date, sessions, universe):
    """Reuse the checksum-verified prior version and append only unseen days."""
    if "prior_market" not in paths:
        return new_records, {"prior_market_date": None, "retained_overlap_records": 0,
                             "newly_appended_records": len(new_records), "differences": []}

    heading("IMMUTABLE OPERATIONAL HISTORY CONTINUITY")
    prior_path = paths["prior_market"]
    manifest = load_json(paths["prior_manifest"])
    day = date.fromisoformat(prior_path.parent.name)
    require(anchor_date < day < end_date and day in sessions,
            "Prior operational version outside expected calendar.")
    require(manifest["market_dataset_sha256"] == file_sha256(prior_path),
            "Previous operational market checksum mismatch.")
    require(manifest["original_observations_preserved"] is True
            and manifest["production_ingestion_approved"] is False
            and manifest["live_forecasting_enabled"] is False
            and manifest["three_source_validation_passed"] is True
            and manifest["version_identity"]["anchor_date"] == str(anchor_date)
            and manifest["version_identity"]["end_date"] == str(day),
            "Previous operational market provenance or approval mismatch.")
    prior = pd.read_parquet(prior_path)
    require(prior["trading_date"].max() == day
            and len(prior) == manifest["total_observations"]
            and manifest["original_observations"] == len(original),
            "Previous operational version date/count mismatch.")
    require(list(prior.columns) == list(original.columns)
            and prior.dtypes.equals(original.dtypes), "Prior schema mismatch.")
    validate_market_prices(prior, "Previous operational market")
    pd.testing.assert_frame_equal(prior.iloc[:len(original)].reset_index(drop=True),
                                  original.reset_index(drop=True),
                                  check_dtype=True, check_exact=True)

    historical = prior.iloc[len(original):].copy()
    overlap = new_records.loc[new_records["trading_date"].le(day)].copy()
    remaining = new_records.loc[new_records["trading_date"].gt(day)].copy()
    validate_reference_coverage(historical, [d for d in sessions[1:] if d <= day],
                                universe, "Published overlap")
    validate_reference_coverage(remaining, [d for d in sessions[1:] if d > day],
                                universe, "Newly appended sessions")

    candidates = normalize_dates(pd.read_csv(paths["candidate_data"]))
    candidates = candidates.loc[candidates["trading_date"].isin(sessions)]
    audit = reconcile_published_overlap(historical, overlap, official, candidates)
    retained = pd.concat([historical, remaining], ignore_index=True)
    require(len(retained) == len(new_records), "Prefix retention changed observation count.")
    print(f"Previously published operational rows preserved: {len(prior):,}")
    print(f"Verified overlapping records retained: {len(historical):,}")
    print(f"Audited volume/provenance differences: {len(audit):,}")
    print(f"Genuinely new observations appended: {len(remaining):,}")
    print("Prior price, corporate-action and schema continuity: PASSED")
    return retained, {
        "prior_market_date": str(day),
        "prior_market_sha256": manifest["market_dataset_sha256"],
        "retained_overlap_records": len(historical),
        "newly_appended_records": len(remaining),
        "differences": audit,
    }


def get_session_schedule(anchor_date, end_date):
    sessions = [
        pd.Timestamp(value).date()
        for value in get_trading_sessions(
            anchor_date,
            end_date,
        )
    ]

    require(
        bool(sessions),
        "No valid trading sessions found.",
    )

    require(
        sessions[0] == anchor_date,
        "Anchor is not the first trading session.",
    )

    require(
        sessions[-1] == end_date,
        "End date is not the final trading session.",
    )

    require(
        sessions == sorted(set(sessions)),
        "Invalid trading session schedule.",
    )

    require(
        len(sessions) > 1,
        "No additional trading sessions found.",
    )

    return sessions


def validate_market_prices(frame, name):
    require(
        not frame.empty,
        f"{name}: empty dataset.",
    )

    require(
        not frame.duplicated(KEY_COLUMNS).any(),
        f"{name}: duplicate market keys.",
    )

    require(
        frame[KEY_COLUMNS].notna().all().all(),
        f"{name}: missing market keys.",
    )

    prices = frame[PRICE_COLUMNS].to_numpy(
        dtype=np.float64
    )

    require(
        np.isfinite(prices).all(),
        f"{name}: non-finite OHLC values.",
    )

    require(
        (prices > 0).all(),
        f"{name}: non-positive OHLC values.",
    )

    require(
        (
            frame["high"]
            >= frame[["open", "low", "close"]].max(
                axis=1
            )
        ).all(),
        f"{name}: invalid high prices.",
    )

    require(
        (
            frame["low"]
            <= frame[["open", "high", "close"]].min(
                axis=1
            )
        ).all(),
        f"{name}: invalid low prices.",
    )

    print(f"{name} market integrity: PASSED")


def validate_reference_coverage(
    frame,
    sessions,
    universe,
    name,
):
    expected = {
        (ticker, session)
        for ticker in universe
        for session in sessions
    }

    observed = set(
        frame[KEY_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    )

    require(
        observed == expected,
        f"{name}: unexpected ticker/session coverage.",
    )

    require(
        len(frame) == len(expected),
        f"{name}: unexpected record count.",
    )

    print(f"{name} session coverage: PASSED")


def validate_original_dataset(
    original,
    anchor_date,
):
    validate_market_prices(
        original,
        "Original consolidated dataset",
    )

    require(
        original["trading_date"].max() == anchor_date,
        "Original dataset does not end at the anchor.",
    )

    anchor = original.loc[
        original["trading_date"] == anchor_date
    ].copy()

    universe = sorted(
        original["ticker"].unique()
    )

    require(
        set(anchor["ticker"]) == set(universe),
        "Original anchor universe is incomplete.",
    )

    require(
        len(anchor) == len(universe),
        "Original anchor contains invalid record count.",
    )

    require(
        set(anchor["instrument_group"])
        == {"security", "index"},
        "Unexpected instrument groups.",
    )

    print(f"Original observations: {len(original):,}")
    print(f"Configured instruments: {len(universe)}")
    print(f"Existing anchor records: {len(anchor)}")
    print("Original dataset boundary: PASSED")

    return anchor, universe


def validate_anchor_compatibility(
    anchor,
    yahoo,
    anchor_date,
):
    reference = yahoo.loc[
        yahoo["trading_date"] == anchor_date
    ].copy()

    columns = list(yahoo.columns)

    left = (
        anchor[columns]
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    right = (
        reference[columns]
        .sort_values("ticker")
        .reset_index(drop=True)
    )

    for column in columns:
        right[column] = right[column].astype(
            left[column].dtype
        )

    pd.testing.assert_frame_equal(
        left,
        right,
        check_dtype=True,
        check_exact=True,
    )

    print("Original anchor reproduction: PASSED")
    print("Yahoo historical price basis: VERIFIED")


def validate_reference_prices(
    yahoo,
    official,
    resolutions=None,
):
    resolutions = resolutions or {}
    heading("INDEPENDENT REFERENCE RECHECK")

    columns = (
        KEY_COLUMNS
        + PRICE_COLUMNS
        + ["volume", "instrument_group"]
    )

    comparison = yahoo[columns].merge(
        official[columns],
        on=KEY_COLUMNS,
        how="inner",
        suffixes=("_yahoo", "_nse"),
        validate="one_to_one",
    )

    require(
        len(comparison) == len(yahoo) == len(official),
        "Yahoo/NSE reference alignment failure.",
    )

    require(
        (
            comparison["instrument_group_yahoo"]
            == comparison["instrument_group_nse"]
        ).all(),
        "Reference instrument classification mismatch.",
    )

    maximum_difference = 0.0

    for column in PRICE_COLUMNS:
        difference = (
            (
                comparison[f"{column}_yahoo"]
                / comparison[f"{column}_nse"]
            )
            - 1.0
        ).abs() * 10_000

        require(
            (
                difference <= PRICE_TOLERANCE_BPS
            ).all(),
            f"Reference price mismatch: {column}",
        )

        maximum_difference = max(
            maximum_difference,
            float(difference.max()),
        )

    equity = comparison.loc[
        comparison["instrument_group_yahoo"]
        == "security"
    ].copy()

    for column in ["volume_yahoo", "volume_nse"]:
        values = equity[column].to_numpy(
            dtype=float
        )

        require(
            np.isfinite(values).all(),
            "Missing or invalid equity volume.",
        )

        require(
            (values > 0).all(),
            "Non-positive equity volume.",
        )

    volume_difference = (
        equity["volume_yahoo"]
        / equity["volume_nse"]
        - 1.0
    ).abs()

    verified = set()
    for row, difference in zip(equity.itertuples(index=False), volume_difference):
        key = (row.ticker, row.trading_date)
        if key in resolutions:
            require((row.volume_yahoo, row.volume_nse) == resolutions[key],
                    f"Resolved volume evidence mismatch: {key}")
            verified.add(key)
        else:
            require(difference <= VOLUME_TOLERANCE,
                    f"Unresolved equity volume reference mismatch: {key}")
    require(verified == set(resolutions), "Resolution contains unknown or non-equity observations.")

    print("Yahoo/NSE instrument alignment: PASSED")
    print("Yahoo/NSE OHLC agreement: PASSED")
    print(
        "Maximum absolute price difference: "
        f"{maximum_difference:.8f} bps"
    )
    print(
        f"Equity volume comparisons: "
        f"{len(equity)}/{len(equity)}"
    )
    print(f"Authority-backed volume substitutions verified: {len(verified)}")
    print("Index volume substitution: NOT PERFORMED")


def validate_new_yahoo_records(
    new_records,
    anchor,
):
    require(
        not new_records.empty,
        "No new Yahoo observations available.",
    )

    require(
        new_records["source"].eq(
            "yahoo_finance"
        ).all(),
        "Unexpected primary data source.",
    )

    adjusted_close = new_records[
        "adj_close"
    ].to_numpy(dtype=float)

    require(
        np.isfinite(adjusted_close).all()
        and (adjusted_close > 0).all(),
        "Invalid adjusted closing prices.",
    )

    volume = new_records["volume"].to_numpy(
        dtype=float
    )

    require(
        np.isfinite(volume).all()
        and (volume >= 0).all()
        and (volume == np.floor(volume)).all(),
        "Invalid Yahoo volume values.",
    )

    securities = new_records[
        "instrument_group"
    ].eq("security")

    require(
        (
            new_records.loc[securities, "volume"] > 0
        ).all(),
        "Missing equity trading volume.",
    )

    for column in [
        "dividends",
        "stock_splits",
    ]:
        require(
            new_records[column].notna().all()
            and new_records[column].eq(0).all(),
            f"Corporate action review required: {column}",
        )

    metadata = anchor.set_index("ticker")

    for column in [
        "provider_ticker",
        "instrument_group",
    ]:
        expected = new_records["ticker"].map(
            metadata[column]
        )

        require(
            expected.eq(
                new_records[column]
            ).all(),
            f"Instrument metadata changed: {column}",
        )

    print("Primary source validation: PASSED")
    print("Instrument identity continuity: PASSED")
    print("Adjusted closing price validation: PASSED")
    print("Volume integrity: PASSED")
    print("Reported corporate action screening: PASSED")


def construct_new_market_records(
    original,
    anchor,
    yahoo,
    anchor_date,
    end_date,
    resolutions=None,
):
    resolutions = resolutions or {}
    heading("BUILDING NEW MARKET OBSERVATIONS")

    new_records = yahoo.loc[
        (
            yahoo["trading_date"] > anchor_date
        )
        & (
            yahoo["trading_date"] <= end_date
        )
    ].copy()

    validate_new_yahoo_records(
        new_records,
        anchor,
    )

    new_records["is_recovered"] = False

    new_records["price_basis"] = (
        new_records["instrument_group"].map(
            {
                "security": (
                    "yahoo_historical_price_basis"
                ),
                "index": "yahoo_index_value",
            }
        )
    )

    require(
        new_records["price_basis"].notna().all(),
        "Unsupported instrument price basis.",
    )

    original_basis = anchor.set_index(
        "ticker"
    )["price_basis"]

    require(
        new_records["ticker"].map(
            original_basis
        ).eq(
            new_records["price_basis"]
        ).all(),
        "New records change the existing price basis.",
    )

    new_records["volume_source"] = "yahoo_finance"

    new_records["adj_close_source"] = (
        "yahoo_finance"
    )

    # These records are newly observed and verified,
    # not recovered or corrected observations.
    #
    # Official reference values remain in their
    # separately verified reference dataset.

    for column in [
        "price_factor",
        "volume_factor",
        "original_close",
        "original_volume",
        "official_open",
        "official_high",
        "official_low",
        "official_close",
    ]:
        new_records[column] = np.nan

    new_records["recovery_reason"] = pd.NA
    new_records["official_volume"] = pd.NA

    for (ticker, day), (raw_volume, official_volume) in resolutions.items():
        mask = new_records["ticker"].eq(ticker) & new_records["trading_date"].eq(day)
        require(int(mask.sum()) == 1 and day > anchor_date,
                "Authority substitution must identify exactly one new observation.")
        require(new_records.loc[mask, "instrument_group"].eq("security").all()
                and new_records.loc[mask, "volume"].eq(raw_volume).all(),
                "Authority substitution source identity or raw value mismatch.")
        require(official_volume > 0 and int(official_volume) == official_volume,
                "Invalid official substitution volume.")
        new_records.loc[mask, "volume"] = official_volume
        new_records.loc[mask, "volume_source"] = "official_nse"
        new_records.loc[mask, "original_volume"] = raw_volume
        new_records.loc[mask, "official_volume"] = official_volume

    print(f"Official NSE volume values selected: {len(resolutions)}")

    missing_columns = (
        set(original.columns)
        - set(new_records.columns)
    )

    unexpected_columns = (
        set(new_records.columns)
        - set(original.columns)
    )

    require(
        not missing_columns,
        f"Missing schema columns: {missing_columns}",
    )

    require(
        not unexpected_columns,
        f"Unexpected schema columns: {unexpected_columns}",
    )

    new_records = new_records[
        original.columns
    ].copy()

    for column in original.columns:
        new_records[column] = (
            new_records[column].astype(
                original[column].dtype
            )
        )

    new_records = (
        new_records
        .sort_values(
            ["trading_date", "ticker"]
        )
        .reset_index(drop=True)
    )

    require(
        new_records.dtypes.equals(
            original.dtypes
        ),
        "New record schema mismatch.",
    )

    print("Original column structure: PRESERVED")
    print("Original column data types: PRESERVED")
    print("Original price basis: PRESERVED")

    print(
        f"New observations: {len(new_records):,}"
    )

    return new_records


def validate_extended_dataset(
    original,
    extended,
    new_records,
    sessions,
    universe,
):
    heading("EXTENDED DATASET INTEGRITY")

    require(
        list(extended.columns)
        == list(original.columns),
        "Extended dataset column mismatch.",
    )

    require(
        extended.dtypes.equals(original.dtypes),
        "Extended dataset dtype mismatch.",
    )

    require(
        len(extended)
        == len(original) + len(new_records),
        "Extended dataset record count mismatch.",
    )

    validate_market_prices(
        extended,
        "Extended market dataset",
    )

    original_section = extended.iloc[
        :len(original)
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_section,
        original.reset_index(drop=True),
        check_dtype=True,
        check_exact=True,
    )

    appended_section = extended.iloc[
        len(original):
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        appended_section,
        new_records.reset_index(drop=True),
        check_dtype=True,
        check_exact=True,
    )

    validate_reference_coverage(
        appended_section,
        sessions[1:],
        universe,
        "Appended observations",
    )

    require(
        extended["trading_date"].max()
        == sessions[-1],
        "Extended dataset end date mismatch.",
    )

    require(
        appended_section["trading_date"].min()
        > original["trading_date"].max(),
        "Historical overlap detected.",
    )

    print("Original observations: EXACTLY PRESERVED")
    print("New observation equality: PASSED")
    print("Chronological extension: PASSED")
    print("Duplicate observation prevention: PASSED")
    print("Original schema preservation: PASSED")


def validate_existing_version(
    version_dir,
    extended,
    identity,
):
    market_path = (
        version_dir
        / "daily_market_data.parquet"
    )

    manifest_path = (
        version_dir
        / "market_version_manifest.json"
    )

    manifest = load_json(manifest_path)

    require(
        manifest.get("version_identity") == identity,
        "Existing version has different source provenance.",
    )

    require(
        manifest["production_ingestion_approved"]
        is False,
        "Unexpected production ingestion approval.",
    )

    require(
        manifest["live_forecasting_enabled"] is False,
        "Unexpected live forecasting approval.",
    )

    require(
        manifest["market_dataset_sha256"]
        == file_sha256(market_path),
        "Existing version file integrity failure.",
    )

    existing = pd.read_parquet(market_path)

    pd.testing.assert_frame_equal(
        existing,
        extended,
        check_dtype=True,
        check_exact=True,
    )

    print("Existing version integrity: PASSED")
    print("Duplicate dataset version: PREVENTED")


def publish_version(
    extended,
    original,
    new_records,
    anchor_date,
    end_date,
    source_hashes,
    official_manifest=None,
    resolutions=None,
    history_audit=None,
):
    heading("VERSIONED MARKET DATASET PUBLICATION")

    version_dir = (
        OUTPUT_DIR
        / end_date.isoformat()
    )

    identity = {
        "schema_version": SCHEMA_VERSION,
        "anchor_date": str(anchor_date),
        "end_date": str(end_date),
        "source_hashes": source_hashes,
    }

    if version_dir.exists():
        validate_existing_version(
            version_dir,
            extended,
            identity,
        )

        return version_dir, False

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".market_version_",
        dir=OUTPUT_DIR,
    ) as temporary_dir:

        temporary_dir = Path(temporary_dir)

        staging_dir = temporary_dir / "payload"

        staging_dir.mkdir()

        parquet_path = (
            staging_dir
            / "daily_market_data.parquet"
        )

        extended.to_parquet(
            parquet_path,
            index=False,
        )

        reloaded = pd.read_parquet(
            parquet_path
        )

        pd.testing.assert_frame_equal(
            reloaded,
            extended,
            check_dtype=True,
            check_exact=True,
        )

        print("Extended Parquet round-trip: PASSED")

        manifest = {
            "version_identity": identity,
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "dataset_status": (
                "verified_reference_extension"
            ),
            "primary_source": "yahoo_finance",
            "verification_sources": [
                "global_datafeeds",
                "official_nse",
            ],
            "original_observations": len(original),
            "appended_observations": len(new_records),
            "total_observations": len(extended),
            "instrument_count": int(
                extended["ticker"].nunique()
            ),
            "trading_sessions": int(
                extended["trading_date"].nunique()
            ),
            "first_trading_date": str(
                extended["trading_date"].min()
            ),
            "latest_trading_date": str(
                extended["trading_date"].max()
            ),
            "schema_columns": list(
                extended.columns
            ),
            "schema_dtypes": {
                column: str(dtype)
                for column, dtype in
                extended.dtypes.items()
            },
            "market_dataset_sha256": file_sha256(
                parquet_path
            ),
            "three_source_validation_passed": True,
            "original_observations_preserved": True,
            "original_consolidated_dataset_modified": (
                False
            ),
            "official_reference_values_preserved": (
                True
            ),
            "corporate_actions_reported": 0,
            "authoritative_corporate_action_verified": (
                False
            ),
            "research_datasets_regenerated": False,
            "model_retraining_performed": False,
            "production_ingestion_approved": False,
            "production_model_approved": False,
            "live_forecasting_enabled": False,
            "permitted_scope": (
                "operational_feature_development_and_"
                "experimental_shadow_evaluation"
            ),
        }

        if history_audit is not None:
            manifest["historical_continuity"] = history_audit

        if official_manifest and official_manifest.get("volume_resolution_policy"):
            manifest.update({
                "volume_resolution_policy": official_manifest["volume_resolution_policy"],
                "raw_three_source_validation_passed": official_manifest["all_three_source_checks_passed"],
                "authority_volume_resolved_observations": int(
                    new_records["volume_source"].eq("official_nse").sum()
                ),
                "current_reference_authority_volume_resolutions": len(resolutions or {}),
                "authority_volume_validation_passed": True,
            })

        save_json(
            manifest,
            staging_dir
            / "market_version_manifest.json",
        )

        for filename, expected_hash in (
            source_hashes.items()
        ):
            require(
                file_sha256(Path(filename))
                == expected_hash,
                f"Source changed during execution: "
                f"{filename}",
            )

        require(
            not version_dir.exists(),
            "Dataset version already exists.",
        )

        staging_dir.rename(version_dir)

    validate_existing_version(
        version_dir,
        extended,
        identity,
    )

    print("New market dataset version: CREATED")
    print("Version publication: PASSED")

    return version_dir, True


def run_volume_publication_self_tests():
    day = date(2026, 12, 28)
    anchor_day = date(2026, 12, 18)
    raw = pd.DataFrame([{
        "ticker": "TEST", "trading_date": day, "instrument_group": "security",
        "provider_ticker": "TEST.NS", "source": "yahoo_finance",
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "adj_close": 99.0, "volume": 1100, "dividends": 0.0, "stock_splits": 0.0,
    }])
    official = raw.copy()
    official["volume"] = 1000
    key = ("TEST", day)
    try:
        validate_reference_prices(raw, official)
    except ValueError:
        pass
    else:
        raise AssertionError("Unverified volume disagreement was accepted.")
    validate_reference_prices(raw, official, {key: (1100, 1000)})
    for wrong in [{key: (1100, 999)}, {("OTHER", day): (1100, 1000)}]:
        try:
            validate_reference_prices(raw, official, wrong)
        except ValueError:
            pass
        else:
            raise AssertionError("Incorrect authority evidence accepted.")
    anchor = raw.copy()
    anchor["trading_date"] = anchor_day
    anchor["price_basis"] = "yahoo_historical_price_basis"
    anchor["is_recovered"] = False
    anchor["volume_source"] = "yahoo_finance"
    anchor["adj_close_source"] = "yahoo_finance"
    for column in ["price_factor", "volume_factor", "original_close", "original_volume",
                   "official_open", "official_high", "official_low", "official_close"]:
        anchor[column] = np.nan
    anchor["recovery_reason"] = pd.Series([pd.NA], dtype="string")
    anchor["official_volume"] = pd.Series([pd.NA], dtype="Int64")
    before = raw.copy(deep=True)
    result = construct_new_market_records(anchor, anchor, raw, anchor_day, day,
                                          {key: (1100, 1000)})
    row = result.iloc[0]
    require(row["volume"] == 1000 and row["original_volume"] == 1100
            and row["official_volume"] == 1000 and row["volume_source"] == "official_nse"
            and not row["is_recovered"] and row["source"] == "yahoo_finance"
            and row["adj_close"] == 99.0 and row["close"] == 100.0,
            "Incorrect volume publication or unrelated field mutation.")
    pd.testing.assert_frame_equal(raw, before, check_exact=True)
    require(result.dtypes.equals(anchor.dtypes), "Volume publication changed schema.")
    print("Authority-backed publication, raw provenance and schema preservation: PASSED")


def run_history_continuity_self_tests():
    day = date(2026, 12, 28)
    rows = [
        {"ticker": "AUTH", "instrument_group": "security", "volume": 1000,
         "volume_source": "official_nse", "original_volume": 1200., "official_volume": 1000},
        {"ticker": "YAHOO", "instrument_group": "security", "volume": 1005,
         "volume_source": "yahoo_finance", "original_volume": np.nan, "official_volume": pd.NA},
        {"ticker": "INDEX", "instrument_group": "index", "volume": 0,
         "volume_source": "yahoo_finance", "original_volume": np.nan, "official_volume": pd.NA},
    ]
    published = pd.DataFrame(rows)
    published["official_volume"] = published["official_volume"].astype("Int64")
    published["trading_date"] = day
    published["open"] = 100.
    published["high"] = 103.
    published["low"] = 99.
    published["close"] = 101.
    published["adj_close"] = 100.
    published["dividends"] = 0.
    published["stock_splits"] = 0.
    reconstructed = published.copy(deep=True)
    reconstructed.loc[0, "volume_source"] = "yahoo_finance"
    reconstructed.loc[0, "original_volume"] = np.nan
    reconstructed.loc[0, "official_volume"] = pd.NA
    reconstructed.loc[1, "volume"] = 1000
    reconstructed.loc[2, "volume"] = 500
    official = published[KEY_COLUMNS + ["instrument_group", "volume"]].copy()
    official["volume"] = [1000., 1000., np.nan]
    candidates = official.rename(columns={"ticker": "canonical_symbol", "volume": "provider_volume_sum"}).copy()
    candidates.loc[2, "provider_volume_sum"] = 0.
    preserved = published.copy(deep=True)
    rebuilt = reconstructed.copy(deep=True)
    audit = reconcile_published_overlap(published, reconstructed, official, candidates)
    require(len(audit) == 3 and sum(event["published"]["volume_source"] == "official_nse"
                                   for event in audit) == 1, "Continuity audit incomplete.")
    pd.testing.assert_frame_equal(published, preserved, check_exact=True)
    pd.testing.assert_frame_equal(reconstructed, rebuilt, check_exact=True)
    require(reconcile_published_overlap(published, published, official, candidates) == [],
            "Identical history should not report a discrepancy.")

    def reject(old, new, nse=official, gfd=candidates):
        try:
            reconcile_published_overlap(old, new, nse, gfd)
        except (AssertionError, ValueError, RuntimeError):
            return
        raise AssertionError("Unsafe historical difference accepted.")

    changed_price = reconstructed.copy()
    changed_price.loc[0, "close"] = 102.
    reject(published, changed_price)
    changed_action = reconstructed.copy()
    changed_action.loc[1, "dividends"] = 1.
    reject(published, changed_action)
    bad_volume = published.copy()
    bad_volume.loc[1, "volume"] = 1050
    reject(bad_volume, reconstructed)
    bad_authority = published.copy()
    bad_authority.loc[0, "official_volume"] = 999
    reject(bad_authority, reconstructed)
    bad_gfd = candidates.copy()
    bad_gfd.loc[0, "provider_volume_sum"] = 999
    reject(published, reconstructed, gfd=bad_gfd)
    reject(published, reconstructed.iloc[:-1])

    # Exercise actual checksum-verified Parquet prefix reuse and appended coverage.
    anchor_day = date(2026, 12, 24)
    end_day = date(2026, 12, 29)
    original = published.copy()
    original["trading_date"] = anchor_day
    suffix = reconstructed.copy()
    suffix["trading_date"] = end_day
    candidate_extension = pd.concat([reconstructed, suffix], ignore_index=True)
    prior = pd.concat([original, published], ignore_index=True)
    with tempfile.TemporaryDirectory() as directory:
        prior_dir = Path(directory) / day.isoformat()
        prior_dir.mkdir()
        prior_path = prior_dir / "daily_market_data.parquet"
        manifest_path = prior_dir / "market_version_manifest.json"
        candidates_path = Path(directory) / "candidates.csv"
        prior.to_parquet(prior_path, index=False)
        candidates.to_csv(candidates_path, index=False)
        save_json({
            "market_dataset_sha256": file_sha256(prior_path),
            "original_observations_preserved": True,
            "production_ingestion_approved": False,
            "live_forecasting_enabled": False,
            "three_source_validation_passed": True,
            "version_identity": {"anchor_date": str(anchor_day), "end_date": str(day)},
            "total_observations": len(prior),
            "original_observations": len(original),
        }, manifest_path)
        paths = {"prior_market": prior_path, "prior_manifest": manifest_path,
                 "candidate_data": candidates_path}
        retained, continuity = preserve_published_market_history(
            paths, original, candidate_extension, official, anchor_day, end_day,
            [anchor_day, day, end_day], ["AUTH", "YAHOO", "INDEX"],
        )
        extended = pd.concat([original, retained], ignore_index=True)
        pd.testing.assert_frame_equal(extended.iloc[:len(prior)].reset_index(drop=True),
                                      prior, check_exact=True)
        pd.testing.assert_frame_equal(extended.iloc[len(prior):].reset_index(drop=True),
                                      suffix, check_exact=True)
        validate_extended_dataset(original, extended, retained,
                                  [anchor_day, day, end_day], ["AUTH", "YAHOO", "INDEX"])
        verify_prior_market_prefix(paths, extended)
        require(continuity["newly_appended_records"] == 3
                and continuity["retained_overlap_records"] == 3
                and len(continuity["differences"]) == 3,
                "Incremental continuity count mismatch.")
        require(file_sha256(prior_path) == continuity["prior_market_sha256"],
                "Prior market changed during self-test.")
    print("Checksum-verified Parquet prefix reuse and append-only extension: PASSED")
    print("Published authority, Yahoo and index volume continuity: PASSED")
    print("Historical price, action, identity and volume evidence rejection: PASSED")
    print("Existing observations and raw reconstruction: UNCHANGED")
    print("MARKET HISTORY CONTINUITY SELF-TESTS: PASSED")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create an immutable, independently verified "
            "market dataset extension."
        )
    )

    parser.add_argument(
        "--anchor-date",
        type=date.fromisoformat,
    )

    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
    )

    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        if args.anchor_date is not None or args.end_date is not None:
            parser.error("--self-test cannot be combined with market dates")
        run_volume_publication_self_tests()
        run_history_continuity_self_tests()
        return
    if args.anchor_date is None or args.end_date is None:
        parser.error("--anchor-date and --end-date are required")

    anchor_date = args.anchor_date
    end_date = args.end_date

    heading("VERSIONED MARKET DATASET EXTENSION")

    require(
        end_date > anchor_date,
        "End date must follow the anchor date.",
    )

    paths = reference_paths(
        anchor_date,
        end_date,
    )

    source_hashes = calculate_source_hashes(
        paths
    )

    heading("REFERENCE PROVENANCE VALIDATION")

    yahoo_manifest, official_manifest = (
        validate_reference_manifests(
            paths,
            anchor_date,
            end_date,
        )
    )

    sessions = get_session_schedule(
        anchor_date,
        end_date,
    )

    heading("ORIGINAL MARKET DATA VALIDATION")

    original = pd.read_parquet(
        paths["original_market"]
    )

    require(
        original["trading_date"].map(
            lambda value: type(value) is date
        ).all(),
        "Original trading-date representation changed.",
    )

    anchor, universe = validate_original_dataset(
        original,
        anchor_date,
    )

    heading("NEW MARKET REFERENCE VALIDATION")

    yahoo = normalize_dates(
        pd.read_parquet(
            paths["yahoo_reference"]
        )
    )

    official = normalize_dates(
        pd.read_parquet(
            paths["official_reference"]
        )
    )

    validate_market_prices(
        yahoo,
        "Yahoo reference",
    )

    validate_market_prices(
        official,
        "NSE reference",
    )

    validate_reference_coverage(
        yahoo,
        sessions,
        universe,
        "Yahoo reference",
    )

    validate_reference_coverage(
        official,
        sessions,
        universe,
        "NSE reference",
    )

    expected_new_records = (
        len(sessions) - 1
    ) * len(universe)

    require(
        yahoo_manifest["reference_records"]
        == len(yahoo),
        "Yahoo manifest record count mismatch.",
    )

    require(
        official_manifest[
            "official_reference_observations"
        ] == len(official),
        "Official manifest record count mismatch.",
    )

    if "authority_evidence" not in paths:
        require(official_manifest["three_source_checks_passed"] == len(official),
                "Incomplete three-source validation.")

    require(
        yahoo_manifest["new_session_records"]
        == expected_new_records,
        "Yahoo new-session count mismatch.",
    )

    if "authority_evidence" not in paths:
        require(yahoo_manifest["new_session_reference_checks_passed"] == expected_new_records,
                "Incomplete Yahoo new-session validation.")

    require(
        official_manifest[
            "new_session_observations"
        ] == expected_new_records,
        "Official new-session count mismatch.",
    )

    validate_anchor_compatibility(
        anchor,
        yahoo,
        anchor_date,
    )

    resolutions = verify_authority_resolutions(
        paths, yahoo, official, sessions, anchor_date, yahoo_manifest, official_manifest,
    )
    validate_reference_prices(
        yahoo,
        official,
        resolutions,
    )

    new_records = construct_new_market_records(
        original,
        anchor,
        yahoo,
        anchor_date,
        end_date,
        resolutions,
    )

    require(
        len(new_records)
        == expected_new_records,
        "Appended observation count mismatch.",
    )

    new_records, history_audit = preserve_published_market_history(
        paths, original, new_records, official, anchor_date, end_date, sessions, universe
    )

    extended = pd.concat(
        [
            original,
            new_records,
        ],
        ignore_index=True,
    )

    validate_extended_dataset(
        original,
        extended,
        new_records,
        sessions,
        universe,
    )

    verify_prior_market_prefix(paths, extended)

    heading("NEW SESSION SUMMARY")

    summary = (
        new_records
        .groupby(
            "trading_date",
            as_index=False,
        )
        .agg(
            observations=("ticker", "size"),
            unique_instruments=(
                "ticker",
                "nunique",
            ),
        )
    )

    print(
        summary.to_string(index=False)
    )

    version_dir, created = publish_version(
        extended,
        original,
        new_records,
        anchor_date,
        end_date,
        source_hashes,
        official_manifest,
        resolutions,
        history_audit,
    )

    heading("ORIGINAL SOURCE INTEGRITY")

    require(
        calculate_source_hashes(paths)
        == source_hashes,
        "Original source modification detected.",
    )

    print("Original consolidated dataset: UNCHANGED")
    print("Yahoo reference dataset: UNCHANGED")
    print("Official NSE reference dataset: UNCHANGED")
    print("Global Datafeeds candidates: UNCHANGED")
    print("Research universe configuration: UNCHANGED")

    heading("FINAL SUMMARY")

    print(
        f"Original observations: {len(original):,}"
    )

    print(
        f"Appended observations: {len(new_records):,}"
    )

    print(
        f"Extended observations: {len(extended):,}"
    )

    print(
        f"New trading sessions: {len(sessions) - 1}"
    )

    print(
        f"Original columns: {len(original.columns)}"
    )

    print(
        f"Extended columns: {len(extended.columns)}"
    )

    print(
        f"Latest market date: "
        f"{extended['trading_date'].max()}"
    )

    print(
        "New version created: "
        + ("YES" if created else "NO")
    )

    print("Three-source authority validation: PASSED")
    print(f"Current reference authority volume resolutions: {len(resolutions)}")
    print(f"Published extension authority-volume rows: "
          f"{int(new_records['volume_source'].eq('official_nse').sum())}")
    print(f"Newly appended observations: {history_audit['newly_appended_records']}")
    print(f"Previously published overlap preserved: {history_audit['retained_overlap_records']}")
    print("Raw three-source validation: " + (
        "PASSED" if official_manifest["all_three_source_checks_passed"]
        else "DISCREPANCIES PRESERVED"
    ))
    print("Historical observation integrity: PASSED")
    print("Schema preservation: PASSED")
    print("Duplicate version protection: ENABLED")
    print("Corporate action authority verification: PENDING")
    print("Original research dataset: UNCHANGED")
    print("Research feature regeneration: NOT PERFORMED")
    print("Model retraining: NOT PERFORMED")
    print("Production ingestion approval: NOT GRANTED")
    print("Live forecasting: DISABLED")

    print(
        f"Market dataset version: "
        f"{version_dir.resolve()}"
    )

    print(
        "\nVERSIONED MARKET DATASET EXTENSION: PASSED"
    )


if __name__ == "__main__":
    main()
