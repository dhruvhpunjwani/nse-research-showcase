"""Incremental maintenance of previously onboarded experimental stocks.

Not a prospective forecast registration path. Missing or ambiguous evidence
pauses the affected stock; previously published history is never rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion import daily_update, forecast_readiness as readiness
from src.ingestion import watchlist_manager as manager
from src.ingestion import on_demand_history as acquisition
from src.ingestion import new_session_reference as reference
from src.ingestion import on_demand_reconciliation as recon
from src.ingestion import history_correction as correction
from src.ingestion import history_recovery_review as recovery
from src.ingestion import corporate_action_validation as corporate
from src.ingestion import corporate_action_import as bulk_import
from src.ingestion import stock_onboarding as onboarding
from src.features import expanded_features as features
from src.evaluation import unseen_stock_evaluation as evaluation
from src.forecasting import expanded_stock_forecast as forecast
from src.forecasting import watchlist_forecasts as dispatcher
from src.trading_calendar import get_trading_sessions, next_trading_session

POLICY = "incremental_verified_ohlcv_v1"
FIELDS = recon.PRICE_FIELDS

require = recon.require
heading = recon.heading
file_sha256 = recon.file_sha256
read_json = recon.read_json
write_json = recon.write_json
version_id = recon.version_id
verify_hashes = recon.verify_hashes


def days(start, end):
    return sorted({pd.Timestamp(x).date() for x in get_trading_sessions(start, end)})


def dates(frame):
    return pd.to_datetime(frame["trading_date"], errors="raise").dt.date


def manifest_at(root, symbol, identifier, name, verifier):
    correction.validate_version(identifier)
    directory = root / symbol / identifier
    path = directory / name
    manifest = read_json(path)
    identity = manifest["version_identity"]
    require(identity["symbol"] == symbol and manifest["version_id"] == identifier
            and version_id(identity) == identifier, f"Invalid {name} identity.")
    verifier(directory, identity)
    hashes = {str(path): file_sha256(path)}
    for filename, digest in manifest["output_hashes"].items():
        require(Path(filename).name == filename, "Invalid artifact filename.")
        hashes[str(directory / filename)] = digest
    verify_hashes(hashes)
    return directory, manifest, hashes


def choose_prior_forecast(symbol, as_of):
    """Only stocks with a completed historical forecast are maintained."""
    directory = forecast.OUTPUT_DIR / symbol
    matches = []
    if not directory.is_dir():
        return None
    for path in sorted(directory.iterdir()):
        if not path.is_dir() or not re.fullmatch(r"[0-9a-f]{16}", path.name):
            continue
        manifest = read_json(path / "forecast_manifest.json")
        identity = manifest["version_identity"]
        require(identity["symbol"] == symbol and version_id(identity) == path.name
                and manifest["version_id"] == path.name, "Invalid forecast identity.")
        day = date.fromisoformat(identity["data_as_of"])
        require(day <= as_of, "Future expanded history requires review.")
        if day < as_of:
            matches.append((day, path.name, manifest))
    if not matches:
        return None
    latest = max(item[0] for item in matches)
    candidates = [item for item in matches if item[0] == latest]
    require(len(candidates) == 1, "Multiple prior forecasts require explicit review.")
    return candidates[0]


def action_source_candidates(symbol, as_of, today, root=None):
    """Use the retrieval date in the official export filename, not mtime."""
    root = corporate.RAW_DIR if root is None else Path(root)
    pattern = re.compile(
        rf"^CF-CA-equities-{re.escape(symbol)}-(\d{{2}}-[A-Za-z]{{3}}-\d{{4}})\.csv$",
        re.IGNORECASE,
    )
    eligible = []
    for path in root.rglob("*.csv"):
        match = pattern.fullmatch(path.name)
        if not match or not path.is_file() or path.stat().st_size == 0:
            continue
        try:
            retrieved = datetime.strptime(match.group(1), "%d-%b-%Y").date()
        except ValueError:
            continue
        if as_of <= retrieved <= today:
            eligible.append((retrieved, path.resolve()))
    if not eligible:
        return None
    latest = max(item[0] for item in eligible)
    paths = [p for d, p in eligible if d == latest]
    require(len({file_sha256(p) for p in paths}) == 1,
            "Conflicting corporate-action exports for the same retrieval date.")
    return sorted(paths)[0]


def bulk_action_source(symbol, prior_end, as_of, today, root=None):
    """Select one attested export covering the anchor and every missing day.

    A blank result for a symbol is not an independent proof of no action.
    Compare all fresh overlapping exports for contradictory rows (including
    non-EQ series), and preserve the dependency hashes for their manifests.
    """
    root = bulk_import.ROOT if root is None else Path(root)
    require(prior_end < as_of <= today, "Invalid incremental action coverage interval.")
    if not root.exists():
        return None
    candidates = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not re.fullmatch(r"[0-9a-f]{24}", path.name):
            continue
        manifest_path = path / "manifest.json"
        digest = file_sha256(manifest_path)
        manifest, rows = bulk_import.verify_import(path, today)
        require(file_sha256(manifest_path) == digest, "Bulk manifest changed during verification.")
        i = manifest["identity"]
        start, end, retrieved = (date.fromisoformat(i[k]) for k in
                                 ("range_start", "range_end", "declared_retrieval_date"))
        if retrieved < as_of or start > as_of or end < prior_end:
            continue
        raw = path / i["original_filename"]
        require(file_sha256(raw) == i["sha256"], "Bulk raw CSV changed during verification.")
        records = [(datetime.strptime(r["EX-DATE"], "%d-%b-%Y").date(), r)
                   for r in rows if r["SYMBOL"] == symbol]
        candidates.append({
            "start": start, "end": end, "retrieved": retrieved,
            "version": manifest["version_id"], "records": records, "raw": raw.resolve(),
            "raw_sha": i["sha256"],
            "hashes": {str(raw.resolve()): i["sha256"], str(manifest_path.resolve()): digest},
        })
    if not candidates:
        return None
    eligible = [c for c in candidates if c["start"] <= prior_end and c["end"] >= as_of]
    require(bool(eligible), "Fresh bulk CSVs do not cover the full anchor-to-market interval; import a wider export.")
    selected = max(eligible, key=lambda c: (c["retrieved"], c["version"]))
    hashes = {}
    # All fresh overlapping imports must agree wherever their date ranges
    # overlap with the chosen export, through the completed market session.
    def scoped(c, low, high):
        return {tuple(r[k] for k in bulk_import.COLUMNS)
                for day, r in c["records"] if low <= day <= high}
    for c in candidates:
        low = max(c["start"], selected["start"])
        high = min(c["end"], selected["end"], as_of)
        if low <= high:
            require(scoped(c, low, high) == scoped(selected, low, high),
                    "Conflicting fresh bulk corporate-action exports; stock review required.")
            hashes.update(c["hashes"])
    for day, row in selected["records"]:
        if selected["start"] <= day <= as_of:
            require(row["SERIES"] == "EQ", "Conflicting security series in bulk export; review required.")
            require(day <= prior_end, "Bulk export reports a new corporate event; full review required.")
    verify_hashes(hashes)
    receipt = {
        "policy": "bulk_attested_incremental_v1",
        "selected_import_version": selected["version"],
        "declared_range_start": str(selected["start"]),
        "declared_range_end": str(selected["end"]),
        "declared_retrieval_date": str(selected["retrieved"]),
        "verified_anchor": str(prior_end),
        "completed_market_session": str(as_of),
        "coverage": "manual_attestation_only_not_independently_verified",
        "source_hashes": hashes,
    }
    return {**selected, "hashes": hashes, "receipt": receipt}


def validate_bulk_action_export(plan, identity, combined, expected, prior_end):
    """Reconcile the overlap against verified base history and new Yahoo rows.

    The previously verified historical action evidence remains linked via
    the immutable parent history. No stock-specific NSE export is fabricated.
    """
    verify_hashes(plan["hashes"])
    start = max(plan["start"], date.fromisoformat(identity["requested_start_date"]))
    end = date.fromisoformat(identity["requested_end_date"])
    require(start <= prior_end and plan["end"] >= end, "Bulk evidence no longer covers required dates.")
    rows = []
    for day, raw in plan["records"]:
        if not start <= day <= end:
            continue
        require(raw["SYMBOL"] == identity["symbol"] and raw["SERIES"] == "EQ",
                "Bulk security identity mismatch.")
        require(day <= prior_end, "Bulk export reports a new corporate event; full review required.")
        event_type, dividend = corporate.classify_purpose(raw["PURPOSE"])
        rows.append({**raw, "ex_date": str(day), "within_history_period": True,
                     "event_type": event_type, "dividend_per_share": dividend})
    frame = pd.DataFrame(rows, columns=[*bulk_import.COLUMNS, "ex_date",
                                       "within_history_period", "event_type", "dividend_per_share"])
    frame["within_history_period"] = frame["within_history_period"].astype(bool)
    if not frame.empty:
        require(frame["COMPANY NAME"].nunique() == 1, "Multiple bulk company names require identity review.")
    history = combined.copy()
    history["trading_date"] = dates(history).map(str)
    history = history.loc[history["trading_date"].between(str(start), str(end))].copy()
    scoped_sessions = {str(d) for d in expected if start <= d <= end}
    require(set(history["trading_date"]) == scoped_sessions, "Bulk reconciliation calendar mismatch.")
    yahoo = corporate.extract_yahoo_actions(history)
    require(not yahoo["trading_date"].gt(str(prior_end)).any(),
            "New Yahoo corporate action requires explicit review.")
    comparison = corporate.reconcile_actions(frame, yahoo, scoped_sessions)
    require(comparison["review_status"].eq("matched_cash_dividend").all(),
            "Bulk export disagrees with preserved history or Yahoo actions; stock review required.")
    verify_hashes(plan["hashes"])
    print(f"Bulk import {plan['version']}: overlap and new-session action validation PASSED")
    print("Prior corporate action evidence retained; independent bulk completeness NOT VERIFIED")


def revalidate_legacy_membership(symbol, base_manifest, acquisition_identity,
                                 expected, hashes, old_digest):
    """The old registry is mutable; verify the original overlap from raw files.

    No old checksum is silently relabelled as current. The old manifest digest,
    old registry digest, reconstructed sessions and each original raw-source
    digest are recorded in the new identity.
    """
    identity = base_manifest["version_identity"]
    recovery_id = identity["recovery_version"]
    rdir, rmanifest, rhashes = manifest_at(
        recovery.OUTPUT_DIR, symbol, recovery_id, "recovery_manifest.json",
        recovery.verify_review,
    )
    recon_id = rmanifest["version_identity"]["reconciliation_version"]
    directory, manifest, output_hashes = manifest_at(
        recon.OUTPUT_DIR, symbol, recon_id, "reconciliation_manifest.json",
        recon.verify_existing,
    )
    ri = manifest["version_identity"]
    require(ri["acquisition_version"] == identity["acquisition_version"],
            "Old reconciliation acquisition mismatch.")
    require(ri["acquisition_identity"] == acquisition_identity,
            "Old reconciliation identity mismatch.")
    require(manifest["summary"]["three_source_matches"] == len(ri["overlap_sessions"]),
            "Prior overlap not verified.")
    recorded_digest = [digest for path, digest in ri["input_hashes"].items()
                       if Path(path).resolve() == recon.MEMBERSHIP_PATH.resolve()]
    require(recorded_digest == [old_digest], "Old registry digest not linked to reconciliation.")
    sources, absent = recon.discover_overlap(acquisition_identity, expected)
    require(sorted(sources) == sorted(ri["overlap_sessions"])
            and sorted(absent) == sorted(ri["missing_provider_sessions"]),
            "Historical provider coverage changed; review required.")
    raw = {}
    for session, path in sources.items():
        matches = [digest for name, digest in ri["input_hashes"].items()
                   if Path(name).resolve() == path.resolve()]
        require(len(matches) == 1 and matches[0] == file_sha256(path),
                f"Prior provider raw source cannot be revalidated: {session}")
        raw[session] = {"path": str(path.resolve()), "sha256": matches[0]}
        hashes[str(path.resolve())] = matches[0]
    hashes.update(rhashes)
    hashes.update(output_hashes)
    verify_hashes(hashes)
    return {
        "old_membership_sha256": old_digest,
        "current_membership_sha256": file_sha256(recon.MEMBERSHIP_PATH),
        "old_reconciliation_version": recon_id,
        "overlap_sources": raw,
        "absent_sessions": absent,
        "validation": "original_raw_sources_and_overlap_revalidated",
    }


def load_base(symbol, prior, candidate, research_start):
    end, forecast_id, fm = prior
    fdir, fm, fh = manifest_at(forecast.OUTPUT_DIR, symbol, forecast_id,
                              "forecast_manifest.json", forecast.verify_existing_forecast)
    feature_id = fm["version_identity"]["feature_version"]
    ftdir, ftm, fth = manifest_at(features.OUTPUT_DIR, symbol, feature_id,
                                 "expanded_feature_manifest.json", features.verify_existing_version)
    fi = ftm["version_identity"]
    require(fi["market_as_of"] == end.isoformat(), "Prior feature date mismatch.")
    base_id = fi["corrected_history_version"]
    directory, cm, hashes = manifest_at(correction.OUTPUT_DIR, symbol, base_id,
                                      "correction_manifest.json", correction.verify_corrected_version)
    ci = cm["version_identity"]
    for flag in ("ohlcv_structural_validation_passed", "trading_calendar_coverage_complete",
                 "historical_corrections_applied", "reported_corporate_actions_reconciled"):
        require(cm[flag] is True, f"Prior corrected history is not verified: {flag}")
    require(cm["adjusted_close_values_imputed"] is False
            and cm["production_forecast_eligible"] is False, "Prior history approval mismatch.")
    # Verify the exact acquisition linked to the original correction chain.
    a_id = ci["acquisition_version"]
    ai, _, ah, expected, _, _, _ = recon.load_acquisition(symbol, a_id)
    # The acquisition module uses ordinary sorted JSON, unlike the compact
    # reconciliation identity. Verify the original acquisition digest exactly.
    require(hashlib.sha256(json.dumps(ai, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            == a_id, "Acquisition version identity mismatch.")
    require(ai["expected_official_isin"] == candidate["official_isin"]
            and ai["global_datafeeds_symbol"] == candidate["provider_symbol"]
            and ai["provider_ticker"] == candidate["yahoo_candidate"],
            "Current security identity differs from historical acquisition.")
    require(ai["requested_start_date"] == research_start.isoformat(),
            "Prior history start differs from the research window.")
    hashes.update(ah)
    hashes.update(fh)
    hashes.update(fth)
    legacy = None
    for name, digest in ci["input_hashes"].items():
        if Path(name).resolve() == recon.MEMBERSHIP_PATH.resolve():
            # This one mutable file is handled separately; all other hashes
            # remain strict, including prior acquisition and recovery outputs.
            require(legacy is None, "Duplicate mutable registry dependency.")
            legacy = digest
        else:
            require(Path(name).is_file() and file_sha256(name) == digest,
                    f"Prior immutable dependency unavailable or changed: {name}")
            hashes[name] = digest
    prior_registry = None
    if legacy is not None:
        prior_registry = revalidate_legacy_membership(
            symbol, cm, ai, expected, hashes, legacy,
        )
    verify_hashes(hashes)

    base = pd.read_parquet(directory / "corrected_history.parquet")
    observed = dates(base).tolist()
    require(observed == days(research_start, end), "Prior history calendar mismatch.")
    require(len(base) == cm["summary"]["corrected_observations"]
            and base["ticker"].eq(symbol).all()
            and base["expected_trading_session"].eq(True).all(), "Prior history identity mismatch.")
    require(base["volume"].gt(0).all() and not base["trading_date"].duplicated().any(),
            "Prior history volume or uniqueness failure.")
    require(set(base.columns) == correction.REQUIRED_HISTORY_COLUMNS |
            set(correction.RECOVERY_METADATA_COLUMNS), "Unexpected corrected history schema.")
    print(f"Verified prior history: {base_id} through {end}; {len(base):,} observations")
    return base_id, cm, base, ai, hashes, prior_registry


def integer_volume(value):
    return bool(np.isfinite(value) and value > 0 and value == np.floor(value))


def assess_new_reference(row, result):
    """Return accepted volume; reject anything except a corroborated Yahoo-only difference."""
    require(result["yahoo_available"] and result["gfd_available"], "Missing three-source evidence.")
    require(result["yahoo_price_match"] and result["gfd_price_match"],
            "Official price comparison failed.")
    require(recon.maximum_price_difference_bps(
        [row[p] for p in FIELDS], [result[f"gfd_{p}"] for p in FIELDS]
    ) <= recon.PRICE_TOLERANCE_BPS, "Yahoo/GFD price comparison failed.")
    require(float(row["dividends"]) == 0 and float(row["stock_splits"]) == 0,
            "New corporate action requires explicit review.")
    yahoo, gfd, nse = (float(row["volume"]), float(result["gfd_volume"]),
                       float(result["official_volume"]))
    require(all(integer_volume(v) for v in [yahoo, gfd, nse]),
            "Invalid equity trading volume.")
    require(result["gfd_volume_match"], "GFD/NSE volume mismatch.")
    if result["yahoo_volume_match"] and recon.volume_matches(yahoo, gfd):
        return int(yahoo), "yahoo_finance"
    require(gfd == nse, "Yahoo disagreement lacks exact official/provider corroboration.")
    return int(nse), "official_nse"


def validate_previous_close(session, identity, previous_close):
    """Require official prior-close continuity; action/basis changes pause the stock."""
    official = recon.nse_bhavcopy.download_bhavcopy(date.fromisoformat(session), force=False)
    require("PrvsClsgPric" in official.columns, "NSE previous-close column unavailable.")
    match = official.loc[
        official["TckrSymb"].astype(str).str.strip().eq(identity["symbol"])
        & official["SctySrs"].astype(str).str.strip().eq("EQ")
        & official["ISIN"].astype(str).str.strip().eq(identity["expected_official_isin"])
    ]
    require(len(match) == 1, "Official prior-close identity cannot be established.")
    value = float(match.iloc[0]["PrvsClsgPric"])
    require(recon.maximum_price_difference_bps([previous_close], [value])
            <= recon.PRICE_TOLERANCE_BPS, "Official previous close indicates a price-basis or action review.")
    return value


def make_append(base, rows):
    extra = pd.DataFrame(rows, columns=base.columns)
    for column in base.columns:
        extra[column] = extra[column].astype(base[column].dtype)
    combined = pd.concat([base, extra], ignore_index=True)
    pd.testing.assert_frame_equal(combined.iloc[:len(base)].reset_index(drop=True),
                                  base.reset_index(drop=True), check_dtype=True, check_exact=True)
    require(combined.dtypes.equals(base.dtypes), "History extension changed schema.")
    require(combined["trading_date"].is_monotonic_increasing
            and combined["trading_date"].is_unique, "History extension chronology failed.")
    return combined


def validate_action_export(source, identity, combined, expected, prior_end):
    """Require an official export retrieved on/after the new completed session."""
    official = corporate.load_official_actions(source, identity)
    require(not (official["ex_date"].gt(prior_end.isoformat())
                 & official["within_history_period"]).any(),
        "Official export contains a new corporate event; full review required.")
    history = combined.copy()
    history["trading_date"] = dates(history).map(str)
    yahoo = corporate.extract_yahoo_actions(history)
    comparison = corporate.reconcile_actions(official, yahoo, set(map(str, expected)))
    require(comparison["review_status"].eq("matched_cash_dividend").all(),
            "Official action export no longer matches preserved historical events.")


def find_existing_append(symbol, base_id, as_of, security_version, action_sha, bulk_receipt=None):
    root = correction.OUTPUT_DIR / symbol
    matches = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not re.fullmatch(r"[0-9a-f]{16}", directory.name):
            continue
        manifest = read_json(directory / "correction_manifest.json")
        identity = manifest["version_identity"]
        if (identity.get("extension_policy") == POLICY
                and identity.get("parent_history_version") == base_id
                and identity.get("market_as_of") == str(as_of)
                and identity.get("security_master_version") == security_version
                and identity.get("corporate_action_source_sha256") == action_sha
                and identity.get("bulk_action_evidence") == bulk_receipt):
            require(version_id(identity) == directory.name, "Extension identity mismatch.")
            correction.verify_corrected_version(directory, identity)
            verify_hashes(identity["input_hashes"])
            matches.append((directory, manifest))
    require(len(matches) <= 1, "Ambiguous existing extension versions.")
    return matches[0] if matches else None


def acquire_incremental_reference(identity, expected_dates):
    """Use the core's strict, latest-session-only Yahoo retry path.

    Return the original acquisition schema plus separate field-level evidence.
    This does not change the initial historical onboarding pathway.
    """
    require(len(expected_dates) >= 2 and expected_dates == sorted(set(expected_dates)),
            "Incremental reference requires an anchor and ordered new sessions.")
    instrument = {"ticker": identity["symbol"], "provider_ticker": identity["provider_ticker"],
                  "instrument_group": "security"}
    sessions = list(map(str, expected_dates))
    retries = []
    history = reference.download_reference_data([instrument], sessions, retries)
    require(history["trading_date"].tolist() == sessions,
            "Incremental reference session coverage mismatch.")
    for field, value in {**instrument, "source": "yahoo_finance"}.items():
        require(history[field].eq(value).all(), f"Incremental reference identity mismatch: {field}")
    acquisition.validate_data(history)
    require(np.isfinite(history[acquisition.NUMERIC_COLUMNS].to_numpy(dtype=float)).all(),
            "Non-finite incremental reference values.")
    require(history["dividends"].ge(0).all() and history["stock_splits"].ge(0).all(),
            "Negative corporate action values require review.")
    require(len(retries) <= 1, "Unexpected number of incremental Yahoo retries.")
    for event in retries:
        require(event["ticker"] == identity["symbol"]
                and event["provider_ticker"] == identity["provider_ticker"]
                and event["trading_date"] == sessions[-1]
                and event["source"] == "yahoo_finance"
                and event["method"] == "single_session_retry"
                and event["previously_available_fields_unchanged"] is True,
                "Unexpected incremental reference retry provenance.")
        fields = event["missing_fields"]
        require(bool(fields) and len(set(fields)) == len(fields)
                and set(fields).issubset({"close", "adj_close"})
                and set(event["recovered_values"]) == set(fields),
                "Unexpected recovered field inventory.")
        require(all(float(history.iloc[-1][f]) == float(event["recovered_values"][f])
                    for f in fields), "Recovered values do not match the Yahoo reference.")
    history = history.copy()
    history["trading_date"] = pd.to_datetime(history["trading_date"]).astype("datetime64[ms]")
    for column in acquisition.SOURCE_COLUMNS:
        history[column] = history[column].astype("string")
    history["price_basis"] = "yahoo_reported_historical_price_basis"
    history["price_basis"] = history["price_basis"].astype("string")
    print(f"Incremental Yahoo reference validated: {len(history)} sessions; {len(retries)} single-session retries")
    return history, retries


def append_history(symbol, candidate, security_version, base_info, as_of,
                   research_start, action_source, protected, bulk_plan=None):
    base_id, cm, base, old_identity, hashes, registry_revalidation = base_info
    prior_end = dates(base).iloc[-1]
    expected_all = days(research_start, as_of)
    needed = [day for day in expected_all if day > prior_end]
    require(bool(needed), "No missing completed sessions.")
    action_sha = file_sha256(action_source)
    bulk_receipt = bulk_plan["receipt"] if bulk_plan is not None else None
    if bulk_plan is not None:
        require(action_source == bulk_plan["raw"] and action_sha == bulk_plan["raw_sha"],
                "Bulk action source identity changed.")
        verify_hashes(bulk_plan["hashes"])
    existing = find_existing_append(symbol, base_id, as_of, security_version, action_sha, bulk_receipt)
    if existing:
        directory, manifest = existing
        saved = pd.read_parquet(directory / "corrected_history.parquet")
        pd.testing.assert_frame_equal(saved.iloc[:len(base)].reset_index(drop=True),
                                      base.reset_index(drop=True), check_dtype=True, check_exact=True)
        require(dates(saved).tolist() == expected_all, "Existing extension calendar mismatch.")
        print("Duplicate incremental download and correction: PREVENTED")
        return directory.name

    identity = dict(old_identity)
    identity["requested_end_date"] = str(as_of)
    identity["security_master_version"] = security_version
    # Download the prior closing session as an independent continuity anchor
    # plus the missing interval, never the complete research history.
    require(as_of <= acquisition.get_cutoff_date(), "Market version exceeds acquisition cutoff.")
    history, reference_retries = acquire_incremental_reference(identity, [prior_end, *needed])
    retry_by_date = {event["trading_date"]: event for event in reference_retries}
    require(dates(history).tolist() == [prior_end, *needed],
            "Incremental Yahoo history has a missing or unexpected session.")
    anchor = history.iloc[0]
    previous = base.iloc[-1]
    require(recon.maximum_price_difference_bps([anchor[p] for p in FIELDS],
                                               [previous[p] for p in FIELDS])
            <= recon.PRICE_TOLERANCE_BPS, "Yahoo anchor price basis changed.")
    require(float(anchor["dividends"]) == float(previous["dividends"])
            and float(anchor["stock_splits"]) == float(previous["stock_splits"]),
            "Yahoo anchor action values changed.")
    require(np.isfinite(float(previous["adj_close"]))
            and recon.maximum_price_difference_bps([anchor["adj_close"]], [previous["adj_close"]])
            <= recon.PRICE_TOLERANCE_BPS, "Yahoo adjusted-close anchor changed; full review required.")

    # Registry membership is mutable. Store its digest as contemporaneous
    # evidence, not as a dependency that invalidates an immutable extension.
    membership_digest = file_sha256(recon.MEMBERSHIP_PATH)
    expected_new = set(map(str, needed))
    sources, absent = recon.discover_overlap(identity, expected_new)
    require(not absent and set(sources) == expected_new, "Missing daily Global Datafeeds coverage.")
    source_digests = {session: file_sha256(path) for session, path in sources.items()}
    require(file_sha256(recon.MEMBERSHIP_PATH) == membership_digest,
            "Provider registry changed during source discovery.")
    history = history.copy()
    history["trading_date"] = dates(history).map(str)
    rows, audit = [], []
    previous_close = float(previous["close"])
    for session in sorted(sources):
        row = history.loc[history["trading_date"].eq(session)].iloc[0]
        result = recon.reconcile_session(session, identity, history, sources)
        require(result["gfd_source_sha256"] == source_digests[session],
                "Global Datafeeds source changed during new-session verification.")
        volume, volume_source = assess_new_reference(row, result)
        prior_close = validate_previous_close(session, identity, previous_close)
        result["official_previous_close"] = prior_close
        result["previous_preserved_close"] = previous_close
        result["accepted_volume"] = volume
        result["accepted_volume_source"] = volume_source
        result["operation"] = "append_new_verified_session"
        result["corporate_action_source_sha256"] = action_sha
        result["gfd_source_file"] = str(sources[session].resolve())
        result["yahoo_adj_close"] = float(row["adj_close"])
        result["yahoo_dividends"] = float(row["dividends"])
        result["yahoo_stock_splits"] = float(row["stock_splits"])
        event = retry_by_date.get(session)
        result["yahoo_reference_single_session_retry"] = event is not None
        result["yahoo_reference_retry_evidence"] = json.dumps(event, sort_keys=True) if event else ""
        audit.append(result)
        new = row.to_dict()
        new.update({
            "trading_date": pd.Timestamp(session),
            "volume": volume,
            "expected_trading_session": True,
            "is_recovered": False,
            "recovery_reason": "",
            "official_isin": result["official_isin"],
            "official_source_file": result["official_source_file"],
            "official_source_sha256": result["official_source_sha256"],
            "adjusted_close_status": "original_provider_value",
        })
        require(set(new) == set(base.columns), "New observation schema mismatch.")
        rows.append(new)
        hashes[str(sources[session].resolve())] = result["gfd_source_sha256"]
        hashes[result["official_source_file"]] = result["official_source_sha256"]
        previous_close = float(row["close"])
    combined = make_append(base, rows)
    require(dates(combined).tolist() == expected_all, "Full extended calendar mismatch.")
    if bulk_plan is None:
        validate_action_export(action_source, identity, combined, expected_all, prior_end)
    else:
        validate_bulk_action_export(bulk_plan, identity, combined, expected_all, prior_end)
        hashes.update(bulk_plan["hashes"])
    hashes[str(action_source)] = action_sha
    # Current security identity evidence is content-addressed.
    security_dir = readiness.security_master.OUTPUT_DIR / security_version
    for path in [security_dir / "security_master_manifest.json",
                 security_dir / "candidate_identity.csv"]:
        hashes[str(path)] = file_sha256(path)
    verify_hashes(hashes)
    require(file_sha256(recon.MEMBERSHIP_PATH) == membership_digest,
            "Provider registry changed during extension.")
    daily_update.verify_protected_hashes(protected)

    audit_frame = pd.DataFrame(audit)
    audit_bytes = audit_frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    identity_out = {
        "schema_version": 3,
        "symbol": symbol,
        "extension_policy": POLICY,
        "parent_history_version": base_id,
        "acquisition_version": cm["version_identity"]["acquisition_version"],
        "market_as_of": str(as_of),
        "prior_market_as_of": str(prior_end),
        "security_master_version": security_version,
        "corporate_action_source_sha256": action_sha,
        "contemporaneous_membership_sha256": membership_digest,
        "legacy_membership_revalidation": registry_revalidation,
        "appended_sessions": list(map(str, needed)),
        "extension_evidence_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "yahoo_reference_recovery": {
            "policy": "core_single_session_close_retry_v1",
            "single_session_retry_count": len(reference_retries),
            "single_session_retries": reference_retries,
        },
        "input_hashes": hashes,
        "publication_scope": "experimental_corrected_ohlcv",
    }
    if bulk_receipt is not None:
        identity_out["bulk_action_evidence"] = bulk_receipt
    identifier = version_id(identity_out)
    directory = correction.OUTPUT_DIR / symbol / identifier
    require(not directory.exists(), "Extension version already exists.")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ex_", dir=directory.parent) as tmp:
        staging = Path(tmp) / "publish"
        staging.mkdir()
        parquet = staging / "corrected_history.parquet"
        combined.to_parquet(parquet, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(parquet), combined,
                                      check_dtype=True, check_exact=True)
        log = staging / "correction_log.csv"
        log.write_bytes(audit_bytes)
        manifest = {
            "version_identity": identity_out,
            "version_id": identifier,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "corrected_observations": len(combined),
                "previous_observations_preserved": len(base),
                "new_observations": len(rows),
                "expected_trading_sessions": len(expected_all),
                "recovered_observations": int(combined["is_recovered"].sum()),
                "remaining_zero_volume_sessions": int(combined["volume"].eq(0).sum()),
                "missing_adjusted_close_values": int(combined["adj_close"].isna().sum()),
                "authority_volume_substitutions": int(audit_frame["accepted_volume_source"].eq("official_nse").sum()),
                "yahoo_reference_single_session_retries": len(reference_retries),
            },
            "output_hashes": {"corrected_history.parquet": file_sha256(parquet),
                              "correction_log.csv": file_sha256(log)},
            "ohlcv_structural_validation_passed": True,
            "trading_calendar_coverage_complete": True,
            "reported_corporate_actions_reconciled": True,
            "full_historical_price_basis_verified": False,
            "independent_action_export_completeness_verified": False,
            "historical_corrections_applied": True,  # legacy loader completion flag
            "previous_history_exactly_preserved": True,
            "historical_prices_or_volumes_replaced": False,
            "adjusted_close_values_imputed": False,
            "feature_readiness_verified": False,
            "model_validation_completed": False,
            "production_forecast_eligible": False,
            "live_forecasting_enabled": False,
        }
        write_json(staging / "correction_manifest.json", manifest)
        verify_hashes(hashes)
        daily_update.verify_protected_hashes(protected)
        require(file_sha256(recon.MEMBERSHIP_PATH) == membership_digest,
                "Provider registry changed before publication.")
        require(not directory.exists(), "Concurrent extension publication.")
        staging.rename(directory)
    correction.verify_corrected_version(directory, identity_out)
    print(f"Incremental history version: {identifier}")
    print(f"Previous historical observations preserved exactly: {len(base):,}")
    print(f"New trading sessions appended: {len(rows)}")
    return identifier


def update_downstream(symbol, candidate, history_id, as_of, target):
    records = []
    protected = {}
    forecast.protect_existing_forecasts(protected)
    args = ["--symbol", symbol]
    feature_id, fm = onboarding.resolve_stage(
        onboarding.FEATURES, symbol,
        {"corrected_history_version": history_id, "market_as_of": str(as_of)},
        [*args, "--history-version", history_id, "--market-as-of", str(as_of)],
        True, records, protected,
    )
    for field in ["original_feature_values_preserved", "future_truncation_validation_passed",
                  "market_context_alignment_passed", "latest_feature_contract_passed",
                  "frozen_preprocessing_validation_passed"]:
        require(fm[field] is True, f"Feature check failed: {field}")
    eval_id, em = onboarding.resolve_stage(
        onboarding.EVALUATION, symbol, {"expanded_feature_version": feature_id},
        [*args, "--feature-version", feature_id], True, records, protected,
    )
    require(em["chronology_validation_passed"] is True
            and em["unseen_training_universe_verified"] is True
            and int(em["observations_evaluated"]) > 0, "Evaluation gate failed.")
    model_hash = em["version_identity"]["model_bundle_sha256"]
    forecast_id, fm = onboarding.resolve_stage(
        onboarding.FORECAST, symbol,
        {"feature_version": feature_id, "evaluation_version": eval_id,
         "data_as_of": str(as_of), "forecast_session": str(target),
         "model_bundle_sha256": model_hash},
        [*args, "--feature-version", feature_id, "--evaluation-version", eval_id],
        True, records, protected,
    )
    require(fm["prospective_forecast"] is False
            and fm["prospective_performance_eligible"] is False, "Unexpected prospective approval.")
    row, identifier, status = dispatcher.load_verified_expanded(candidate, as_of, target)
    require(row is not None and identifier == forecast_id and status == "verified",
            "Updated forecast failed dispatcher verification.")
    verify_hashes(protected)
    return forecast_id


def capture_protected():
    result = daily_update.capture_protected_hashes()
    for root in [acquisition.OUTPUT_DIR, recon.OUTPUT_DIR, recovery.OUTPUT_DIR,
                 corporate.OUTPUT_DIR, correction.OUTPUT_DIR, features.OUTPUT_DIR,
                 evaluation.OUTPUT_DIR, forecast.OUTPUT_DIR, corporate.RAW_DIR, bulk_import.ROOT]:
        if root.exists():
            for path in root.rglob("*"):
                if path.is_file():
                    result[path] = file_sha256(path)
    if manager.DATABASE_PATH.is_file():
        result[manager.DATABASE_PATH] = file_sha256(manager.DATABASE_PATH)
    return result


def run(snapshot_date, execute=False, symbols=None):
    candidates, security_version = readiness.load_current_security_master(snapshot_date)
    market = readiness.inspect_market_history()
    as_of = pd.Timestamp(market["latest_market_date"]).date()
    require(as_of == pd.Timestamp(market["expected_market_date"]).date(), "Verified market data is stale.")
    research_start = pd.Timestamp(market["research_start"]).date()
    target = pd.Timestamp(next_trading_session(as_of)).date()
    inventory = readiness.build_readiness_inventory(candidates, market)
    saved = manager.read_watchlist(manager.DATABASE_PATH) if manager.DATABASE_PATH.is_file() else pd.DataFrame(columns=["symbol", "provider_symbol"])
    selected = list(dict.fromkeys(symbols or saved["symbol"].tolist()))
    require(set(selected).issubset(set(saved["symbol"])), "Only saved watchlist stocks may be maintained.")
    today = datetime.now(daily_update.preflight.MARKET_TIMEZONE).date()
    results = []
    protected = capture_protected()
    for symbol in selected:
        dispatcher.validate_symbol_path(symbol)
        heading(f"EXPANDED UPDATE: {symbol}")
        status, message, identifier = "", "", ""
        try:
            group = inventory.loc[inventory["symbol"].eq(symbol)]
            require(len(group) == 1, "Saved symbol missing or ambiguous.")
            candidate = group.iloc[0].to_dict()
            saved_provider = saved.loc[saved["symbol"].eq(symbol), "provider_symbol"].iloc[0]
            require(saved_provider == candidate["provider_symbol"], "Saved provider mapping changed.")
            if candidate["research_pilot_member"]:
                status, message = "pilot_skipped", "Handled by core daily pipeline."
            elif candidate["readiness_status"] != "historical_data_acquisition_required":
                status, message = "not_eligible", candidate["readiness_status"]
            else:
                row, identifier, current = dispatcher.load_verified_expanded(candidate, as_of, target)
                if row is not None and current == "verified":
                    status, message = "already_current", "Existing experimental forecast verified."
                else:
                    prior = choose_prior_forecast(symbol, as_of)
                    if prior is None:
                        status, message = "onboarding_required", "No completed prior expanded forecast."
                    else:
                        base = load_base(symbol, prior, candidate, research_start)
                        missing = [d for d in days(prior[0], as_of) if d > prior[0]]
                        bulk_plan = bulk_action_source(symbol, prior[0], as_of, today)
                        source = (bulk_plan["raw"] if bulk_plan is not None
                                  else action_source_candidates(symbol, as_of, today))
                        if bulk_plan is not None:
                            # Check the historical overlap before downloading new data.
                            base_identity = dict(base[3])
                            base_identity["requested_end_date"] = str(prior[0])
                            validate_bulk_action_export(
                                bulk_plan, base_identity, base[2],
                                days(research_start, prior[0]), prior[0],
                            )
                            print(f"Bulk action evidence: {bulk_plan['version']} (manual scope attestation)")
                        print(f"Missing verified sessions: {', '.join(map(str, missing))}")
                        print(f"Current corporate-action export: {source or 'NOT AVAILABLE'}")
                        if source is None:
                            status, message = "corporate_action_source_required", (
                                "No official export retrieved on or after the latest completed session. "
                                "Existing history preserved; import a current bulk CSV covering all missing dates or a full stock-specific export.")
                        elif not execute:
                            status, message = "ready_to_update", "All planning gates passed; no downloads or publication performed."
                        else:
                            history_id = append_history(symbol, candidate, security_version,
                                                        base, as_of, research_start, source, protected, bulk_plan)
                            identifier = update_downstream(symbol, candidate, history_id, as_of, target)
                            status, message = "updated", "Verified historical demonstration refreshed (not prospective)."
        except Exception as exc:
            status, message = "review_required", f"{type(exc).__name__}: {exc}"
            print(f"Stock update paused: {message}")
        finally:
            # Integrity failures are never treated as ordinary per-stock exceptions.
            daily_update.verify_protected_hashes(protected)
            if execute:
                protected = capture_protected()
        results.append({"symbol": symbol, "status": status, "forecast_version": identifier or "", "message": message})
        print(f"{symbol}: {status} — {message}")
    frame = pd.DataFrame(results, columns=["symbol", "status", "forecast_version", "message"])
    heading("EXPANDED DAILY UPDATE SUMMARY")
    print(frame.to_string(index=False))
    if not frame.empty:
        print(frame["status"].value_counts().to_string())
    print(f"Market version: {as_of}")
    print(f"Target session: {target}")
    print("Original history and forecasts: UNCHANGED")
    print("Prospective forecast registration: NOT PERFORMED")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")
    print("Live forecasting: DISABLED")
    return frame


def run_bulk_self_tests():
    import csv
    today = date(2026, 12, 31)
    prior = date(2026, 12, 28)
    end = date(2026, 12, 30)
    expected = [date(2026, 12, d) for d in (24, 28, 29, 30)]
    identity = {"symbol": "TEST", "requested_start_date": "2026-12-24",
                "requested_end_date": str(end)}
    history = pd.DataFrame({"trading_date": pd.to_datetime(expected),
                            "dividends": [2.0, 0.0, 0.0, 0.0],
                            "stock_splits": [0.0, 0.0, 0.0, 0.0]})
    row = ["TEST", "Test Ltd", "EQ", "Dividend - Rs 2 Per Share", "2",
           "24-Dec-2026", "24-Dec-2026", "-", "-"]
    other = ["OTHER", "Other Ltd", "EQ", "Bonus 1:1", "2",
             "29-Dec-2026", "29-Dec-2026", "-", "-"]

    def reject(action, contains=None):
        try:
            action()
        except (ValueError, RuntimeError, OSError) as exc:
            require(contains is None or contains in str(exc),
                    f"Unexpected rejection: {exc}")
        else:
            raise AssertionError("Unsafe bulk evidence accepted.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "CF-CA-equities-24-12-2026-to-30-12-2026.csv"
        def publish(rows, root, name=raw.name, retrieved=today):
            path = tmp / name
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(bulk_import.COLUMNS)
                writer.writerows(rows)
            _, dest, _ = bulk_import.import_csv(path, retrieved, len(rows), True, True, root, today)
            return dest
        root = tmp / "normal"
        dest = publish([row, other], root)
        plan = bulk_action_source("TEST", prior, end, today, root)
        require(plan is not None and len(plan["hashes"]) == 2, "Bulk evidence selection failed.")
        validate_bulk_action_export(plan, identity, history, expected, prior)
        # A symbol absent from the manually attested export still requires
        # clean Yahoo action fields in the full overlap and the new sessions.
        empty = bulk_action_source("ABSENT", prior, end, today, root)
        empty_identity = {**identity, "symbol": "ABSENT"}
        clean = history.assign(dividends=0.0)
        validate_bulk_action_export(empty, empty_identity, clean, expected, prior)
        reject(lambda: validate_bulk_action_export(empty, empty_identity, history, expected, prior),
               "disagrees")
        reject(lambda: validate_bulk_action_export(plan, identity, clean, expected, prior), "disagrees")
        reject(lambda: validate_bulk_action_export(plan, identity,
               history.assign(dividends=[2.0, 0.0, 0.0, 1.0]), expected, prior),
               "New Yahoo")
        # A wider fresh export disagrees with a second fresh export.
        publish([other], root)
        reject(lambda: bulk_action_source("TEST", prior, end, today, root), "Conflicting")
        recent = tmp / "incomplete"
        publish([other], recent, "CF-CA-equities-29-12-2026-to-30-12-2026.csv")
        reject(lambda: bulk_action_source("TEST", prior, end, today, recent), "full anchor")
        stale = tmp / "stale"
        publish([], stale, "CF-CA-equities-24-12-2026-to-29-12-2026.csv",
                date(2026, 12, 29))
        require(bulk_action_source("TEST", prior, end, today, stale) is None, "Stale CSV accepted.")
        event = tmp / "event"
        publish([row[:5] + ["29-Dec-2026", "29-Dec-2026", "-", "-"]], event)
        reject(lambda: bulk_action_source("TEST", prior, end, today, event), "new corporate event")
        series = tmp / "series"
        publish([row[:2] + ["BE"] + row[3:]], series)
        reject(lambda: bulk_action_source("TEST", prior, end, today, series), "security series")
        # Tampering must fail even if the original file still exists.
        (dest / raw.name).write_bytes(b"tampered")
        reject(lambda: bulk_action_source("TEST", prior, end, today, root))
    print("Bulk coverage, source hashes, overlap reconciliation and per-stock isolation: PASSED")
    print("Stale, incomplete, conflicting, action-bearing and tampered bulk evidence rejection: PASSED")


def run_incremental_reference_self_tests():
    from unittest.mock import patch

    identity = {"symbol": "TEST", "provider_ticker": "TEST.NS"}
    expected = [date(2026, 12, 29), date(2026, 12, 30)]
    full = pd.DataFrame([
        {"ticker": "TEST", "provider_ticker": "TEST.NS", "trading_date": str(day),
         "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0,
         "adj_close": 101.0, "volume": 1000, "dividends": 0.0, "stock_splits": 0.0,
         "instrument_group": "security", "source": "yahoo_finance"} for day in expected
    ])
    incomplete = full.copy()
    incomplete.loc[1, ["close", "adj_close"]] = np.nan

    def attempt(first, second=None):
        responses = [first] if second is None else [first, second]
        with patch.object(reference, "download_history", side_effect=responses) as downloader, \
             patch.object(reference, "standardize_data", side_effect=lambda raw, instrument: raw.copy()):
            frame, events = acquire_incremental_reference(identity, expected)
            return frame, events, downloader.call_count

    recovered, events, calls = attempt(incomplete, full.iloc[[1]].copy())
    require(calls == 2 and len(events) == 1, "Incremental single-session retry was not recorded.")
    require(events[0]["missing_fields"] == ["close", "adj_close"]
            and recovered.iloc[1]["close"] == 101.0
            and recovered.iloc[1]["adj_close"] == 101.0, "Incorrect recovered values.")
    require(recovered.iloc[0]["close"] == full.iloc[0]["close"]
            and recovered.iloc[0]["volume"] == full.iloc[0]["volume"],
            "Anchor values changed during retry.")
    direct, events, calls = attempt(full)
    require(calls == 1 and not events, "Complete reference triggered unnecessary retry.")
    pd.testing.assert_frame_equal(recovered, direct, check_exact=True)
    conflict = full.iloc[[1]].copy()
    conflict["volume"] = 1001
    bad_anchor = full.copy()
    bad_anchor.loc[0, "close"] = np.nan
    bad_field = full.copy()
    bad_field.loc[1, "open"] = np.nan
    for first, second in [(incomplete, conflict), (bad_anchor, None), (bad_field, None),
                          (incomplete, incomplete.iloc[[1]].copy())]:
        try:
            attempt(first, second)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("Unsafe incremental reference retry accepted.")
    print("Shared Yahoo recovery routing, direct path, field provenance and anchor preservation: PASSED")
    print("Incremental reference conflict, incomplete retry and unsupported missing field rejection: PASSED")


def run_self_tests():
    row = {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
           "volume": 1100, "dividends": 0.0, "stock_splits": 0.0}
    evidence = {"yahoo_available": True, "gfd_available": True, "yahoo_price_match": True,
                "gfd_price_match": True, "gfd_volume_match": True, "yahoo_volume_match": False,
                "gfd_volume": 1000, "official_volume": 1000,
                **{f"gfd_{field}": row[field] for field in FIELDS}}
    require(assess_new_reference(row, evidence) == (1000, "official_nse"), "Exact volume policy failed.")
    for overrides in [{"official_volume": 999}, {"gfd_price_match": False},
                      {"gfd_available": False}, {"gfd_volume": 0}]:
        try:
            assess_new_reference(row, {**evidence, **overrides})
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"Unsafe reference accepted: {overrides}")
    try:
        assess_new_reference({**row, "dividends": 1}, evidence)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Corporate action accepted.")
    require(assess_new_reference({**row, "volume": 1000},
                                  {**evidence, "yahoo_volume_match": True}) == (1000, "yahoo_finance"),
            "Normal source path failed.")
    print("NSE/GFD exact-volume policy and rejection safeguards: PASSED")
    base = pd.DataFrame({"trading_date": pd.to_datetime(["2026-12-24"]), "volume": pd.Series([1000], dtype="int64")})
    appended = make_append(base, [{"trading_date": pd.Timestamp("2026-12-28"), "volume": 900}])
    require(len(appended) == 2 and appended.iloc[0]["volume"] == 1000, "Prefix append failed.")
    print("Immutable historical prefix: PASSED")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "CF-CA-equities-M&M-27-Dec-2026.csv").write_text("old")
        (root / "CF-CA-equities-M&M-30-Dec-2026.csv").write_text("future")
        require(action_source_candidates("M&M", date(2026,12,28), date(2026,12,29), root) is None,
                "Stale or future export accepted.")
        fresh = root / "CF-CA-equities-M&M-28-Dec-2026.csv"
        fresh.write_text("current")
        require(action_source_candidates("M&M", date(2026,12,28), date(2026,12,29), root) == fresh.resolve(),
                "Current action export not selected.")
    print("Corporate action export retrieval-date gate: PASSED")
    run_bulk_self_tests()
    run_incremental_reference_self_tests()
    print("EXPANDED DAILY UPDATE SELF-TESTS: PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-date", type=date.fromisoformat)
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        require(not args.execute, "Self-test cannot be combined with execution.")
        run_self_tests()
        return
    require(args.snapshot_date is not None, "Supply --snapshot-date.")
    if args.execute:
        daily_update.acquire_lock()
        try:
            result = run(args.snapshot_date, True, args.symbols)
            if not result["status"].isin(["updated", "already_current", "pilot_skipped"]).all():
                print("EXPANDED DAILY UPDATE: PARTIAL — see per-stock statuses.")
                raise SystemExit(2)
            print("EXPANDED DAILY UPDATE: PASSED")
        finally:
            daily_update.LOCK_PATH.unlink(missing_ok=True)
            print("Exclusive execution lock: RELEASED")
    else:
        run(args.snapshot_date, False, args.symbols)
        print("EXPANDED DAILY UPDATE DRY RUN: COMPLETE")


if __name__ == "__main__":
    main()
