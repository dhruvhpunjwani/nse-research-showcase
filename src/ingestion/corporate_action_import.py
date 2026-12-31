"""Read-only-by-default import of manually downloaded NSE bulk action CSVs.

A manual scope attestation is NOT independent exchange authentication or a
proof of completeness. This module does not update histories or forecasts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/raw/nse/corporate_actions_bulk"
POLICY = "nse_bulk_manual_equity_v1"
FILENAME = re.compile(r"CF-CA-equities-(\d{2}-\d{2}-\d{4})-to-(\d{2}-\d{2}-\d{4})\.csv", re.I)
COLUMNS = (
    "SYMBOL", "COMPANY NAME", "SERIES", "PURPOSE", "FACE VALUE",
    "EX-DATE", "RECORD DATE", "BOOK CLOSURE START DATE", "BOOK CLOSURE END DATE",
)
MAX_BYTES = 32 * 1024 * 1024
IST = timezone(timedelta(hours=5, minutes=30))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def parse_filename(name):
    match = FILENAME.fullmatch(name)
    require(match is not None, "Use the original NSE bulk CSV filename (date-range export).")
    start, end = (datetime.strptime(x, "%d-%m-%Y").date() for x in match.groups())
    require(start <= end, "Invalid date range in filename.")
    return start, end


def read_payload(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    require(0 < len(data) <= MAX_BYTES, "Empty or oversize CSV.")
    return data


def inspect_payload(data, start, end, expected_rows):
    require(type(expected_rows) is int and expected_rows >= 0, "Invalid declared row count.")
    require(0 < len(data) <= MAX_BYTES, "Empty or oversize CSV.")
    content = data.decode("utf-8-sig", errors="strict")
    require("\x00" not in content, "NUL byte in CSV.")
    reader = csv.reader(io.StringIO(content, newline=""), strict=True)
    header = next(reader, None)
    require(header is not None and tuple(x.strip().upper() for x in header) == COLUMNS,
            "Unexpected NSE CSV header or column ordering.")
    rows, seen = [], set()
    for number, fields in enumerate(reader, 2):
        require(len(fields) == len(COLUMNS), f"Malformed CSV record {number}.")
        values = tuple(value.strip() for value in fields)
        require(values not in seen, f"Duplicate CSV record {number}.")
        seen.add(values)
        row = dict(zip(COLUMNS, values))
        require(all(row[c] not in ("", "-") for c in ("SYMBOL", "COMPANY NAME", "SERIES", "PURPOSE")),
                f"Missing mandatory identity or purpose at record {number}.")
        require(re.fullmatch(r"[A-Z0-9&._-]+", row["SYMBOL"]) is not None,
                f"Unexpected symbol format at record {number}.")
        require(re.fullmatch(r"[A-Z0-9]+", row["SERIES"]) is not None,
                f"Unexpected series format at record {number}.")
        ex_date = datetime.strptime(row["EX-DATE"], "%d-%b-%Y").date()
        require(start <= ex_date <= end, f"Ex-date outside declared range at record {number}.")
        for field in COLUMNS[6:]:
            if row[field] not in ("", "-"):
                datetime.strptime(row[field], "%d-%b-%Y")
        rows.append(row)
    require(len(rows) == expected_rows, "CSV record count differs from declared NSE screen total.")
    counts = dict(sorted(Counter(row["SERIES"] for row in rows).items()))
    return rows, {
        "records": len(rows), "series_counts": counts,
        "eq_records": counts.get("EQ", 0),
        "non_eq_records": len(rows) - counts.get("EQ", 0),
    }


def build_manifest(name, data, retrieved_on, expected_rows, confirm_scope, today):
    require(confirm_scope is True, "Confirm the original unfiltered Equity date-range export and screen record count.")
    start, end = parse_filename(name)
    require(start <= end <= retrieved_on <= today, "Date range/retrieval date is inconsistent or future-dated.")
    rows, summary = inspect_payload(data, start, end, expected_rows)
    identity = {
        "policy": POLICY,
        "original_filename": name,
        "sha256": sha(data),
        "size_bytes": len(data),
        "range_start": str(start),
        "range_end": str(end),
        "declared_retrieval_date": str(retrieved_on),
        "declared_screen_record_count": expected_rows,
        "scope": "user_attested_nse_equity_all_symbols_all_purposes_date_range",
        "coverage": "manual_attestation_only_not_independently_verified",
    }
    identifier = sha(json_bytes(identity))[:24]
    return {"version_id": identifier, "identity": identity, "summary": summary}, rows


def verify_import(directory, today=None):
    """Return verified manifest and records; never trust an edited manifest."""
    directory = Path(directory)
    today = today or datetime.now(IST).date()
    manifest = json.loads((directory / "manifest.json").read_bytes())
    identity = manifest["identity"]
    name = identity["original_filename"]
    parse_filename(name)
    require(directory.name == manifest["version_id"], "Import directory identity mismatch.")
    data = read_payload(directory / name)
    rebuilt, rows = build_manifest(
        name, data, date.fromisoformat(identity["declared_retrieval_date"]),
        identity["declared_screen_record_count"], True, today,
    )
    require(rebuilt == manifest, "Import metadata or raw checksum mismatch.")
    require({p.name for p in directory.iterdir()} == {"manifest.json", name},
            "Unexpected files in immutable import directory.")
    return manifest, rows


def import_csv(source, retrieved_on, expected_rows, confirm_scope=False,
               execute=False, root=ROOT, today=None):
    today = today or datetime.now(IST).date()
    source = Path(source)
    data = read_payload(source)
    manifest, _ = build_manifest(source.name, data, retrieved_on, expected_rows, confirm_scope, today)
    destination = Path(root) / manifest["version_id"]

    if destination.exists():
        existing, _ = verify_import(destination, today)
        require(existing == manifest, "Conflicting import identity.")
        status = "already_imported"
    elif not execute:
        status = "ready_to_import"
    else:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".staging-", dir=root) as temp:
            staged = Path(temp) / manifest["version_id"]
            staged.mkdir()
            (staged / source.name).write_bytes(data)
            (staged / "manifest.json").write_bytes(json_bytes(manifest))
            verify_import(staged, today)
            require(read_payload(source) == data, "Source changed during import.")
            try:
                # A populated destination cannot be replaced by os.rename.
                os.rename(staged, destination)
                status = "imported"
            except OSError:
                if not destination.is_dir():
                    raise
                existing, _ = verify_import(destination, today)
                require(existing == manifest, "Conflicting concurrent import.")
                status = "already_imported"
        verify_import(destination, today)
    require(read_payload(source) == data, "Selected file changed during inspection.")
    return status, destination, manifest


def self_test():
    today = date(2026, 12, 31)
    start, end = date(2026, 12, 24), date(2026, 12, 30)
    row = ["TEST", "Test Ltd", "EQ", "Dividend - Rs 2", "2",
           "29-Dec-2026", "29-Dec-2026", "-", "-"]
    non_eq = ["TESTGS", "Synthetic Test", "GS", "Interest Payment", "100",
              "24-Dec-2026", "24-Dec-2026", "-", "-"]

    def payload(records, header=COLUMNS):
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(header)
        writer.writerows(records)
        return buffer.getvalue().encode("utf-8-sig")

    def reject(action):
        try:
            action()
        except (ValueError, csv.Error, UnicodeError):
            return
        raise AssertionError("Unsafe input accepted.")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "imports"
        source = Path(tmp) / "CF-CA-equities-24-12-2026-to-30-12-2026.csv"
        raw = payload([row, non_eq])
        source.write_bytes(raw)
        status, dest, manifest = import_csv(source, today, 2, True, False, root, today)
        assert status == "ready_to_import" and not root.exists()
        assert manifest["summary"]["eq_records"] == 1
        assert manifest["summary"]["non_eq_records"] == 1
        reject(lambda: import_csv(source, today, 2, False, True, root, today))
        reject(lambda: import_csv(source, today, 1, True, True, root, today))
        reject(lambda: import_csv(source, end - timedelta(days=1), 2, True, True, root, today))
        reject(lambda: import_csv(source, today + timedelta(days=1), 2, True, True, root, today))
        reject(lambda: inspect_payload(payload([row, row]), start, end, 2))
        reject(lambda: inspect_payload(payload([row[:-1]]), start, end, 1))
        reject(lambda: inspect_payload(payload([row], COLUMNS[:-1]), start, end, 1))
        reject(lambda: inspect_payload(payload([row[:5] + ["31-Dec-2026"] + row[6:]]), start, end, 1))
        assert inspect_payload(payload([]), start, end, 0)[1]["records"] == 0
        assert not root.exists()
        status, dest, manifest = import_csv(source, today, 2, True, True, root, today)
        assert status == "imported" and (dest / source.name).read_bytes() == raw
        assert import_csv(source, today, 2, True, True, root, today)[0] == "already_imported"
        assert source.read_bytes() == raw
        (dest / source.name).write_bytes(payload([row]))
        reject(lambda: verify_import(dest, today))
        reject(lambda: import_csv(source, today, 2, True, True, root, today))
    print("Schema, range, date, record count and scope: PASSED")
    print("EQ and non-EQ preservation; header-only zero-record export: PASSED")
    print("Dry run, immutable publication, duplicate and tamper protection: PASSED")
    print("CORPORATE ACTION IMPORT SELF-TESTS: PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--retrieved-on", type=date.fromisoformat)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--confirm-scope", action="store_true",
                        help="Attest original Equity export, no symbol/purpose filters, all records included, date range and count checked.")
    parser.add_argument("--execute", action="store_true", help="Publish immutable raw evidence. Default is dry run.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.source is None or args.retrieved_on is None or args.expected_rows is None:
        parser.error("source, --retrieved-on and --expected-rows are required")
    try:
        status, dest, manifest = import_csv(
            args.source, args.retrieved_on, args.expected_rows, args.confirm_scope, args.execute,
        )
    except (OSError, ValueError, csv.Error, KeyError, TypeError) as exc:
        parser.exit(1, f"CORPORATE ACTION IMPORT REJECTED: {exc}\n")
    print("Import status:", status)
    print("Execution mode:", "EXECUTE" if args.execute else "DRY RUN")
    print(json.dumps(manifest, indent=2))
    print("Archive destination:", dest)
    print("Original selected CSV: UNCHANGED")
    print("Coverage: MANUALLY ATTESTED; NOT INDEPENDENTLY VERIFIED")
    print("Market history, models and forecasts: NOT MODIFIED")
    print("CORPORATE ACTION IMPORT: COMPLETE")


if __name__ == "__main__":
    main()
