"""Local-only import of one combined or two separate Global Datafeeds ZIPs.

No email access, credentials, provider API, or network access is used here.
The normal daily controller handles subsequent extraction and reconciliation.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import stat
import tempfile
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile, ZipInfo, BadZipFile

MAX_INNER_BYTES = 32 * 1024 * 1024
MAX_INPUT_BYTES = 2 * MAX_INNER_BYTES + 1024 * 1024
MAX_CSV_BYTES = 128 * 1024 * 1024
GROUPS = {"STOCK", "INDICES"}
NAME = re.compile(r"GFDLCM_(STOCK|INDICES)_(\d{8})\.(zip|csv)", re.IGNORECASE)
OUTER_DATE = re.compile(r"\d{2}\.\d{2}\.\d{4}")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_file(path, maximum=MAX_INPUT_BYTES):
    require(path.is_file() and path.suffix.lower() == ".zip",
            f"Select a ZIP file: {path.name}")
    require(0 < path.stat().st_size <= maximum,
            f"ZIP size outside the allowed range: {path.name}")
    with path.open("rb") as file:
        data = file.read(maximum + 1)
    require(0 < len(data) <= maximum, f"ZIP size outside the allowed range: {path.name}")
    return data


def safe_members(archive, max_files):
    """Only ordinary unencrypted files with safe relative member names."""
    infos = archive.infolist()
    require(len(infos) <= 16, "Too many ZIP members.")
    files = []
    seen = set()
    for member in infos:
        name = member.filename.replace("\\", "/")
        p = PurePosixPath(name)
        require(bool(name) and not p.is_absolute()
                and ".." not in name.split("/") and "." not in name.split("/")
                and ":" not in name and "\x00" not in name,
                f"Unsafe ZIP member path: {member.filename}")
        require(not (member.flag_bits & 1), "Password-protected ZIPs are not supported.")
        mode = (member.external_attr >> 16) & 0xffff
        kind = stat.S_IFMT(mode)
        require(kind in (0, stat.S_IFREG, stat.S_IFDIR),
                "Links and special files are not allowed in ZIPs.")
        require(name.casefold() not in seen, "Duplicate ZIP member name.")
        seen.add(name.casefold())
        if member.is_dir():
            require(kind in (0, stat.S_IFDIR), "Invalid ZIP directory member.")
            continue
        require(kind in (0, stat.S_IFREG), "Invalid ZIP file member.")
        require(0 < member.file_size, "Empty ZIP member.")
        files.append(member)
    require(len(files) == max_files, f"Expected {max_files} file(s) in ZIP.")
    return files


def member_basename(member):
    return PurePosixPath(member.filename.replace("\\", "/")).name


def parse_identity(filename, extension):
    match = NAME.fullmatch(filename)
    require(match is not None and match.group(3).lower() == extension,
            f"Unexpected Global Datafeeds filename: {filename}")
    return match.group(1).upper(), datetime.strptime(match.group(2), "%d%m%Y").date()


def inspect_inner(data):
    require(0 < len(data) <= MAX_INNER_BYTES, "Inner ZIP exceeds the size limit.")
    with ZipFile(io.BytesIO(data)) as archive:
        member, = safe_members(archive, 1)
        identity = parse_identity(member_basename(member), "csv")
        require(member.file_size <= MAX_CSV_BYTES, "CSV exceeds the size limit.")
        # Full CSV CRC, schema and first-row date validation runs through the
        # existing archive extractor before publication.
    return identity


def normalize_inputs(paths):
    paths = [Path(path).expanduser().resolve(strict=True) for path in paths]
    require(len(paths) in (1, 2) and len(set(paths)) == len(paths),
            "Select one combined ZIP or both different attachment ZIPs.")
    source_hashes = {}
    inners = {}
    if len(paths) == 1:
        data = read_file(paths[0])
        source_hashes[paths[0]] = digest(data)
        with ZipFile(io.BytesIO(data)) as archive:
            for member in safe_members(archive, 2):
                identity = parse_identity(member_basename(member), "zip")
                require(member.file_size <= MAX_INNER_BYTES, "Nested ZIP exceeds the size limit.")
                with archive.open(member) as handle:
                    payload = handle.read(MAX_INNER_BYTES + 1)
                require(len(payload) == member.file_size, "Nested ZIP size mismatch.")
                require(inspect_inner(payload) == identity, "Nested ZIP/CSV identity mismatch.")
                require(identity[0] not in inners, "Duplicate instrument group.")
                inners[identity[0]] = (identity[1], payload)
        dates = set(OUTER_DATE.findall(paths[0].name))
        if dates:
            require(len(dates) == 1, "Ambiguous date in combined ZIP filename.")
            named_date = datetime.strptime(next(iter(dates)), "%d.%m.%Y").date()
            require(all(day == named_date for day, _ in inners.values()),
                    "Combined ZIP filename and contents have different dates.")
    else:
        for path in paths:
            payload = read_file(path, MAX_INNER_BYTES)
            source_hashes[path] = digest(payload)
            identity = inspect_inner(payload)
            # Permit browser-added '(1)' suffixes; verify the date/group when
            # the selected basename conforms to the provider naming convention.
            if NAME.fullmatch(path.name):
                require(parse_identity(path.name, "zip") == identity,
                        "Attachment ZIP filename and CSV identity differ.")
            require(identity[0] not in inners, "Duplicate instrument group.")
            inners[identity[0]] = (identity[1], payload)
    require(set(inners) == GROUPS, "Both STOCK and INDICES attachments are required.")
    dates = {day for day, _ in inners.values()}
    require(len(dates) == 1, "STOCK and INDICES attachments refer to different sessions.")
    day = next(iter(dates))
    # Canonical outer layout understood by the existing extractor; inner ZIP
    # bytes are never recompressed or edited.
    output = io.BytesIO()
    with ZipFile(output, "w", compression=ZIP_STORED) as archive:
        for group in sorted(GROUPS):
            info = ZipInfo(f"GFDLCM_{group}_{day.strftime('%d%m%Y')}.zip")
            info.compress_type = ZIP_STORED
            info.external_attr = (stat.S_IFREG | 0o600) << 16
            archive.writestr(info, inners[group][1])
    return day, output.getvalue(), source_hashes


def identities(records, day):
    require(len(records) == 2 and {r["instrument_group"] for r in records} == GROUPS
            and all(r["trading_date"] == day.isoformat() for r in records),
            "Archive inspection returned an incomplete or mismatched pair.")
    return {r["instrument_group"]: r["csv_sha256"] for r in records}


def verify_input_sources(source_hashes):
    for path, expected in source_hashes.items():
        require(digest(read_file(path)) == expected, f"Input ZIP changed: {path.name}")
    print("Original selected ZIP files: UNCHANGED")


def publish_no_overwrite(path, payload):
    """Atomic same-directory publication, refusing an existing destination."""
    require(not path.exists(), f"Archive destination already exists: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".market_import_", suffix=".tmp",
                                     delete=False) as output:
        tmp = Path(output.name)
        try:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            output.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if os.name == "nt":
            # Windows rename refuses to overwrite a destination.
            os.rename(tmp, path)
        else:
            # Atomic no-replace creation on other platforms.
            os.link(tmp, path)
        require(digest(read_file(path)) == digest(payload), "Published ZIP checksum mismatch.")
    finally:
        tmp.unlink(missing_ok=True)


def import_market_zips(paths, execute=False):
    """Validate a pair and optionally place one canonical ZIP in the raw archive store."""
    from src.ingestion import archive_extraction as extractor
    from src.ingestion import daily_update, daily_update_preflight as preflight

    def run():
        day, payload, input_hashes = normalize_inputs(paths)
        _, expected, _ = daily_update.get_current_schedule()
        require(day <= expected, "Selected ZIP is later than the expected completed market session.")
        print(f"Selected market session: {day}")
        print(f"Expected completed session: {expected}")
        for path, sha256 in input_hashes.items():
            print(f"Input: {path.name} | SHA-256: {sha256}")
        destination = extractor.ARCHIVE_DIR / f"GFDLCM_DAILY_{day.strftime('%d.%m.%Y')}.zip"
        with tempfile.TemporaryDirectory(prefix="market_zip_import_") as temp:
            root = Path(temp)
            canonical = root / destination.name
            canonical.write_bytes(payload)
            candidate_records = extractor.inspect_outer_archive(canonical, root, 0)
            candidate = identities(candidate_records, day)
            plan = extractor.build_extraction_plan(candidate_records)
            require(not any(r["status"].startswith("CONFLICTING") for r in plan),
                    "Selected CSV conflicts with an existing raw market file.")
            _, archived = preflight.discover_raw_sources()
            prior_archives = set()
            for group in GROUPS:
                prior_archives.update(archived.get((day, group), []))
            # An inconsistent/corrupt existing archive is not silently replaced.
            if destination.exists():
                prior_archives.add(destination)
            for i, prior in enumerate(sorted(prior_archives), start=1):
                require(identities(extractor.inspect_outer_archive(prior, root, i), day) == candidate,
                        f"Conflicting existing market archive: {prior.name}")
            verify_input_sources(input_hashes)
            if prior_archives:
                status = "already_imported"
                destination = sorted(prior_archives)[0]
                print("Equivalent verified archive already present; duplicate prevented.")
            elif execute:
                publish_no_overwrite(destination, payload)
                status = "imported"
            else:
                status = "ready_to_import"
            print(f"Import status: {status}")
            print(f"Archive destination: {destination}")
            print("Market datasets and forecasts: NOT MODIFIED BY IMPORT")
            print("Email / credentials / API access: NOT USED")
            return {"status": status, "market_session": str(day),
                    "archive": str(destination), "expected_session": str(expected),
                    "csv_sha256": candidate}
    if not execute:
        return run()
    daily_update.acquire_lock()
    try:
        return run()
    finally:
        daily_update.LOCK_PATH.unlink(missing_ok=True)
        print("Exclusive execution lock: RELEASED")


def self_test():
    def package(name, data):
        buffer = io.BytesIO()
        with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
            archive.writestr(name, data)
        return buffer.getvalue()
    def rejects(paths):
        try:
            normalize_inputs(paths)
        except (RuntimeError, ValueError, BadZipFile):
            return
        raise AssertionError("Invalid ZIP pair accepted.")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        stock = root / "GFDLCM_STOCK_28122026.zip"
        indices = root / "GFDLCM_INDICES_28122026.zip"
        stock.write_bytes(package("GFDLCM_STOCK_28122026.csv", b"dummy-stock"))
        indices.write_bytes(package("GFDLCM_INDICES_28122026.csv", b"dummy-index"))
        day, payload, originals = normalize_inputs([stock, indices])
        assert day == date(2026, 12, 28)
        combined = root / "Fwd_28.12.2026.zip"
        combined.write_bytes(payload)
        day2, payload2, hashes = normalize_inputs([combined])
        assert day == day2 and payload == payload2
        verify_input_sources(originals)
        verify_input_sources(hashes)
        rejects([stock])
        rejects([stock, stock])
        bad = root / "different_session.zip"
        bad.write_bytes(package("GFDLCM_INDICES_29122026.csv", b"dummy"))
        rejects([stock, bad])
        bad.write_bytes(package("../GFDLCM_INDICES_28122026.csv", b"dummy"))
        rejects([stock, bad])
        bad.write_bytes(package("GFDLCM_STOCK_28122026.csv", b"dummy"))
        rejects([stock, bad])
        bad.write_bytes(b"not a zip")
        rejects([stock, bad])
        dest = root / "published.zip"
        publish_no_overwrite(dest, payload)
        try:
            publish_no_overwrite(dest, b"replacement")
        except RuntimeError:
            pass
        else:
            raise AssertionError("Existing file overwritten.")
        assert dest.read_bytes() == payload
    print("Combined and separate attachment normalization: PASSED")
    print("Missing, duplicate, mismatched, unsafe and invalid archive rejection: PASSED")
    print("Atomic no-overwrite publication: PASSED")
    print("MARKET ZIP IMPORT SELF-TESTS: PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--execute", action="store_true",
                        help="Publish validated raw archive only; does not run the daily pipeline.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        require(not args.paths and not args.execute, "Self-test cannot import real data.")
        self_test()
        return
    require(args.paths, "Select one combined ZIP or both STOCK and INDICES ZIPs.")
    import_market_zips(args.paths, execute=args.execute)


if __name__ == "__main__":
    main()
