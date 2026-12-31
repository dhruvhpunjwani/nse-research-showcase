"""
Version-specific prospective forecast provenance preservation.

Preserves the archived forecasts and their recorded dependencies
without modifying original datasets or forecast files.

Future verification uses the preserved source snapshot instead
of relying on mutable intermediate data paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile

from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FORECAST_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "forecasts"
)

SHADOW_ARCHIVE_DIR = (
    FORECAST_DIR
    / "prospective_shadow"
)

PROVENANCE_DIR = (
    FORECAST_DIR
    / "provenance"
)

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
        f"Required source file missing: {path}",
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
    with Path(path).open(
        encoding="utf-8-sig"
    ) as file:
        return json.load(file)


def save_json(data, path):
    Path(path).write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def normalize_relative_path(value):
    value = str(value).replace("\\", "/")

    path = PurePosixPath(value)

    require(
        not path.is_absolute(),
        f"Absolute source path prohibited: {value}",
    )

    require(
        ".." not in path.parts,
        f"Unsafe source path: {value}",
    )

    require(
        ":" not in value,
        f"Invalid source path: {value}",
    )

    require(
        bool(path.parts),
        "Empty source path.",
    )

    return path.as_posix()


def validate_digest(value):
    require(
        isinstance(value, str)
        and re.fullmatch(
            r"[0-9a-fA-F]{64}",
            value,
        ) is not None,
        f"Invalid SHA256 digest: {value}",
    )

    return value.lower()


def source_path(root, relative):
    relative = normalize_relative_path(
        relative
    )

    root = Path(root).resolve()

    path = (
        root / relative
    ).resolve()

    require(
        path.is_relative_to(root),
        f"Source path escapes its root: {relative}",
    )

    return path


def add_inventory_entry(
    inventory,
    filename,
    expected_hash,
):
    filename = normalize_relative_path(
        filename
    )

    expected_hash = validate_digest(
        expected_hash
    )

    if filename in inventory:
        require(
            inventory[filename]
            == expected_hash,
            f"Conflicting source fingerprints: {filename}",
        )

    inventory[filename] = expected_hash


def add_recorded_hashes(
    inventory,
    recorded_hashes,
):
    require(
        isinstance(recorded_hashes, dict)
        and bool(recorded_hashes),
        "Missing recorded source fingerprints.",
    )

    for filename, expected_hash in (
        recorded_hashes.items()
    ):
        add_inventory_entry(
            inventory,
            filename,
            expected_hash,
        )


def verify_file(
    root,
    filename,
    expected_hash,
):
    path = source_path(
        root,
        filename,
    )

    require(
        file_sha256(path)
        == expected_hash,
        f"Source integrity failure: {filename}",
    )

    return path


def collect_inventory(
    root,
    forecast_session,
):
    root = Path(root)

    archive_relative = (
        "data/processed/forecasts/"
        "prospective_shadow/"
        f"{forecast_session}"
    )

    shadow_manifest_relative = (
        f"{archive_relative}/shadow_manifest.json"
    )

    shadow_manifest_path = source_path(
        root,
        shadow_manifest_relative,
    )

    shadow_manifest_hash = file_sha256(
        shadow_manifest_path
    )

    shadow_manifest = load_json(
        shadow_manifest_path
    )

    require(
        shadow_manifest["forecast_session"]
        == str(forecast_session),
        "Shadow forecast session mismatch.",
    )

    require(
        shadow_manifest["forecast_mode"]
        == "prospective_shadow",
        "Incorrect forecast classification.",
    )

    require(
        shadow_manifest["prospective_forecast"]
        is True,
        "Forecast is not prospective.",
    )

    require(
        shadow_manifest["production_model_approved"]
        is False,
        "Unexpected production approval.",
    )

    require(
        shadow_manifest["live_forecasting_enabled"]
        is False,
        "Unexpected live forecasting approval.",
    )

    as_of = date.fromisoformat(
        shadow_manifest["data_as_of"]
    )

    require(
        as_of < forecast_session,
        "Invalid forecast chronology.",
    )

    inventory = {}

    add_inventory_entry(
        inventory,
        shadow_manifest_relative,
        shadow_manifest_hash,
    )

    output_hashes = shadow_manifest[
        "output_hashes"
    ]

    require(
        set(output_hashes) == {
            "shadow_forecasts.parquet",
            "shadow_forecasts.csv",
        },
        "Unexpected shadow forecast outputs.",
    )

    for filename, expected_hash in (
        output_hashes.items()
    ):
        add_inventory_entry(
            inventory,
            f"{archive_relative}/{filename}",
            expected_hash,
        )

    # Direct dependencies recorded when the
    # original forecast was generated.

    archive_identity = shadow_manifest[
        "archive_identity"
    ]

    require(
        archive_identity["data_as_of"]
        == str(as_of),
        "Archive identity source date mismatch.",
    )

    require(
        archive_identity["forecast_session"]
        == str(forecast_session),
        "Archive identity forecast date mismatch.",
    )

    require(
        archive_identity["model_bundle_sha256"]
        == shadow_manifest["model_bundle_sha256"],
        "Archive model identity mismatch.",
    )

    add_recorded_hashes(
        inventory,
        archive_identity["source_hashes"],
    )

    # Follow the validated operational manifests
    # to preserve their underlying dependencies.

    market_manifest_relative = (
        "data/processed/operational/"
        f"market_versions/{as_of}/"
        "market_version_manifest.json"
    )

    feature_manifest_relative = (
        "data/processed/operational/"
        f"feature_versions/{as_of}/"
        "operational_feature_manifest.json"
    )

    for filename in [
        market_manifest_relative,
        feature_manifest_relative,
    ]:
        require(
            filename in inventory,
            f"Operational manifest missing: {filename}",
        )

        path = verify_file(
            root,
            filename,
            inventory[filename],
        )

        manifest = load_json(path)

        add_recorded_hashes(
            inventory,
            manifest["version_identity"][
                "source_hashes"
            ],
        )

    return (
        dict(sorted(inventory.items())),
        shadow_manifest,
        shadow_manifest_hash,
    )


def verify_inventory(
    root,
    inventory,
):
    total_bytes = 0

    for filename, expected_hash in (
        inventory.items()
    ):
        path = verify_file(
            root,
            filename,
            expected_hash,
        )

        total_bytes += path.stat().st_size

    return total_bytes


def verify_provenance_snapshot(
    snapshot_dir,
    forecast_session,
):
    heading("PROVENANCE SNAPSHOT VERIFICATION")

    receipt_path = (
        snapshot_dir
        / "provenance_manifest.json"
    )

    receipt = load_json(
        receipt_path
    )

    require(
        receipt["schema_version"]
        == SCHEMA_VERSION,
        "Unsupported provenance schema.",
    )

    require(
        receipt["forecast_session"]
        == str(forecast_session),
        "Provenance receipt date mismatch.",
    )

    archived_root = (
        snapshot_dir / "files"
    )

    (
        reconstructed_inventory,
        shadow_manifest,
        shadow_manifest_hash,
    ) = collect_inventory(
        archived_root,
        forecast_session,
    )

    require(
        receipt["source_inventory"]
        == reconstructed_inventory,
        "Preserved dependency inventory mismatch.",
    )

    require(
        receipt["shadow_manifest_sha256"]
        == shadow_manifest_hash,
        "Preserved forecast manifest hash mismatch.",
    )

    total_bytes = verify_inventory(
        archived_root,
        reconstructed_inventory,
    )

    actual_files = {
        path.relative_to(
            archived_root
        ).as_posix()

        for path in archived_root.rglob("*")
        if path.is_file()
    }

    require(
        actual_files
        == set(reconstructed_inventory),
        "Missing or unexpected preserved files.",
    )

    require(
        receipt["preserved_files"]
        == len(reconstructed_inventory),
        "Preserved file count mismatch.",
    )

    require(
        receipt["preserved_bytes"]
        == total_bytes,
        "Preserved data size mismatch.",
    )

    require(
        receipt["model_bundle_sha256"]
        == shadow_manifest["model_bundle_sha256"],
        "Preserved model provenance mismatch.",
    )

    require(
        receipt["data_as_of"]
        == shadow_manifest["data_as_of"],
        "Preserved market date mismatch.",
    )

    print(
        f"Preserved files: "
        f"{len(reconstructed_inventory)}"
    )

    print(
        f"Preserved storage: "
        f"{total_bytes / 1024**2:.2f} MiB"
    )

    print("Forecast archive integrity: PASSED")
    print("Dependency inventory: VERIFIED")
    print("Preserved source checksums: PASSED")
    print("Preserved model provenance: PASSED")
    print("Snapshot completeness: PASSED")
    print("Current working dependencies: NOT REQUIRED")

    return receipt


def preserve_provenance(
    forecast_session,
):
    snapshot_dir = (
        PROVENANCE_DIR
        / str(forecast_session)
    )

    if snapshot_dir.exists():
        receipt = verify_provenance_snapshot(
            snapshot_dir,
            forecast_session,
        )

        print("Existing provenance snapshot: VERIFIED")
        print("Duplicate provenance snapshot: PREVENTED")

        return (
            snapshot_dir,
            receipt,
            False,
        )

    heading("ORIGINAL FORECAST PROVENANCE")

    (
        inventory,
        shadow_manifest,
        shadow_manifest_hash,
    ) = collect_inventory(
        PROJECT_ROOT,
        forecast_session,
    )

    source_bytes = verify_inventory(
        PROJECT_ROOT,
        inventory,
    )

    print(
        f"Required dependency files: "
        f"{len(inventory)}"
    )

    print(
        f"Required storage: "
        f"{source_bytes / 1024**2:.2f} MiB"
    )

    print("Original forecast manifest: VERIFIED")
    print("Direct source dependencies: VERIFIED")
    print("Version-specific dependencies: VERIFIED")
    print("Original source hashes: PASSED")

    PROVENANCE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    require(
        shutil.disk_usage(
            PROVENANCE_DIR
        ).free > source_bytes * 2,
        "Insufficient free storage for provenance snapshot.",
    )

    heading("PRESERVING FORECAST DEPENDENCIES")

    with tempfile.TemporaryDirectory(
        prefix=".provenance_",
        dir=PROVENANCE_DIR,
    ) as temporary_directory:

        staging_dir = (
            Path(temporary_directory)
            / "payload"
        )

        archived_root = (
            staging_dir / "files"
        )

        archived_root.mkdir(
            parents=True
        )

        for filename, expected_hash in (
            inventory.items()
        ):
            original = verify_file(
                PROJECT_ROOT,
                filename,
                expected_hash,
            )

            destination = (
                archived_root
                / filename
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                original,
                destination,
            )

            require(
                file_sha256(destination)
                == expected_hash,
                f"Preserved copy mismatch: {filename}",
            )

            print(f"Preserved: {filename}")

        receipt = {
            "schema_version": SCHEMA_VERSION,
            "forecast_session": str(
                forecast_session
            ),
            "data_as_of": shadow_manifest[
                "data_as_of"
            ],
            "original_forecast_generated_at_utc": (
                shadow_manifest[
                    "generated_at_utc"
                ]
            ),
            "original_archive_created_at_utc": (
                shadow_manifest[
                    "archive_created_at_utc"
                ]
            ),
            "provenance_preserved_at_utc": (
                datetime.now(
                    timezone.utc
                ).isoformat()
            ),
            "shadow_manifest_sha256": (
                shadow_manifest_hash
            ),
            "model_bundle_sha256": (
                shadow_manifest[
                    "model_bundle_sha256"
                ]
            ),
            "preserved_files": len(
                inventory
            ),
            "preserved_bytes": source_bytes,
            "source_inventory": inventory,
            "source_files_modified": False,
            "forecast_files_modified": False,
            "independent_timestamp_verified": False,
            "production_model_approved": False,
            "live_forecasting_enabled": False,
            "storage_protection": (
                "checksum_verification_and_"
                "application_level_no_overwrite"
            ),
        }

        save_json(
            receipt,
            staging_dir
            / "provenance_manifest.json",
        )

        verify_provenance_snapshot(
            staging_dir,
            forecast_session,
        )

        verify_inventory(
            PROJECT_ROOT,
            inventory,
        )

        require(
            not snapshot_dir.exists(),
            "Provenance snapshot already exists.",
        )

        staging_dir.rename(
            snapshot_dir
        )

    receipt = verify_provenance_snapshot(
        snapshot_dir,
        forecast_session,
    )

    print("New provenance snapshot: CREATED")
    print("Original source files: UNCHANGED")
    print("Original forecast archive: UNCHANGED")

    return (
        snapshot_dir,
        receipt,
        True,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Preserve version-specific prospective "
            "forecast provenance."
        )
    )

    parser.add_argument(
        "--forecast-session",
        required=True,
        type=date.fromisoformat,
    )

    args = parser.parse_args()

    forecast_session = (
        args.forecast_session
    )

    heading("SHADOW FORECAST PROVENANCE PRESERVATION")

    print(
        f"Forecast session: {forecast_session}"
    )

    (
        snapshot_dir,
        receipt,
        created,
    ) = preserve_provenance(
        forecast_session
    )

    heading("FINAL SUMMARY")

    print(
        "Original forecast generated UTC:",
        receipt[
            "original_forecast_generated_at_utc"
        ],
    )

    print(
        "Provenance preservation UTC:",
        receipt[
            "provenance_preserved_at_utc"
        ],
    )

    print(
        "Preserved files:",
        receipt["preserved_files"],
    )

    print(
        "Preserved storage:",
        f"{receipt['preserved_bytes'] / 1024**2:.2f} MiB",
    )

    print(
        "New provenance snapshot created: "
        + ("YES" if created else "NO")
    )

    print("Original forecast provenance: VERIFIED")
    print("Source dependency preservation: PASSED")
    print("Duplicate snapshot protection: ENABLED")
    print("Original datasets: NOT MODIFIED")
    print("Original forecasts: NOT MODIFIED")
    print("Independent timestamp verification: NOT PERFORMED")
    print("Model retraining: NOT PERFORMED")
    print("Production approval: NOT GRANTED")

    print(
        "Provenance manifest SHA256:",
        file_sha256(
            snapshot_dir
            / "provenance_manifest.json"
        ),
    )

    print(
        f"Provenance snapshot: "
        f"{snapshot_dir.resolve()}"
    )

    print(
        "\nSHADOW FORECAST PROVENANCE: PASSED"
    )


if __name__ == "__main__":
    main()