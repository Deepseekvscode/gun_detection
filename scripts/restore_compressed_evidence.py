#!/usr/bin/env python3
"""Restore original evidence files from verified gzip copies without overwriting.

All paths, compressed bytes and restored content are checked against
docs/provenance/compressed_files.json before any destination is written.
The compressed copies are retained. Uses only the Python standard library.
"""

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("docs/provenance/compressed_files.json")
BLOCK_SIZE = 1024 * 1024


class RestoreError(Exception):
    """A manifest, file or destination does not match the recorded evidence."""


@dataclass
class RestoreItem:
    original: Path
    compressed: Path
    original_bytes: int
    compressed_bytes: int
    original_sha256: str
    compressed_sha256: str


def checked_path(root, value):
    if (not isinstance(value, str) or not value or "\\" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise RestoreError("Invalid repository-relative path in compression manifest")
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(":" in part for part in relative.parts):
        raise RestoreError("Absolute or drive-qualified paths are not allowed")
    target = root.joinpath(*relative.parts)
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise RestoreError("Symbolic links are not accepted in evidence paths: " + str(current))
        if current != target and current.exists() and not current.is_dir():
            raise RestoreError("Evidence parent is not a directory: " + str(current))
    return target


def regular_digest(path):
    if path.is_symlink() or not path.is_file():
        raise RestoreError("Expected a regular evidence file: " + str(path))
    digest = hashlib.sha256()
    size = 0
    before = path.stat()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK_SIZE), b""):
            size += len(block)
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size, after.st_mtime_ns, after.st_ino
    ):
        raise RestoreError("Evidence changed during verification: " + str(path))
    return size, digest.hexdigest()


def decompressed_digest(item, output=None):
    size = 0
    digest = hashlib.sha256()
    with gzip.open(item.compressed, "rb") as handle:
        for block in iter(lambda: handle.read(BLOCK_SIZE), b""):
            size += len(block)
            if size > item.original_bytes:
                raise RestoreError("Decompressed content exceeds its recorded size: " + str(item.compressed))
            digest.update(block)
            if output is not None:
                output.write(block)
    if (size, digest.hexdigest()) != (item.original_bytes, item.original_sha256):
        raise RestoreError("Decompressed size or hash does not match the manifest: " + str(item.compressed))


def destination_state(item):
    if item.original.is_symlink():
        raise RestoreError("Destination is a symbolic link: " + str(item.original))
    if not item.original.exists():
        return "restore"
    if regular_digest(item.original) != (item.original_bytes, item.original_sha256):
        raise RestoreError("Existing destination differs and will not be overwritten: " + str(item.original))
    return "keep"


def make_plan(root):
    root = root.resolve(strict=True)
    manifest_path = checked_path(root, MANIFEST.as_posix())
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("format") != "gzip":
        raise RestoreError("Expected a gzip compression manifest")
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise RestoreError("Compression manifest has no file records")

    plan = []
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            raise RestoreError("Invalid file record in compression manifest")
        original = checked_path(root, record.get("original_path"))
        compressed = checked_path(root, record.get("compressed_path"))
        if compressed != original.with_name(original.name + ".gz"):
            raise RestoreError("Compressed path must be the original path followed by .gz")
        if original in seen or compressed in seen:
            raise RestoreError("Duplicate or overlapping file paths in compression manifest")
        seen.update((original, compressed))
        for key in ("original_bytes", "compressed_bytes"):
            if type(record.get(key)) is not int or record[key] < 0:
                raise RestoreError("Invalid recorded byte count")
        for key in ("original_sha256", "compressed_sha256"):
            if not isinstance(record.get(key), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", record[key]):
                raise RestoreError("Invalid recorded SHA-256 value")
        item = RestoreItem(original, compressed, record["original_bytes"], record["compressed_bytes"],
                           record["original_sha256"].lower(), record["compressed_sha256"].lower())
        if regular_digest(compressed) != (item.compressed_bytes, item.compressed_sha256):
            raise RestoreError("Compressed size or hash does not match the manifest: " + str(compressed))
        decompressed_digest(item)
        destination_state(item)
        plan.append(item)
    return plan


def restore(root, plan):
    # Complete second preflight catches changed destinations before any writes.
    for item in plan:
        checked_path(root, item.original.relative_to(root).as_posix())
        checked_path(root, item.compressed.relative_to(root).as_posix())
        if regular_digest(item.compressed) != (item.compressed_bytes, item.compressed_sha256):
            raise RestoreError("Compressed file changed after preflight: " + str(item.compressed))
        destination_state(item)
    restored = kept = 0
    for item in plan:
        if destination_state(item) == "keep":
            kept += 1
            continue
        created = False
        try:
            # Parent directories already exist: each .gz is beside its target.
            with item.original.open("xb") as output:
                created = True
                decompressed_digest(item, output)
            if regular_digest(item.original) != (item.original_bytes, item.original_sha256):
                raise RestoreError("Restored file failed verification: " + str(item.original))
            restored += 1
        except Exception:
            if created:
                item.original.unlink(missing_ok=True)
            raise
    return restored, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify every file and show the plan without writing")
    arguments = parser.parse_args()
    try:
        plan = make_plan(ROOT)
        for item in plan:
            print(f"{destination_state(item).upper():7} {item.original.relative_to(ROOT)}")
        if arguments.dry_run:
            print("Dry run complete. Paths, sizes and compressed/decompressed hashes verified; no files changed.")
            return 0
        restored, kept = restore(ROOT, plan)
        print(f"Restored {restored} original files; kept {kept} verified existing files. Gzip copies are unchanged.")
        return 0
    except (RestoreError, OSError, ValueError, EOFError) as error:
        print("Restore stopped: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
