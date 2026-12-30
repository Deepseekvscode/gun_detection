#!/usr/bin/env python3
"""Connect the submitted repository to existing local research assets.

Copies the three hash-verified evaluated checkpoints, links dataset splits,
and creates a local data.yaml. No training, model loading, or downloading.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys


METRICS_RELATIVE = Path("results/COCO_Standard_Test_20261216_110516/all_metrics.json")
GROUND_TRUTH_RELATIVE = Path("results/COCO_Standard_Test_20261216_110516/ground_truth.json")
EXPECTED_SPLITS = {"train": 12250, "valid": 2250, "test": 498}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CHECKPOINTS = {
    "YOLO11n": Path("results/YOLO11n_Gun_Experiment_01/weights/best.pt"),
    "FasterRCNN": Path("results/FasterRCNN_Gun_Experiment_02/last.pth"),
    "SSDLite320": Path("results/SSDLite_Gun_Experiment_03/last.pth"),
}


class AssetError(Exception):
    """An asset or destination needs attention before any files are changed."""


@dataclass
class Action:
    kind: str
    destination: Path
    source: Path = None
    expected_hash: str = None
    content: str = None


@dataclass
class Plan:
    repository: Path
    source: Path
    actions: list


def sha256(path):
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size, after.st_mtime_ns, after.st_ino
    ):
        raise AssetError("File changed while reading: " + str(path))
    return digest.hexdigest()


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AssetError("Cannot read required evidence " + str(path) + ": " + str(error)) from error


def check_parent_directories(destination, repository):
    """Never create files through an existing destination-directory symlink."""
    try:
        relative = destination.relative_to(repository)
    except ValueError as error:
        raise AssetError("Destination is outside the repository") from error
    current = repository
    for component in relative.parts[:-1]:
        current = current / component
        if current.is_symlink():
            raise AssetError("Destination parent is a symbolic link: " + str(current))
        if current.exists() and not current.is_dir():
            raise AssetError("Destination parent is not a directory: " + str(current))


def existing_state(action, repository):
    check_parent_directories(action.destination, repository)
    target = action.destination
    if action.kind == "link":
        if target.is_symlink():
            if target.resolve() == action.source.resolve() and target.is_dir():
                return "keep"
            raise AssetError("Conflicting dataset link: " + str(target))
        if target.exists():
            raise AssetError("Dataset destination already exists and is not the expected link: " + str(target))
        return "create"
    # Checkpoint/config symlinks are not accepted: writing through them could
    # change the user's original project later.
    if target.is_symlink():
        raise AssetError("Unexpected file symlink at destination: " + str(target))
    if not target.exists():
        return "create"
    if not target.is_file():
        raise AssetError("Expected a regular file at destination: " + str(target))
    if action.kind == "copy":
        if target.samefile(action.source):
            raise AssetError("Existing checkpoint shares the original file; an independent copy is required: " + str(target))
        if sha256(target) == action.expected_hash:
            return "keep"
        raise AssetError("Existing checkpoint differs; it will not be overwritten: " + str(target))
    if action.kind == "config":
        try:
            same = json.loads(target.read_text(encoding="utf-8")) == json.loads(action.content)
        except (OSError, ValueError):
            same = False
        if same:
            return "keep"
        raise AssetError("Existing data.yaml differs; it will not be overwritten: " + str(target))
    raise AssetError("Unknown planned action")


def build_plan(source, repository):
    source = Path(source).expanduser().resolve(strict=True)
    repository = Path(repository).resolve(strict=True)
    if not source.is_dir() or not repository.is_dir():
        raise AssetError("Source and repository must be existing directories")
    if source == repository:
        raise AssetError("Use the original project as --source, not this submitted repository")

    rows = read_json(repository / METRICS_RELATIVE)
    if not isinstance(rows, list) or len(rows) != len(CHECKPOINTS):
        raise AssetError("Final evaluation evidence must contain exactly three model rows")
    indexed = {row.get("model"): row for row in rows if isinstance(row, dict)}
    if set(indexed) != set(CHECKPOINTS):
        raise AssetError("Final evaluation model names do not match the expected three models")

    dataset_source = source / "Gun_Detection_15K"
    local_dataset = repository / "Gun_Detection_15K"
    actions = []
    split_names = {}
    for split, expected in EXPECTED_SPLITS.items():
        split_source = dataset_source / split
        image_dir = split_source / "images"
        label_dir = split_source / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise AssetError("Missing dataset images/labels directories for " + split)
        images = sorted(p.name for p in image_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if len(images) != expected:
            raise AssetError(f"{split}: expected {expected} images, found {len(images)}")
        if len({Path(name).stem for name in images}) != len(images):
            raise AssetError("Duplicate image filename stems in split " + split)
        split_names[split] = set(images)
        actions.append(Action("link", local_dataset / split, source=split_source.resolve()))

    ground_truth = read_json(repository / GROUND_TRUTH_RELATIVE)
    try:
        expected_names = [record["file_name"] for record in ground_truth["images"]]
    except (KeyError, TypeError) as error:
        raise AssetError("Final test ground truth does not supply image filenames") from error
    if (len(expected_names) != EXPECTED_SPLITS["test"]
            or len(set(expected_names)) != len(expected_names)
            or set(expected_names) != split_names["test"]):
        raise AssetError("The source test filenames do not match the final evaluation ground truth")

    for model, relative in CHECKPOINTS.items():
        row = indexed[model]
        expected_hash = row.get("checkpoint_sha256", "")
        recorded_path = str(row.get("checkpoint", "")).replace("\\", "/")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash):
            raise AssetError("Missing or invalid evaluation checkpoint hash for " + model)
        if not (recorded_path == relative.as_posix()
                or recorded_path.endswith("/" + relative.as_posix())):
            raise AssetError("Evaluation checkpoint path does not match the expected file for " + model)
        source_model = source / relative
        if not source_model.is_file():
            raise AssetError("Missing evaluated checkpoint: " + str(source_model))
        if sha256(source_model) != expected_hash.lower():
            raise AssetError("Source checkpoint hash differs from the final evaluation: " + str(source_model))
        actions.append(Action("copy", repository / relative, source=source_model.resolve(),
                              expected_hash=expected_hash.lower()))

    configuration = {
        "path": str(local_dataset), "train": "train/images",
        "val": "valid/images", "test": "test/images", "nc": 1, "names": ["gun"],
    }
    actions.append(Action("config", local_dataset / "data.yaml",
                          content=json.dumps(configuration, indent=2) + "\n"))
    # Complete preflight before any mkdir, copying, linking or config writing.
    for action in actions:
        existing_state(action, repository)
    return Plan(repository, source, actions)


def apply_plan(plan):
    # Recheck all destinations immediately before starting mutations.
    states = [existing_state(action, plan.repository) for action in plan.actions]
    for action, state in zip(plan.actions, states):
        if state == "keep":
            continue
        action.destination.parent.mkdir(parents=True, exist_ok=True)
        if action.kind == "link":
            action.destination.symlink_to(action.source, target_is_directory=True)
        elif action.kind == "config":
            with action.destination.open("x", encoding="utf-8") as handle:
                handle.write(action.content)
        elif action.kind == "copy":
            digest = hashlib.sha256()
            created = False
            try:
                with action.source.open("rb") as original:
                    with action.destination.open("xb") as copied:
                        created = True
                        for block in iter(lambda: original.read(1024 * 1024), b""):
                            copied.write(block)
                            digest.update(block)
                if digest.hexdigest() != action.expected_hash or sha256(action.destination) != action.expected_hash:
                    raise AssetError("Checkpoint changed during copying: " + str(action.source))
            except Exception:
                # Remove only this incomplete file created by this invocation.
                if created:
                    action.destination.unlink(missing_ok=True)
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path,
                        help="Your original gun_detection project directory")
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify assets and show actions without changing files")
    arguments = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    try:
        plan = build_plan(arguments.source, repository)
        print("Verified dataset image counts, final-test filenames and three checkpoint hashes.")
        for action in plan.actions:
            state = existing_state(action, repository)
            print(f"{state.upper():6} {action.kind:6} {action.destination.relative_to(repository)}")
        if arguments.dry_run:
            print("Dry run complete. No files were changed.")
            return 0
        apply_plan(plan)
        print("Local setup complete. Checkpoints are independent copies; dataset splits are links.")
        print("Original project files were not changed. Nothing was downloaded, trained or uploaded.")
        print("Dataset counts and test filenames were checked; raw image/annotation bytes were not hashed.")
        return 0
    except (AssetError, OSError, ValueError) as error:
        print("Setup stopped: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
