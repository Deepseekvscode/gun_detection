#!/usr/bin/env python3
"""Recompute final-test metrics from saved boxes; no GPU, images or weights needed.

This verifies saved predictions against the supplied labels. It does not run
fresh inference or establish the provenance of an unavailable model checkpoint.
"""

import argparse
import contextlib
import gzip
import io
import json
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN = ROOT / "results/COCO_Standard_Test_20261216_110516"


def read_prediction_json(path):
    """Read the original JSON or its losslessly compressed upload copy."""
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    compressed = path.with_name(path.name + ".gz")
    if compressed.is_file():
        with gzip.open(compressed, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    raise FileNotFoundError(f"Neither {path} nor {compressed} exists")


def recompute(run, recorded):
    model = recorded["model"]
    ground_truth = json.loads((run / "ground_truth.json").read_text())
    predictions = read_prediction_json(run / (model + "_predictions.json"))
    image_ids = {item["id"] for item in ground_truth["images"]}
    if len(image_ids) != len(ground_truth["images"]):
        raise ValueError("Duplicate ground-truth image IDs")
    if not all(item["image_id"] in image_ids for item in predictions):
        raise ValueError("A prediction refers to an unknown image")
    if not predictions:
        raise ValueError("The selected final evaluation should contain predictions")

    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(run / "ground_truth.json"))
        detections = truth.loadRes(predictions)
        evaluator = COCOeval(truth, detections, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    threshold_index = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, recorded["matching_iou"]))[0])
    all_areas = evaluator.params.areaRng[evaluator.params.areaRngLbl.index("all")]
    tp = fp = total_truth = 0
    for entry in evaluator.evalImgs:
        if entry is None or entry["aRng"] != all_areas or entry["maxDet"] != recorded["max_detections_per_image"]:
            continue
        scores = np.asarray(entry["dtScores"])
        ignored = np.asarray(entry["dtIgnore"][threshold_index], dtype=bool)
        matched = np.asarray(entry["dtMatches"][threshold_index]) > 0
        keep = (scores >= recorded["confidence_threshold"]) & ~ignored
        tp += int(np.count_nonzero(keep & matched))
        fp += int(np.count_nonzero(keep & ~matched))
        total_truth += int(np.count_nonzero(~np.asarray(entry["gtIgnore"], dtype=bool)))
    fn = total_truth - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    positive_images = {item["image_id"] for item in ground_truth["annotations"]}
    actual = {
        "images": len(image_ids),
        "labeled_objects": len(ground_truth["annotations"]),
        "background_images": len(image_ids - positive_images),
        "predictions": len(predictions),
        "TP": tp, "FP": fp, "FN": fn,
        "precision": precision,
        "recall": recall,
        "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "AP50": float(evaluator.stats[1]),
        "AP50_95": float(evaluator.stats[0]),
    }
    mismatches = {}
    for key, value in actual.items():
        expected = recorded[key]
        if isinstance(value, int):
            matches = value == expected
        else:
            matches = math.isclose(value, expected, rel_tol=0, abs_tol=1e-9)
        if not matches:
            mismatches[key] = {"recorded": expected, "recomputed": value}
    return {"model": model, "matches_recorded_metrics": not mismatches,
            "recomputed": actual, "mismatches": mismatches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, help="Optional new JSON verification record")
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    recorded = json.loads((run / "all_metrics.json").read_text())
    if {item["model"] for item in recorded} != {"YOLO11n", "FasterRCNN", "SSDLite320"}:
        raise ValueError("Expected exactly the three recorded project models")
    results = [recompute(run, row) for row in recorded]
    passed = all(item["matches_recorded_metrics"] for item in results)
    report = {"source_run": run.name, "method": "Offline COCO rescoring of saved predictions",
              "pycocotools_version": version("pycocotools"), "numpy_version": np.__version__,
              "fresh_inference_performed": False, "checkpoint_bytes_verified": False,
              "all_metrics_match": passed, "results": results}
    for item in results:
        metrics = item["recomputed"]
        print(f"{item['model']:12} {'PASS' if item['matches_recorded_metrics'] else 'FAIL'}  "
              f"AP50={100*metrics['AP50']:.2f}%  AP50-95={100*metrics['AP50_95']:.2f}%  "
              f"TP={metrics['TP']} FP={metrics['FP']} FN={metrics['FN']}")
    if args.output:
        # Exclusive create preserves previous verification records.
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
    if not passed:
        print(json.dumps(report, indent=2))
        raise SystemExit(1)
    print("All recorded final metrics reproduced from saved predictions. No fresh model inference was run.")


if __name__ == "__main__":
    main()
