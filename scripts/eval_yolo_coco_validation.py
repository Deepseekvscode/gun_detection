
import json
from pathlib import Path
from datetime import datetime

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parent.parent

# Existing YOLO validation predictions
PRED_FILE = ROOT / (
    "runs/detect/results/evaluation/"
    "yolo11n_eval/predictions.json"
)

# Existing validation ground truth
GT_FILE = ROOT / (
    "results/COCO_Validation_20261216_105139/"
    "FasterRCNN_ground_truth.json"
)

IMAGE_DIR = ROOT / "Gun_Detection_15K/valid/images"

# Read existing records
predictions = json.loads(PRED_FILE.read_text())
ground_truth = json.loads(GT_FILE.read_text())

images = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

assert len(images) == 2250
assert len(ground_truth["images"]) == 2250
assert len(ground_truth["annotations"]) == 2092

# Match YOLO image identifiers with COCO image IDs
image_map = {}

for i, path in enumerate(images, start=1):
    keys = [path.stem]

    if path.stem.isdecimal():
        keys.append(str(int(path.stem)))

    for key in keys:
        if key in image_map and image_map[key] != i:
            raise ValueError(f"Duplicate image identifier: {key}")

        image_map[key] = i

assert [x["id"] for x in ground_truth["images"]] == list(
    range(1, len(images) + 1)
)

# Verify single-class predictions
assert predictions, "No saved predictions found"
assert len({p["category_id"] for p in predictions}) == 1

# Convert saved prediction identifiers
converted = []

for pred in predictions:
    key = str(pred["image_id"])

    if key not in image_map:
        raise ValueError(f"Unknown image identifier: {key}")

    converted.append({
        "image_id": image_map[key],
        "category_id": 1,
        "bbox": pred["bbox"],
        "score": pred["score"]
    })

# Standard COCO evaluation
coco_gt = COCO(str(GT_FILE))
coco_dt = coco_gt.loadRes(converted)

evaluator = COCOeval(coco_gt, coco_dt, "bbox")
evaluator.evaluate()
evaluator.accumulate()
evaluator.summarize()

results = {
    "model": "YOLO11n",
    "validation_images": len(images),
    "ground_truth_objects": len(ground_truth["annotations"]),
    "predictions": len(converted),
    "AP50": float(evaluator.stats[1]),
    "AP50_95": float(evaluator.stats[0])
}

# Save separately
output = ROOT / "results" / (
    "COCO_YOLO_Validation_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)

output.mkdir(parents=True, exist_ok=False)

(output / "YOLO11n_metrics.json").write_text(
    json.dumps(results, indent=4)
)

print("\n" + "=" * 60)
print("FINAL VALIDATION RESULTS")
print("=" * 60)

print("Model           : YOLO11n")
print(f"Images          : {len(images)}")
print(f"Labeled objects : {results['ground_truth_objects']}")
print(f"Predictions     : {results['predictions']}")
print(f"AP50            : {results['AP50'] * 100:.2f}%")
print(f"AP50-95         : {results['AP50_95'] * 100:.2f}%")

print(f"\nResults saved in: {output}")
