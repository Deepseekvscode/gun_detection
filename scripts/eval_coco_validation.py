
import json
import torch
from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader

from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    ssdlite320_mobilenet_v3_large
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from eval_map50_95 import GunDataset, collate_fn

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda:0")

OUTPUT = ROOT / "results" / (
    "COCO_Validation_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)
OUTPUT.mkdir(parents=True, exist_ok=False)


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def evaluate(model, name, image_size):

    print("\n" + "=" * 60)
    print(f"COCO Validation: {name}")
    print("=" * 60)

    dataset = GunDataset("valid", image_size)

    assert len(dataset) == 2250, "Unexpected validation dataset size"

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    ground_truth = {
        "info": {},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "gun"}
        ]
    }

    predictions = []
    image_id = 0
    annotation_id = 0

    model.eval()

    with torch.inference_mode():

        for images, gt_boxes_list in loader:

            outputs = model([img.to(DEVICE) for img in images])

            for output, gt_boxes in zip(outputs, gt_boxes_list):

                image_id += 1

                ground_truth["images"].append({
                    "id": image_id,
                    "width": image_size,
                    "height": image_size
                })

                for box in gt_boxes.tolist():

                    annotation_id += 1
                    bbox = xywh(box)

                    ground_truth["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": bbox,
                        "area": bbox[2] * bbox[3],
                        "iscrowd": 0
                    })

                boxes = output["boxes"].cpu().tolist()
                scores = output["scores"].cpu().tolist()
                labels = output["labels"].cpu().tolist()

                for box, score, label in zip(boxes, scores, labels):

                    if label != 1:
                        continue

                    predictions.append({
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": xywh(box),
                        "score": score
                    })

    # Save annotations and predictions
    gt_file = OUTPUT / f"{name}_ground_truth.json"
    pred_file = OUTPUT / f"{name}_predictions.json"

    gt_file.write_text(json.dumps(ground_truth))
    pred_file.write_text(json.dumps(predictions))

    # Standard COCO evaluation
    coco_gt = COCO(str(gt_file))

    if predictions:
        coco_dt = coco_gt.loadRes(str(pred_file))
    else:
        coco_dt = COCO()
        coco_dt.dataset = {
            "images": ground_truth["images"],
            "categories": ground_truth["categories"],
            "annotations": []
        }
        coco_dt.createIndex()

    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    results = {
        "model": name,
        "validation_images": image_id,
        "ground_truth_objects": annotation_id,
        "predictions": len(predictions),
        "AP50": float(evaluator.stats[1]),
        "AP50_95": float(evaluator.stats[0])
    }

    (OUTPUT / f"{name}_metrics.json").write_text(
        json.dumps(results, indent=4)
    )

    print("\nFINAL VALIDATION RESULTS")
    print(f"Model           : {name}")
    print(f"Images          : {image_id}")
    print(f"Labeled objects : {annotation_id}")
    print(f"AP50            : {results['AP50'] * 100:.2f}%")
    print(f"AP50-95         : {results['AP50_95'] * 100:.2f}%")


def main():

    # Faster R-CNN
    faster = fasterrcnn_mobilenet_v3_large_fpn(
        weights=None,
        weights_backbone=None,
        min_size=416,
        max_size=416
    )

    in_features = faster.roi_heads.box_predictor.cls_score.in_features

    faster.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, 2
    )

    faster.load_state_dict(torch.load(
        ROOT / "results/FasterRCNN_Gun_Experiment_02/last.pth",
        map_location=DEVICE
    ))

    faster.to(DEVICE)
    evaluate(faster, "FasterRCNN", 416)

    del faster
    torch.cuda.empty_cache()

    # SSDLite320
    ssd = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=2
    )

    ssd.load_state_dict(torch.load(
        ROOT / "results/SSDLite_Gun_Experiment_03/last.pth",
        map_location=DEVICE
    ))

    ssd.to(DEVICE)
    evaluate(ssd, "SSDLite320", 320)

    print(f"\nResults saved in: {OUTPUT}")


if __name__ == "__main__":
    main()
