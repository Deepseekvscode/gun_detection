import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor, resize
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, ssdlite320_mobilenet_v3_large
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
import time

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Gun_Detection_15K"
DEVICE = torch.device("cuda:0")

class GunDataset(Dataset):
    def __init__(self, split="test", image_size=416):
        self.image_size = image_size
        self.images = sorted(p for p in (DATA / split / "images").iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"])
        self.labels = DATA / split / "labels"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path = self.images[idx]
        image = resize(to_tensor(Image.open(path).convert("RGB")), [self.image_size, self.image_size])

        boxes = []
        ann = self.labels / (path.stem + ".txt")
        if ann.exists():
            for line in ann.read_text().splitlines():
                cls, x, y, w, h = map(float, line.split())
                x1 = max(0.0, (x - w/2) * self.image_size)
                y1 = max(0.0, (y - h/2) * self.image_size)
                x2 = min(float(self.image_size), (x + w/2) * self.image_size)
                y2 = min(float(self.image_size), (y + h/2) * self.image_size)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])

        return image, torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)

def collate_fn(batch):
    return tuple(zip(*batch))

def calculate_ap(recalls, precisions):
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        if np.any(recalls >= t):
            p = precisions[recalls >= t].max()
        else:
            p = 0.0
        ap += p / 11.0
    return ap

def evaluate_model(model, name, image_size, conf_thresh=0.01):
    print("\n" + "="*60)
    print(f"mAP Evaluation: {name}")
    print("="*60)

    dataset = GunDataset("test", image_size)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_fn)

    iou_thresholds = [round(x, 2) for x in np.arange(0.5, 1.0, 0.05)]
    ap_list = {iou: [] for iou in iou_thresholds}

    total_gt = 0
    total_time = 0.0

    model.eval()
    with torch.no_grad():
        for images, gt_boxes_list in loader:
            images = [im.to(DEVICE) for im in images]
            start = time.time()
            outputs = model(images)
            torch.cuda.synchronize()
            total_time += time.time() - start

            for out, gt_boxes in zip(outputs, gt_boxes_list):
                gt_boxes = gt_boxes.to(DEVICE)
                n_gt = len(gt_boxes)
                total_gt += n_gt

                scores = out["scores"]
                boxes = out["boxes"]
                keep = scores >= conf_thresh
                scores = scores[keep]
                boxes = boxes[keep]

                if len(boxes) == 0:
                    for iou in iou_thresholds:
                        ap_list[iou].append(0.0)
                    continue

                order = scores.argsort(descending=True)
                scores = scores[order]
                boxes = boxes[order]

                for iou_t in iou_thresholds:
                    if n_gt == 0:
                        matches = [0] * len(boxes)
                    else:
                        ious = box_iou(boxes, gt_boxes)
                        matched = set()
                        matches = []
                        for i in range(len(boxes)):
                            max_iou, j = ious[i].max(0)
                            if max_iou >= iou_t and j.item() not in matched:
                                matches.append(1)
                                matched.add(j.item())
                            else:
                                matches.append(0)

                    matches = np.array(matches)
                    tp = np.cumsum(matches)
                    fp = np.cumsum(1 - matches)
                    recalls = tp / max(n_gt, 1)
                    precisions = tp / (tp + fp + 1e-8)
                    ap = calculate_ap(recalls, precisions)
                    ap_list[iou_t].append(ap)

    # Average AP over images for each IoU
    mean_ap_per_iou = {iou: np.mean(aps) if len(aps) > 0 else 0.0 for iou, aps in ap_list.items()}
    
    map50 = mean_ap_per_iou[0.5]
    map50_95 = np.mean(list(mean_ap_per_iou.values()))

    print(f"Images evaluated : {len(dataset)}")
    print(f"Total GT boxes   : {total_gt}")
    print(f"mAP@50           : {map50:.4f}")
    print(f"mAP@50-95        : {map50_95:.4f}")
    print(f"Avg Latency      : {(total_time/len(dataset))*1000:.2f} ms")
    print(f"FPS              : {len(dataset)/total_time:.1f}")

def main():
    # Faster R-CNN
    print("Loading Faster R-CNN...")
    faster = fasterrcnn_mobilenet_v3_large_fpn(weights=None, min_size=416, max_size=416)
    in_features = faster.roi_heads.box_predictor.cls_score.in_features
    faster.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    faster.load_state_dict(torch.load(ROOT / "results/FasterRCNN_Gun_Experiment_02/last.pth", map_location=DEVICE))
    faster.to(DEVICE)
    evaluate_model(faster, "Faster R-CNN", 416)

    # SSDLite
    print("\nLoading SSDLite...")
    ssd = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    ssd.load_state_dict(torch.load(ROOT / "results/SSDLite_Gun_Experiment_03/last.pth", map_location=DEVICE))
    ssd.to(DEVICE)
    evaluate_model(ssd, "SSDLite320", 320)

if __name__ == "__main__":
    main()
