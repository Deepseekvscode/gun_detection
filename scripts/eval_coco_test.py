"""Offline, held-out test evaluation. No training or model tuning.
Place in the project's scripts/ directory. Use the same YOLO checkpoint as
in the earlier experiment, supplied explicitly via --yolo-weights.
"""
import argparse
import copy
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import resize, to_tensor
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'Gun_Detection_15K'
EXPECTED_IMAGES = 498
EXPECTED_OBJECTS = 434
SCORE_THRESHOLD = 0.50
MATCH_IOU = 0.50
DEVICE = torch.device('cuda:0')


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def checkpoint_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build_ground_truth():
    paths = sorted(p for p in (DATA / 'test' / 'images').iterdir()
                   if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if len(paths) != EXPECTED_IMAGES:
        raise RuntimeError(f'Expected {EXPECTED_IMAGES} test images, found {len(paths)}')
    if len({p.stem for p in paths}) != len(paths):
        raise RuntimeError('Duplicate filename stems in test dataset')
    gt = {'info': {}, 'licenses': [], 'images': [], 'annotations': [],
          'categories': [{'id': 1, 'name': 'gun'}]}
    background = 0
    for i, p in enumerate(paths, start=1):
        with Image.open(p) as im:
            width, height = im.size
        if (width, height) != (416, 416):
            raise RuntimeError(f'Unexpected image dimensions: {p.name}: {width}x{height}')
        gt['images'].append({'id': i, 'file_name': p.name,
                             'width': width, 'height': height})
        label = DATA / 'test' / 'labels' / (p.stem + '.txt')
        if not label.is_file():
            raise RuntimeError(f'Missing annotation file: {label}')
        lines = [s.strip() for s in label.read_text().splitlines() if s.strip()]
        background += int(not lines)
        for line in lines:
            cls, x, y, w, h = map(float, line.split())
            if cls != 0 or not all(np.isfinite([x, y, w, h])):
                raise RuntimeError(f'Invalid label: {label}: {line}')
            x1, y1 = max(0., (x-w/2)*width), max(0., (y-h/2)*height)
            x2, y2 = min(float(width), (x+w/2)*width), min(float(height), (y+h/2)*height)
            if x2 <= x1 or y2 <= y1:
                raise RuntimeError(f'Invalid box: {label}: {line}')
            bbox = [x1, y1, x2-x1, y2-y1]
            gt['annotations'].append({'id': len(gt['annotations'])+1,
                                      'image_id': i, 'category_id': 1,
                                      'bbox': bbox, 'area': bbox[2]*bbox[3],
                                      'iscrowd': 0})
    if len(gt['annotations']) != EXPECTED_OBJECTS:
        raise RuntimeError(f'Expected {EXPECTED_OBJECTS} labeled objects, found {len(gt["annotations"])}')
    print(f'Test dataset verified: {len(paths)} images; {len(gt["annotations"])} objects; '
          f'{background} images with empty annotations.')
    return paths, gt, background


class TestImages(Dataset):
    def __init__(self, paths, size):
        self.paths = paths
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            image = resize(to_tensor(im.convert('RGB')), [self.size, self.size])
        return i+1, image


def collate(batch):
    return tuple(zip(*batch))


def torchvision_predictions(model, paths, size):
    # Retain the previous evaluation's image sizes and native postprocessing.
    # Convert all boxes back to the original 416x416 coordinate system.
    loader = DataLoader(TestImages(paths, size), batch_size=4, shuffle=False,
                        num_workers=0, collate_fn=collate)
    model.to(DEVICE).eval()
    scale = 416.0 / size
    predictions = []
    with torch.inference_mode():
        for ids, images in loader:
            outputs = model([im.to(DEVICE) for im in images])
            for image_id, out in zip(ids, outputs):
                for box, score, label in zip(out['boxes'].cpu().tolist(),
                                              out['scores'].cpu().tolist(),
                                              out['labels'].cpu().tolist()):
                    if label != 1:
                        continue
                    x1, y1, x2, y2 = (float(v)*scale for v in box)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    predictions.append({'image_id': image_id, 'category_id': 1,
                                        'bbox': [x1, y1, x2-x1, y2-y1],
                                        'score': float(score)})
    return predictions


def yolo_predictions(weights, paths, output):
    model = YOLO(str(weights))
    names = model.names
    names = list(names.values()) if isinstance(names, dict) else list(names)
    if len(names) != 1 or names[0].strip().lower() != 'gun':
        raise RuntimeError(f'Unexpected checkpoint class names: {names}')
    # Use the same evaluation configuration as the earlier test script,
    # with JSON export enabled. Only the common evaluator's results are used.
    # Write a separate config pointing to the exact existing split.
    # JSON is valid YAML; the original data.yaml is not modified.
    config = output / 'test_dataset.yaml'
    save_json(config, {'path': str(DATA), 'train': 'train/images',
                       'val': 'valid/images', 'test': 'test/images',
                       'names': {0: 'gun'}})
    model.val(data=str(config), split='test',
                        imgsz=416, batch=8, device=0, plots=False,
                        verbose=False, save_json=True, project=str(output),
                        name='YOLO11n_native', exist_ok=False)
    pred_file = output / 'YOLO11n_native' / 'predictions.json'
    if not pred_file.is_file():
        # Some versions increment the run directory. Do not guess among multiple files.
        candidates = list(output.glob('YOLO11n_native*/predictions.json'))
        if len(candidates) != 1:
            raise RuntimeError('Expected exactly one exported YOLO predictions.json')
        pred_file = candidates[0]
    raw = json.loads(pred_file.read_text())
    # Ultralytics typically uses either the filename stem or integer stem.
    mapping = {}
    for i, p in enumerate(paths, start=1):
        keys = [p.stem]
        if p.stem.isdecimal():
            keys.append(str(int(p.stem)))
        for key in keys:
            if key in mapping and mapping[key] != i:
                raise RuntimeError(f'Ambiguous YOLO image ID: {key}')
            mapping[key] = i
    if len({p['category_id'] for p in raw}) > 1:
        raise RuntimeError('Unexpected multiple prediction categories')
    predictions = []
    for p in raw:
        key = str(p['image_id'])
        if key not in mapping:
            raise RuntimeError(f'Prediction does not belong to test set: {key}')
        predictions.append({'image_id': mapping[key], 'category_id': 1,
                            'bbox': p['bbox'], 'score': p['score']})
    del model
    torch.cuda.empty_cache()
    return predictions


def fixed_metrics(evaluator):
    # All-area, one-class, maxDets=100 COCO matching at IoU=.50.
    # COCO matches detections in descending score order, so filtering that
    # matching result at .50 gives the fixed-threshold counts.
    i = int(np.where(np.isclose(evaluator.params.iouThrs, MATCH_IOU))[0][0])
    all_range = evaluator.params.areaRng[evaluator.params.areaRngLbl.index('all')]
    tp = fp = total_gt = 0
    for entry in evaluator.evalImgs:
        if entry is None or entry['aRng'] != all_range or entry['maxDet'] != 100:
            continue
        keep = (np.asarray(entry['dtScores']) >= SCORE_THRESHOLD) & ~np.asarray(entry['dtIgnore'][i], dtype=bool)
        matched = np.asarray(entry['dtMatches'][i]) > 0
        tp += int(np.count_nonzero(keep & matched))
        fp += int(np.count_nonzero(keep & ~matched))
        total_gt += int(np.count_nonzero(~np.asarray(entry['gtIgnore'], dtype=bool)))
    if total_gt != EXPECTED_OBJECTS:
        raise RuntimeError(f'Unexpected number of ground-truth objects counted: {total_gt}')
    fn = total_gt - tp
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
    return {'TP': tp, 'FP': fp, 'FN': fn, 'precision': precision,
            'recall': recall, 'F1': f1}


def evaluate(name, gt, predictions, checkpoint, output, background):
    print('\n' + '='*60 + '\nSTANDARD TEST EVALUATION: ' + name + '\n' + '='*60)
    if any(not np.isfinite(float(p['score'])) or not all(np.isfinite(p['bbox']))
           for p in predictions):
        raise RuntimeError('Non-finite prediction values')
    save_json(output / f'{name}_predictions.json', predictions)
    coco_gt = COCO(str(output / 'ground_truth.json'))
    if predictions:
        coco_dt = coco_gt.loadRes(copy.deepcopy(predictions))
    else:
        coco_dt = COCO()
        coco_dt.dataset = {'images': copy.deepcopy(gt['images']),
                           'categories': copy.deepcopy(gt['categories']),
                           'annotations': []}
        coco_dt.createIndex()
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    row = {'model': name, 'images': len(gt['images']),
           'labeled_objects': len(gt['annotations']),
           'background_images': background, 'predictions': len(predictions),
           **fixed_metrics(ev), 'AP50': float(ev.stats[1]),
           'AP50_95': float(ev.stats[0]), 'confidence_threshold': SCORE_THRESHOLD,
           'matching_iou': MATCH_IOU, 'max_detections_per_image': 100,
           'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash(checkpoint)}
    save_json(output / f'{name}_metrics.json', row)
    for key in ('precision', 'recall', 'F1', 'AP50', 'AP50_95'):
        print(f'{key:15}: {row[key]*100:.2f}%')
    print(f"TP: {row['TP']} | FP: {row['FP']} | FN: {row['FN']}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yolo-weights', type=Path, required=True,
                        help='Exact trained YOLO checkpoint used in earlier tests')
    args = parser.parse_args()
    yolo_weights = args.yolo_weights.expanduser().resolve()
    faster_weights = ROOT / 'results/FasterRCNN_Gun_Experiment_02/last.pth'
    ssd_weights = ROOT / 'results/SSDLite_Gun_Experiment_03/last.pth'
    for p in (yolo_weights, faster_weights, ssd_weights):
        if not p.is_file():
            parser.error(f'Checkpoint not found: {p}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this Python environment')
    paths, gt, background = build_ground_truth()
    output = ROOT / 'results' / ('COCO_Standard_Test_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / 'ground_truth.json', gt)
    rows = []
    rows.append(evaluate('YOLO11n', gt, yolo_predictions(yolo_weights, paths, output),
                         yolo_weights, output, background))
    faster = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None,
                                                 min_size=416, max_size=416)
    in_features = faster.roi_heads.box_predictor.cls_score.in_features
    faster.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    faster.load_state_dict(torch.load(faster_weights, map_location='cpu', weights_only=True))
    rows.append(evaluate('FasterRCNN', gt, torchvision_predictions(faster, paths, 416),
                         faster_weights, output, background))
    del faster
    torch.cuda.empty_cache()
    ssd = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    ssd.load_state_dict(torch.load(ssd_weights, map_location='cpu', weights_only=True))
    rows.append(evaluate('SSDLite320', gt, torchvision_predictions(ssd, paths, 320),
                         ssd_weights, output, background))
    del ssd
    torch.cuda.empty_cache()
    save_json(output / 'all_metrics.json', rows)
    with (output / 'all_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('\nFINAL TEST RESULTS (percent)')
    print(f"{'Model':<16} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AP50':>10} {'AP50-95':>10}")
    for r in rows:
        print(f"{r['model']:<16} " + ' '.join(f'{100*r[k]:10.2f}' for k in
              ('precision', 'recall', 'F1', 'AP50', 'AP50_95')))
    print(f'\nSaved results: {output}')


if __name__ == '__main__':
    main()
