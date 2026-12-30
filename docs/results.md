# Results

## Which results are final?

The final evaluation is **`COCO_Standard_Test_20261216_110516`**. Its combined CSV, combined JSON and three individual model summaries agree. The values below match Section 5.2 of the [teacher report](report.md) after rounding.

- [Combined metrics CSV](../results/COCO_Standard_Test_20261216_110516/all_metrics.csv)
- [Combined metrics JSON](../results/COCO_Standard_Test_20261216_110516/all_metrics.json)
- [Test annotations](../results/COCO_Standard_Test_20261216_110516/ground_truth.json)
- [Evaluation method](methodology.md)

**Verification status:** The final test scores were recalculated from the saved predictions and annotations using pycocotools 2.0.11. AP50, AP50–95, precision, recall, F1 and all recorded counts matched the saved results within a numerical tolerance of 1e-9. See the [verification record](provenance/offline_verification.json) and [verification script](../scripts/verify_saved_results.py). This check did not run fresh model inference or verify checkpoint bytes.

## Final test results

All models were evaluated on **498 images containing 434 labeled gun objects**. Precision, recall and F1 below use a confidence threshold of **0.50** and an intersection-over-union (IoU) threshold of **0.50**. IoU measures the overlap between a predicted box and its reference box.

| Model | Precision | Recall | F1-score | AP50 | AP50–95 |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 93.10% | 74.65% | 82.86% | 88.67% | 54.78% |
| Faster R-CNN | 86.77% | 86.18% | 86.47% | 85.97% | 48.42% |
| SSDLite320 | 79.15% | 72.58% | 75.72% | 80.71% | 42.80% |

| Model | Correct detections (TP) | Incorrect detections (FP) | Missed labeled objects (FN) |
|---|---:|---:|---:|
| YOLO11n | 324 | 24 | 110 |
| Faster R-CNN | 374 | 57 | 60 |
| SSDLite320 | 315 | 83 | 119 |

YOLO11n achieved the highest precision and average precision, and the fewest false positives, under this evaluation. Faster R-CNN achieved the highest recall and F1-score. These findings apply to this dataset, these checkpoints and these settings; they do not establish that one model is always best.

AP50 and AP50–95 use COCO evaluation over score-ranked predictions, with up to 100 detections per image. **The 0.50 confidence cutoff applies to the reported TP/FP/FN and precision/recall/F1, not to filtering the complete prediction files before AP calculation.** AP50 uses IoU 0.50; AP50–95 averages results over IoU thresholds from 0.50 to 0.95.

## Validation results

The validation set contains **2,250 images and 2,092 annotations**. These saved COCO AP summaries agree with the validation table in the report:

| Model | Validation AP50 | Validation AP50–95 | Saved evidence |
|---|---:|---:|---|
| YOLO11n | 89.79% | 55.33% | [JSON](../results/COCO_YOLO_Validation_20261216_105647/YOLO11n_metrics.json) |
| Faster R-CNN | 84.87% | 47.93% | [JSON](../results/COCO_Validation_20261216_105139/FasterRCNN_metrics.json) |
| SSDLite320 | 78.75% | 41.73% | [JSON](../results/COCO_Validation_20261216_105139/SSDLite320_metrics.json) |

The teacher report also records the following validation values. They are kept as **reported measurements**, separately from the saved COCO AP summaries and the final fixed-threshold test table:

| Model | Reported validation precision | Reported validation recall | Reported validation F1 |
|---|---:|---:|---:|
| YOLO11n | 90.60% | 82.10% | 86.00%* |
| Faster R-CNN | 87.12% | 84.03% | 85.55% |
| SSDLite320 | 80.47% | 70.51% | 75.16% |

*YOLO11n's 86.00% is the peak of its native validation F1 curve, at approximately confidence 0.366. It is not a fixed-confidence-0.50 final-test result. The supplied COCO validation summary JSONs store AP, not these precision/recall/F1 measurements. YOLO's native PR chart also displays about 90.2% mAP50; it uses a different calculation from the shared COCO validation value of 89.79%.

## Training observations

Each selected training CSV contains **30 epochs**. Loss values are meaningful within a model's own training process; different architectures use different losses.

| Model | Training record | Nonfinite recorded training-loss epochs |
|---|---|---|
| YOLO11n | [CSV](../results/YOLO11n_Gun_Experiment_01/YOLO11n_Gun_Experiment_01_results.csv) | None |
| Faster R-CNN | [CSV](../results/FasterRCNN_Gun_Experiment_02/FasterRCNN_Gun_Experiment_02_results.csv) | 8, 11, 13, 23, 26, 28 |
| SSDLite320 | [CSV](../results/SSDLite_Gun_Experiment_03/SSDLite_Gun_Experiment_03_results.csv) | None |

The selected Faster R-CNN run reached epoch 30 and produced the saved test predictions, but its six NaN loss entries remain a limitation. The final evaluation references the original Faster R-CNN checkpoint, not the separate repeat run.

## Reported time and model size

The following values come from the teacher report. Timing boundaries were not standardized across models, so these are descriptive measurements rather than a fair live-video speed ranking.

| Measurement | YOLO11n | Faster R-CNN | SSDLite320 |
|---|---:|---:|---:|
| Parameters, rounded | 2.60 million | 18.93 million | 2.21 million |
| Saved model size | 5.3 MB | 73 MB | 8.7 MB |
| Training time | 21.24 min | 51.27 min | 35.98 min |
| Reported latency | 1.00 ms | 3.49 ms | 1.90 ms |
| Reported FPS | Not recorded | 286.5 | 527.5 |

The selected training logs record total times of 3,076.39 seconds for Faster R-CNN and 2,158.55 seconds for SSDLite, consistent with the report's rounded minutes. YOLO's final cumulative CSV time is 1,274.05 seconds (21.23 minutes); the report records 21.24 minutes. The small difference is retained rather than hidden. YOLO's CSV `time` column is cumulative and must not be summed.

## How to read the figures

Original YOLO precision/recall, F1 and confusion-matrix figures are **validation** figures. They should not be used as images of the final common-evaluator test result. Any comparison figure generated from the final table should be labeled as a chart of the saved final-test metrics.

## Limits of these results

- The final ground truth contains 89 images with empty annotations. An empty annotation does not independently prove that an image contains no gun. The report's earlier inspection count was 87.
- Two exact duplicate images were reported as removed. The available evidence does not prove the absence of similar images or related frames across splits.
- Native prediction filtering differed between models. In particular, saved Faster R-CNN predictions start around score 0.05, while YOLO and SSDLite retain scores around 0.001. A shared evaluator does not make preprocessing and score filtering identical.
- SSDLite uses a 320×320 model input; YOLO and Faster R-CNN use 416×416. Final predictions are evaluated in the same 416×416 image coordinate system.
- The saved predictions and annotations support offline metric checks. Original test images and trained checkpoint bytes are needed to reproduce inference and were not included in the review upload.
- The project does not provide a measured cross-camera tracking benchmark or establish reliable deployment performance.
