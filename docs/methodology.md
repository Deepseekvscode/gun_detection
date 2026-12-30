# Methodology

## Study purpose

This completed project compares **YOLO11n, Faster R-CNN and SSDLite320** for one object class: **gun**. It covers dataset preparation, training, validation, final testing and a detection demonstration. The main result is an experimental comparison of existing models, as described in the [teacher report](report.md).

## 1. Dataset preparation

The report identifies the source as **70k Guns v5**, obtained through Roboflow Universe. It describes a selected subset of 15,000 images and the removal of two exact duplicates, leaving the following split:

| Split | Images | Use |
|---|---:|---|
| Training | 12,250 | Learn model weights |
| Validation | 2,250 | Check model performance during development |
| Test | 498 | Final evaluation |
| Total | 14,998 | |

The review collection records matching image and label-file counts for these splits. The final test annotation file contains **434 gun boxes** in **498 images**, with source dimensions of **416×416**. The validation records contain **2,092 boxes**. Labels use the single class `gun`; Torchvision models also have an internal background class.

Empty label files are part of the dataset. The final test records contain 89 such images, whereas an earlier inspection described 87. They should be described as images with empty annotations, not independently confirmed gun-free images.

The dataset may still contain related frames, visually similar images or missing labels. This repository does not claim that all possible leakage or label errors were eliminated.

## 2. Model training

The three models were trained for **30 epochs** on an **NVIDIA GeForce RTX 4060**, with seed 42 specified in their scripts. They used their respective saved configurations:

| Model | Implementation | Model input | Batch size | Optimizer in recorded training |
|---|---|---:|---:|---|
| YOLO11n | Ultralytics YOLO11n | 416×416 | 8 | `auto`; log reports AdamW at learning rate 0.002 |
| Faster R-CNN | Torchvision MobileNetV3-Large FPN | 416×416 | 4 | AdamW at learning rate 0.0001 |
| SSDLite320 | Torchvision MobileNetV3-Large | 320×320 | 4 | AdamW at learning rate 0.0001 |

Sources: [YOLO training script](../scripts/train_yolo11n_gun.py), [Faster R-CNN training script](../scripts/train_faster_rcnn_gun.py), [SSDLite training script](../scripts/train_ssdlite_gun.py), [YOLO saved settings](../results/YOLO11n_Gun_Experiment_01/args.yaml), and the [original YOLO training log, gzip compressed](../results/logs/yolo11n.log.gz). See [compressed evidence](compressed_evidence.md) for restoration instructions.

YOLO starts from the `yolo11n.pt` pretrained model. Faster R-CNN uses pretrained weights and replaces its class predictor. SSDLite copies compatible pretrained tensors into a model configured for the project's class count; its classification head is excluded from that transfer.

The experiment compares these training recipes. It does not isolate architecture alone under identical input sizes, batch sizes or optimizer settings. The original Faster R-CNN training log contains six NaN loss entries, which are disclosed in [Results](results.md).

## 3. Choose the evaluated checkpoints

The final metric files identify these exact checkpoint paths:

| Model | Checkpoint used by the saved final evaluation |
|---|---|
| YOLO11n | `results/YOLO11n_Gun_Experiment_01/weights/best.pt` |
| Faster R-CNN | `results/FasterRCNN_Gun_Experiment_02/last.pth` |
| SSDLite320 | `results/SSDLite_Gun_Experiment_03/last.pth` |

YOLO's `best.pt` was selected within its training workflow; the Torchvision models use their final `last.pth` files. Each final metric JSON records the checkpoint's evaluation-time SHA-256 hash. Those records identify the intended files; they do not verify the current contents of checkpoint files that were not uploaded.

The separate Faster R-CNN repeat is not the checkpoint named in the final result. Also, a folder named `6epoch_FasterRCNN_Gun_Experiment_02` contained a duplicate of the original 30-epoch CSV. Folder names and timestamps alone were therefore not used to choose the final evidence.

## 4. Validation

Validation results are kept separate from final-test results. COCO AP is stored in:

- [Faster R-CNN and SSDLite validation directory](../results/COCO_Validation_20261216_105139/)
- [YOLO COCO validation directory](../results/COCO_YOLO_Validation_20261216_105647/)

Native YOLO validation creates its own curves and confusion matrix. These native scores can differ slightly from COCO evaluation of the saved predictions. The report's YOLO validation F1 is the peak of a confidence curve, not the fixed-threshold final test F1. The results document labels reported validation precision/recall/F1 separately from saved COCO AP summaries.

## 5. Common final-test evaluation

The selected run is **`COCO_Standard_Test_20261216_110516`**, produced by the [final evaluation script](../scripts/eval_coco_test.py). It contains complete summaries for all three models and matches the teacher report.

The script checks the expected test-image count, annotation count, source dimensions and class labels. It converts the test labels to one COCO ground-truth file, using category ID 1 for `gun`.

YOLO and Faster R-CNN use 416×416 input. SSDLite uses 320×320 input, and its predicted boxes are scaled back to the original 416×416 coordinates before the common evaluation. Saved prediction identifiers are mapped to the common ground-truth image IDs.

The evaluator then calculates:

- **AP50:** average precision at IoU 0.50.
- **AP50–95:** average precision across ten IoU thresholds from 0.50 to 0.95.
- **TP, FP and FN:** matched and unmatched detections at confidence 0.50 and IoU 0.50.
- **Precision, recall and F1:** calculated from those fixed-threshold counts.

COCO matching uses at most **100 detections per image** for these reported results. AP uses score-ranked predictions; it is not calculated after discarding all predictions below confidence 0.50. The saved models retain their native prediction filtering, so the exported score ranges differ. This is a limitation of the original comparison, documented rather than retrospectively changed.

## 6. Saved evidence and checks

The final run stores a shared annotation JSON, three canonical prediction JSONs, individual metric JSONs, and combined CSV/JSON summaries. These allow metric calculations to be checked without loading a trained model.

The package review checked summary consistency and then used pycocotools 2.0.11 to recalculate final-test metrics from the saved predictions and annotations. AP50, AP50–95, precision, recall, F1 and all recorded counts matched within a numerical tolerance of 1e-9. The [verification record](provenance/offline_verification.json) and [verification script](../scripts/verify_saved_results.py) document this check. It validates calculations from saved outputs. Fresh model inference was not performed; that additionally requires the original images, matching checkpoint files and software environment.

The repository preserves the reported result values. It does not replace them with newly trained models or merge different runs into one table.

## 7. Demonstration and scope

The supplied demonstration code displays object detections on user-selected input. It is separate from the saved benchmark results. A demonstration does not establish a measured tracking capability, reliable surveillance performance or a person's intent.

Dataset permissions and attribution must be respected. Detection results require human interpretation. The project covers detection and model evaluation; it does not control weapons or make enforcement decisions.
