# Gun Detection Using Deep Learning

## Training, Evaluation, and Comparison of Object Detection Models

**Student:** Ahmadullah  
**University:** Afghanistan International Islamic University  
**Faculty / Department:** Computer Science / Artificial Intelligence  
**Course:** Master's Degree — Deep Learning  
**Instructor:** Dr. Abdul Malik  
**Report:** December 2026

This project trains and compares **YOLO11n, Faster R-CNN with a MobileNetV3 backbone, and SSDLite320** for one object class: `gun`. It includes the final report, the original research scripts, saved evaluation evidence, and an image/video demonstration using the trained models.

The study uses **14,998 images**: 12,250 for training, 2,250 for validation, and 498 for final testing. The final test set contains 434 labeled objects. All three training runs reached 30 epochs. [Dataset details](docs/dataset.md)

## Start here

| Item | Link |
| --- | --- |
| Full report in Markdown | [Read the report](docs/report.md) |
| Report for download | [PDF](docs/final_report.pdf) · [Original ODT](docs/final_report.odt) |
| Experimental method | [Methodology](docs/methodology.md) |
| Results and their interpretation | [Results](docs/results.md) |
| Installation and local models | [Setup instructions](docs/setup.md) |
| How the final files were chosen | [Evidence and file selection](docs/file_selection.md) |
| Uploading this project | [GitHub submission guide](docs/github_submission.md) |

## Final test results

These results come from **`results/COCO_Standard_Test_20261216_110516`** and match Section 5.2 of the final report. All percentages below are rounded to two decimal places.

| Model | Precision | Recall | F1-score | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11n | 93.10% | 74.65% | 82.86% | 88.67% | 54.78% |
| Faster R-CNN | 86.77% | 86.18% | 86.47% | 85.97% | 48.42% |
| SSDLite320 | 79.15% | 72.58% | 75.72% | 80.71% | 42.80% |

![Comparison of verified final test results](assets/final_test_comparison.png)

YOLO11n has the highest precision and AP on this test set. Faster R-CNN has the highest recall and F1-score. There is no single model that is best on every measure.

Precision, recall, and F1 use confidence **0.50** and matching IoU **0.50**. AP uses the standard COCO evaluator on the retained score-ranked predictions, with a maximum of 100 detections per image. The 0.50 confidence cutoff is not applied before computing AP. Native prediction filtering and model input sizes differ; see the [methodology](docs/methodology.md).

**Verification:** The included ground truth and predictions were rescored with pycocotools 2.0.11. AP50, AP50–95, precision, recall, F1, and the image/object/detection counts matched the saved metrics. This is verification of saved outputs; fresh inference and training were not rerun during packaging. [Verification record](docs/provenance/offline_verification.json)

## Verify the results without a GPU

Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-evaluation.txt
python scripts/verify_saved_results.py
```

This uses the saved predictions already included in the repository. The verifier reads both plain `.json` files and compressed `.json.gz` files automatically. It does not require the image dataset, model checkpoints, PyTorch, or a GPU. The command prints `PASS` or `FAIL` for each model.

## Browser upload package

Six large prediction or log files are stored with lossless gzip compression to make browser uploads smaller. Their original contents, evaluation results, and filenames can be restored exactly. The report, code, metric tables, and plots remain available in their normal formats. [Compressed evidence and restoration](docs/compressed_evidence.md)

Leave the `.gz` files compressed when uploading this repository. No restoration command or model run is needed to submit the project. The final scores were checked again directly from the compressed evidence: [verification record](docs/provenance/web_upload_verification.json).

## Run the trained-model demonstration

The trained weights and raw dataset are not included in this download. On the original Ubuntu computer, first restore the local assets as explained in [setup](docs/setup.md). The helper checks that each checkpoint matches its evaluation-time SHA-256 before copying it into the new repository.

```bash
python scripts/link_local_assets.py --source "$HOME/Downloads/Master thesis/gun_detection"
```

Use your existing working project environment, or install the dependencies in `requirements.txt` with an appropriate PyTorch build. Then run:

```bash
python scripts/gun_detection_demo_video.py
```

Open `http://127.0.0.1:7862`. The application supports images and prerecorded video and processes up to 150 video frames by default. It performs detection on frames; it does not assign persistent tracking identities. Its confidence slider starts at 0.40, so its display is an illustration rather than a reproduction of the fixed-threshold test table.

For a fresh final-test inference run, the original dataset, evaluated checkpoints, and a CUDA environment are required:

```bash
python scripts/eval_coco_test.py --yolo-weights results/YOLO11n_Gun_Experiment_01/weights/best.pt
```

## Repository contents

| Location | Contents |
| --- | --- |
| `scripts/` | Selected training, COCO evaluation, validation, and trained-model demonstration code; collection-independent verification and local setup helpers |
| `results/COCO_Standard_Test_20261216_110516/` | Complete selected final-test metrics, predictions, and ground truth |
| `results/COCO_Validation_20261216_105139/` | Saved Faster R-CNN and SSDLite validation evidence |
| `results/COCO_YOLO_Validation_20261216_105647/` | YOLO validation AP from the common COCO evaluator |
| `runs/detect/results/evaluation/yolo11n_eval/` | Native YOLO **validation** curves and predictions |
| `results/*_Gun_Experiment_*/` | Selected training CSVs, recorded settings, and YOLO training/validation plots |
| `results/logs/` | Original selected training logs |
| `docs/` | Report, explanation, setup, and provenance records |
| `data/metadata/` | Original dataset descriptions and configuration records |

## Limitations

- Two exact duplicates were removed according to the report; similar images or related video frames may remain across splits.
- Faster R-CNN recorded non-finite losses during six training epochs. These observations remain in the supplied logs and report.
- Runtime measurements were collected with different timing boundaries. They are not a standardized live-video benchmark.
- Empty annotation files mean no object was labeled, which does not prove that an image contains no gun.
- The final study compares existing models. It does not claim a new detection algorithm or cross-camera deployment validation.

The results support academic comparison under the documented conditions. A detected object does not establish a person's identity or intentions.

## Dataset and references

The study subset comes from [70k Guns v5](https://universe.roboflow.com/phillip-lavrador/70k-guns). The supplied export metadata lists **CC BY 4.0**. Dataset attribution and export details are retained in [data/metadata](data/metadata/). The full bibliography is in the [report](docs/report.md#references). No license for the original project code has been added during packaging.
