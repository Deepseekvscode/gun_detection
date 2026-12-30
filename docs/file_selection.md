# How the final files were selected

The user supplied `Gun_Detection_GitHub_Review_e51529ba.zip` and the final teacher report. The review ZIP contained 73 project files; every included file matched the SHA-256 in its collection manifest. The original files were reviewed without running training or importing the model applications.

## Selected evaluation

The final evidence is [`COCO_Standard_Test_20261216_110516`](../results/COCO_Standard_Test_20261216_110516/). Its combined CSV, combined JSON, and three per-model metric files agree and match Section 5.2 of the report. The complete saved predictions and ground truth allow the final table to be rescored without model inference.

The exact evaluator, [`eval_coco_test.py`](../scripts/eval_coco_test.py), is preserved unchanged. The final evaluation-time checkpoint identifiers are recorded in [checkpoint_manifest.json](provenance/checkpoint_manifest.json). File timestamps alone were not used to choose the result.

## Why other files were not selected as the final run

| Item in the original working project | Finding and treatment |
| --- | --- |
| `COCO_Standard_Test_20261216_110317` | Only ground truth and a dataset configuration were included, with no completed model metrics. It is not the final evaluation. |
| `FasterRCNN_Gun_Experiment_02_repeat_01` | A later repeat exists, but its checkpoint is not referenced by the final table. It is excluded from the main package. |
| `6epoch_FasterRCNN_Gun_Experiment_02` | Its CSV has 30 rows and is byte-identical to the selected original Faster R-CNN CSV. The folder name does not establish a six-epoch run. The duplicate is excluded. |
| `results/evaluation` | Empty in the supplied project inventory. It supplies no results. |
| `runs/detect/results/evaluation/yolo11n_eval` | Native YOLO **validation** plots and predictions, retained with that label. |
| `Portable_Object_Detection` | A separate generic pretrained COCO application. It does not load the evaluated gun checkpoints and is excluded from this project package. |
| Other `eval_map_*`, `eval_full_metrics.py`, `eval_all_test.py` | Older scoring variants are not the official final evaluation route. They are excluded except for the helper dependency below. |

## Selected source code

The three selected training scripts, the final COCO test evaluator, the validation scripts, and the trained-model image/video demo are copied unchanged. Their hashes and original relative paths appear in [copied_files.json](provenance/copied_files.json).

`eval_coco_validation.py` imports `GunDataset` and `collate_fn` from `eval_map50_95.py`. That dependency is retained unchanged so the recorded validation code still imports correctly. **Do not use its older standalone AP calculation to reproduce the final table.** Use `eval_coco_test.py` or the saved-output verification script.

The demo chosen for the package is `gun_detection_demo_video.py`; it supports both images and video and loads the same three checkpoint locations as the final evaluation. Its output is frame detection, not identity tracking.

## Added during packaging

- Markdown documentation and a layout-preserving PDF conversion of the user-supplied ODT report.
- `verify_saved_results.py`, which rescores the included predictions with COCO evaluation on the CPU.
- `link_local_assets.py`, which prepares local dataset links and copies only hash-matching trained checkpoints from the user's original project.
- A final-test comparison chart generated from the saved metrics, with its plotting script.
- Dependency lists, `.gitignore`, and a training launcher with a repository-root check, pipeline error handling, and protection against overwriting existing trained checkpoints.
- In the browser upload version, lossless compression of six large evidence files, automatic compressed-prediction reading in the saved-results verifier, and an optional restoration helper. Every decompressed file is checked against the original source hash. [Compression details](compressed_evidence.md)

No model architecture, loss function, training hyperparameter, checkpoint, final prediction, or recorded metric was changed. The original ODT is included unchanged; the Markdown version preserves its text and all 17 substantive tables. Numerical verification and document-conversion records are in [provenance](provenance/).

## Verification boundary

The [offline verification](provenance/offline_verification.json) reproduced the final scores from saved predictions. It does not establish which bytes are currently present in the model files on the user's computer, nor does it rerun inference on the original images. The local asset helper checks the model hashes when those files become available on that computer. Raw dataset images and weights are not included in the GitHub package.

The [browser package verification](provenance/web_upload_verification.json) repeats the same final-score checks while reading compressed predictions. Compression changes file storage only; it does not change the selected experiment or research findings.
