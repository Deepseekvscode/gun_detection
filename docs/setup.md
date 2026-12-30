# Setup and running the submitted project

## Review the results without a GPU

The repository includes the final evaluation's saved ground truth and predictions. The offline rescoring command in the main README uses those files, so it does not need a GPU, raw image files, model checkpoints, or new training.

Install the small evaluation dependency set:

```bash
python -m pip install -r requirements-evaluation.txt
```

Offline rescoring checks the saved predictions. It does not rerun model inference.

## Compressed evidence

This browser upload package stores six large evidence files with the `.gz` extension. The saved-results verifier reads compressed predictions directly. You do not need to extract these files to upload the project or verify the final scores.

If you want to inspect the full original logs or use an older script that expects plain JSON files, run the optional restoration helper from the repository root:

```bash
python scripts/restore_compressed_evidence.py --dry-run
python scripts/restore_compressed_evidence.py
```

The helper verifies the stored and original file hashes, checks all destinations first, and never replaces an existing different file. It keeps the `.gz` copies. The restored large files are excluded from Git by `.gitignore`; upload the compressed evidence. See [compressed evidence](compressed_evidence.md).

## Connect your existing dataset and evaluated checkpoints

Run these commands from the new repository directory, using your original project as the source:

```bash
python scripts/link_local_assets.py --source "$HOME/Downloads/Master thesis/gun_detection" --dry-run
python scripts/link_local_assets.py --source "$HOME/Downloads/Master thesis/gun_detection"
```

The helper checks all destinations before creating files. It verifies the three checkpoint SHA-256 values against the saved final evaluation, checks the dataset image counts (12,250 training, 2,250 validation and 498 test), and checks test filenames against the saved ground truth. It does not hash every dataset image or annotation.

It copies the verified checkpoints into the new repository and creates dataset-directory links. The checkpoint copies are independent of your original weights. The linked dataset remains in its original location and should be treated as read-only. A new local `Gun_Detection_15K/data.yaml` points to these links; the original dataset configuration is unchanged.

The expected evaluated checkpoint locations are:

| Model | Repository location |
| --- | --- |
| YOLO11n | `results/YOLO11n_Gun_Experiment_01/weights/best.pt` |
| Faster R-CNN | `results/FasterRCNN_Gun_Experiment_02/last.pth` |
| SSDLite320 | `results/SSDLite_Gun_Experiment_03/last.pth` |

Matching existing copies and links are kept. Conflicting files or links cause setup to stop rather than overwrite them. The helper does not load models, run training, download data, or publish files. Checkpoints and raw datasets are local assets excluded from GitHub by the repository's ignore rules.

## Full model runtime

Install the full runtime dependencies from the repository's main requirements file, including a compatible PyTorch/torchvision installation for your CUDA environment. The original held-out evaluator and training scripts require an NVIDIA GPU. The demonstration can choose a GPU when available or use CPU, but still requires all three trained checkpoint files.

The original training logs record Python 3.10.12, Ultralytics 8.4.202, torch 2.14.1+cu130, and an NVIDIA GeForce RTX 4060. They do not supply a complete environment lockfile, including the torchvision or Gradio version. These are recorded historical values, not a newly validated installation.

With the dataset and weights connected, the original final evaluation command is:

```bash
python scripts/eval_coco_test.py --yolo-weights results/YOLO11n_Gun_Experiment_01/weights/best.pt
```

This runs inference again and creates a new dated evaluation directory. It is not necessary merely to review or upload the recorded results.

## Image and video demonstration

```bash
python scripts/gun_detection_demo_video.py
```

Open the address printed by Gradio, normally `http://127.0.0.1:7862`. Select a model and upload an image or short video. All three evaluated checkpoints must be present because the supplied application loads them at startup.

The original demonstration processes at most 150 video frames. It sums detections across frames and does not perform identity tracking. Its default confidence is 0.40, and its YOLO inference does not explicitly set the same image size as the formal evaluator. Demo output and displayed timing are illustrative; use the final evaluation evidence for the reported test comparison.

## Training source

The original model-training scripts are included for transparency. They require CUDA and use the original experiment output paths. Running them again can replace local checkpoint files and training outputs. Use a separate working copy when performing new experiments; new training is not needed for this submission. Do not import the training modules to inspect them because some execute training at module scope.
