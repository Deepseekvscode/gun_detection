# Dataset

This project compares YOLO11n, Faster R-CNN and SSDLite320 using an existing public image dataset. The completed experiments use one class, `gun`. Gazebo-generated images are not part of the results reported here.

## Source and attribution

The source is **70k Guns, version 5**, from the `phillip-lavrador` workspace on Roboflow Universe. The submitted report credits **Phillip Lavrador**.

- [Dataset source](https://universe.roboflow.com/phillip-lavrador/70k-guns)
- [Version 5](https://universe.roboflow.com/phillip-lavrador/70k-guns/dataset/5)
- [Original attribution and license notice](../data/metadata/70k-Guns-5/README.dataset.txt)
- [Original export description](../data/metadata/70k-Guns-5/README.roboflow.txt)
- [Original dataset configuration](../data/metadata/70k-Guns-5/data.yaml)

The supplied metadata states **CC BY 4.0**. It describes a version-5 export containing **70,277 images**, exported on **19 January 2023**. Retain the source attribution and license notice when using the data. This dataset license does not automatically assign the same license to the project code or report.

## Dataset used in this study

The study uses the smaller `Gun_Detection_15K` subset. Its name reflects the initial selection size; the final reported total is **14,998 images**.

| Split | Original version-5 export | Study subset |
| --- | ---: | ---: |
| Training | 54,777 | 12,250 |
| Validation | 15,002 | 2,250 |
| Test | 498 | 498 |
| **Total** | **70,277** | **14,998** |

The uploaded directory inventory records the same number of image files and label files for each split. Its study-subset counts agree with the [submitted report](report.md).

The report states that two exact duplicate images were removed from the initial 15,000-image selection because they appeared across dataset splits. The original selection procedure and removal history were not supplied with the review bundle, so that process has not been independently recreated. Similar images or frames from the same scene may still occur across different splits.

**The README files copied into the subset still describe the full 70,277-image export.** Use the study-subset counts above when describing these experiments.

## Images, labels and class mapping

- The class name is `gun`.
- The supplied YOLO configuration uses one class (`nc: 1`) with class index `0`.
- The original export describes its annotations as YOLOv8-format bounding boxes.
- The report describes the dataset images as **416 × 416 pixels**. All 498 image entries in the supplied final-test ground truth record this size.
- Individual models can resize their inputs during inference. Dataset image dimensions should not be interpreted as identical model input settings.

The final evaluation converts the labels to a shared COCO-style ground-truth file with category ID `1`, named `gun`. The change from YOLO class index `0` to COCO category ID `1` is an annotation-format mapping, not a second class.

## Final test set

The selected final evaluation is `COCO_Standard_Test_20261216_110516`.

| Item | Count |
| --- | ---: |
| Test images | 498 |
| Labeled gun objects | 434 |
| Images with no object annotations | 89 |

The exact test image filenames, dimensions and bounding boxes are recorded in the [saved final-test ground truth](../results/COCO_Standard_Test_20261216_110516/ground_truth.json). This file identifies the test annotation set but does not contain image pixels.

An empty annotation does not establish that an image is completely free of guns; it means no gun was labeled in that image. The report notes that an earlier inspection counted 87 such images, while the final test evidence contains 89. This difference is retained as a data-quality limitation.

## Files included in this repository

The repository includes the supplied dataset metadata and the selected evaluation's annotation and metric exports. The raw dataset images and per-image YOLO label files are not bundled.

For the study subset, see:

- [Subset attribution notice](../data/metadata/Gun_Detection_15K/README.dataset.txt)
- [Copied export description](../data/metadata/Gun_Detection_15K/README.roboflow.txt)
- [Original subset configuration](../data/metadata/Gun_Detection_15K/data.yaml)

The original subset configuration contains the author's local dataset path. It is preserved as experiment metadata; it may need a local path adjustment when used on another computer.

## Reproducing the dataset setup

Restore the same `Gun_Detection_15K` dataset used for the experiment, with its `train`, `valid` and `test` image and label folders. Check the split counts and class mapping before running the evaluation.

Downloading the full version-5 export does **not** automatically recreate the selected training and validation subsets. The subset-selection seed and complete training/validation membership lists were not supplied. Use the author's existing subset for the closest reproduction, and describe any newly selected subset as a different data setup.
