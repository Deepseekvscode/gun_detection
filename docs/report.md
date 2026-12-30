# Gun Detection Using Deep Learning

**Training, Evaluation, and Comparison of Object Detection Models**

**AFGHANISTAN INTERNATIONAL ISLAMIC UNIVERSITY**  
Faculty of Computer Science  
Department of Artificial Intelligence  
Master’s Degree | Deep Learning

**Prepared by:** Ahmadullah  
**Instructor:** Dr. Abdul Malik  
**Date:** December 2026

## Abstract

Gun detection is a computer vision task that involves finding and locating guns in images and video frames. It can also be applied to real-time video. In this research, I trained and evaluated three deep learning models: YOLO11n, Faster R-CNN, and SSDLite320. The dataset contains 14,998 images divided into training, validation, and test sets. Each model was trained for 30 epochs. The test set contains 498 images with 434 labeled gun objects.

I evaluated the models using precision, recall, F1-score, and average precision (AP). These metrics help measure how many detections are correct, how many labeled objects are successfully detected, and how well each model performs overall. I also considered processing speed, training time, model size, and the number of parameters.

The experimental results show that deep learning models can successfully detect guns in images. The reported AP50 scores ranged from 80.71% to 88.67%. I also manually tested the models using additional images outside the test set and obtained good detection results. This research provides a practical understanding of gun detection using deep learning and highlights the differences in detection performance and computational requirements among the three models.

Keywords: Gun Detection, Computer Vision, Deep Learning, Object Detection, YOLO11n, Faster R-CNN, SSDLite320.

## Contents

- [Abstract](#abstract)
- [1. Introduction and research problem](#1-introduction-and-research-problem)
- [2. Literature review and theoretical background](#2-literature-review-and-theoretical-background)
- [3. Dataset description](#3-dataset-description)
- [4. Research methodology and experimental setup](#4-research-methodology-and-experimental-setup)
- [5. Experimental Results](#5-experimental-results)
- [6. Comparative Analysis](#6-comparative-analysis)
- [7. Discussion and Ethical Considerations](#7-discussion-and-ethical-considerations)
- [8. Conclusion](#8-conclusion)
- [References](#references)

## 1. Introduction and research problem

### 1.1 Background and Motivation

Computer vision is an important field of artificial intelligence that enables computers to understand and analyze images and videos. One of its main tasks is object detection, which focuses on identifying objects and locating their positions within an image. Unlike image classification, which assigns a label to an entire image, object detection can identify multiple objects and show their locations using bounding boxes.

Traditional object detection methods relied on manually designed features and image processing techniques. However, the development of deep learning, especially Convolutional Neural Networks (CNNs), has introduced new ways to perform object detection. These networks can automatically learn important visual features from training data.

Gun detection is one of the applications of object detection. Detecting guns in images can be challenging because of differences in object size, shape, lighting conditions, viewing angles, complex backgrounds, and partial visibility.

The main motivation of this research is to study the application of deep learning to gun detection. In this study, I trained and evaluated three different object detection models: YOLO11n, Faster R-CNN, and SSDLite320. The research examines their detection performance, computational requirements, and differences in architecture through practical experiments.

### 1.2 Problem statement

The results of an object detection model depend on the dataset, the quality of its labels and the way the model is evaluated. A high score does not mean that a model never makes mistakes. Different evaluation methods may also give different scores. The main problem in this study is to understand the recorded results and explain them clearly and fairly.

### 1.3 Research Objectives and Questions

#### 1.3.1 Research Objectives

- Describe the gun detection task and the dataset used in this study.

- Train and evaluate three deep learning models: YOLO11n, Faster R-CNN, and SSDLite320.

- Examine the experimental results using standard object detection evaluation metrics.

- Compare the models in terms of detection performance, processing time, model size, and training time.

- Identify the strengths, weaknesses, and limitations of the three models.

#### 1.3.2 Research Questions

- How can deep learning be used to detect guns in images?

- How do the three models perform on the selected dataset?

- What are the main challenges and limitations observed during training and evaluation?

### 1.4 Scope of the Research

This research focuses on gun detection in digital images using deep learning. The study covers dataset preparation, model training, testing, performance evaluation, and comparative analysis of three object detection models: YOLO11n, Faster R-CNN, and SSDLite320.

The experiments are conducted using a dataset of 14,998 images containing a single object class. The models are evaluated based on precision, recall, F1-score, average precision, processing time, model size, and the number of parameters.

## 2. Literature review and theoretical background

### 2.1 Related Academic Research

Ren et al. [1] introduced Faster R-CNN in 2015, which is a two-stage object detection model. The model first finds possible object locations in an image and then identifies the objects. In 2016, Liu et al. [2] introduced SSD (Single Shot MultiBox Detector), which detects objects in a single stage. These two studies introduced different approaches to object detection using deep learning.

Sandler et al. [3] introduced MobileNetV2 in 2018, a lightweight neural network designed to reduce computational requirements. This research helps explain the development of lightweight deep learning models.

Lin et al. [4] introduced the COCO dataset, which is widely used for training and evaluating object detection models. The Ultralytics documentation [5] describes the YOLO11 model family and its application to object detection.

In 2025, Murugan et al. [6] reviewed previous research on weapon detection using artificial intelligence. Their study identified several challenges, including differences in datasets, evaluation methods, and limited testing in real-world conditions.

These previous studies provide the theoretical background for my research and help explain the different architectures, evaluation methods, and challenges of object detection using deep learning.

### 2.2 Deep learning and object detection concepts

A convolutional neural network (CNN) learns patterns from images. An object detection model predicts the type and location of an object. An annotation is a label used as a reference when checking these predictions. Neither a prediction score nor a label can explain everything that is happening in an image.

| Model | Model type |
| --- | --- |
| YOLO11n | Single-stage object detection |
| Faster R-CNN | Two-stage object detection |
| SSDLite320 | Lightweight single-stage SSD model |

### 2.3 Focus of This Study

This study focuses on understanding and evaluating three existing deep learning models: YOLO11n, Faster R-CNN, and SSDLite320. The main focus is to examine their detection performance and computational requirements through practical experiments on the selected dataset.

The study also explores the differences between single-stage and two-stage object detection architectures and discusses the strengths, weaknesses, and limitations observed during training and testing.

## 3. Dataset description

### 3.1 Data source and distribution

The dataset used in this research is 70k Guns v5, obtained from Roboflow Universe. The public dataset page lists Phillip Lavrador as the creator and provides the dataset under the Creative Commons Attribution 4.0 (CC BY 4.0) license [7].

Instead of using the entire dataset, I selected a smaller subset of images for my experiments because I have limited computational power for the training of the entire dataset with more epochs. The dataset was divided into three sets: training, validation, and testing.

| Dataset split | Images | Role |
| --- | --- | --- |
| Training | 12,250 | Train the model |
| Validation | 2,250 | Check during development |
| Test | 498 | Final evaluation |
| Total | 14,998 | Reported total |

Initially, the selected dataset contained 15,000 images. During the dataset inspection, two duplicate images were found across different dataset splits and removed. After removing these duplicates, the final dataset contained 14,998 images.

The images have a resolution of 416 × 416 pixels. The dataset contains a single object class called gun. The labeled objects are represented by bounding boxes that show their locations within the images.

The dataset also includes images without labeled objects. An empty annotation file means that no gun has been labeled in that image, although this does not necessarily confirm that no gun is present.

### 3.2 Purpose of each dataset split

The training set was used to train the models. The validation set was used to check the models during development. The test set was reported as a separate set used for final evaluation. The later test logs show 498 images with 434 annotations. This report keeps the validation and test results separate.

### 3.3 Data Quality and Limitations

Before training the models, I inspected the dataset to check its quality and consistency. During this process, I checked the images, annotation files, dataset distribution, and duplicate images. Two identical images were found across different dataset splits and removed to reduce data leakage between training and testing.

The dataset contains images with different backgrounds, lighting conditions, object sizes, and viewing angles. These variations are important in understanding the challenges of object detection.

However, the dataset may still contain similar images, incomplete annotations, and images taken from the same scene. There is also a small difference between the number of background images recorded during the initial dataset inspection (87) and the final test evaluation (89).

These limitations should be considered when interpreting the experimental results, as data quality and label accuracy can affect the evaluation of deep learning models.

## 4. Research methodology and experimental setup

### 4.1 Research Methodology

In this research, I used an experimental approach to study gun detection using three deep learning models: YOLO11n, Faster R-CNN, and SSDLite320.

The research process includes dataset preparation, model training, validation, testing, and performance evaluation. After training, I evaluated the models using different performance metrics and analyzed their experimental results.

I also collected training results, loss values, evaluation graphs, processing times, model sizes, and predictions to study the performance and computational requirements of each model.

### 4.2 Experimental Setup

All three models were trained and tested on a computer equipped with an NVIDIA GeForce RTX 4060 GPU. Python was used as the main programming language, along with deep learning libraries and frameworks.

| Training detail | YOLO11n | Faster R-CNN | SSDLite320 |
| --- | --- | --- | --- |
| Training epochs | 30 | 30 | 30 |
| Parameters (M, rounded) | 2.60 | 18.93 | 2.21 |
| File size (MB) | 5.3 | 73 | 8.7 |
| Training time (min) | 21.24 | 51.27 | 35.98 |
| Epochs with non-finite loss | 0 | 6 | 0 |

Table 2. Training details , Parameter counts are rounded, and file sizes are reported values.

### 4.3 Evaluation Metrics

In this research, I used different evaluation metrics to measure the performance of YOLO11n, Faster R-CNN, and SSDLite320. All three models were evaluated on a test set containing 498 images and 434 labeled gun objects.

#### 4.3.1 Precision

Precision measures the percentage of correct detections among all detections made by a model.

`Precision = TP / (TP + FP)`

Where:

- TP (True Positive): A correctly detected gun.

- FP (False Positive): An incorrect gun detection.

- FN (False Negative): A labeled gun that the model failed to detect.

The precision results obtained in this research are:

| Model | Precision |
| --- | --- |
| YOLO11n | 93.10% |
| Faster R-CNN | 86.77% |
| SSDLite320 | 79.15% |

The precision of 93.10% for YOLO11n means that 93.10% of its detections were correct under the evaluation method used.

#### 4.3.2 Recall

Recall measures the percentage of actual labeled guns that a model successfully detects.

`Recall = TP / (TP + FN)`

| Model | Recall |
| --- | --- |
| YOLO11n | 74.65% |
| Faster R-CNN | 86.18% |
| SSDLite320 | 72.58% |

The recall of 74.65% for YOLO11n means that it successfully detected approximately 74.65% of the labeled gun objects in the test dataset.

#### 4.3.3 F1-Score

The F1-score combines precision and recall into a single value. It measures the balance between correct detections and missed objects.

`F1-Score = 2 × (Precision × Recall) / (Precision + Recall)`

| Model | F1-Score |
| --- | --- |
| YOLO11n | 82.86% |
| Faster R-CNN | 86.47% |
| SSDLite320 | 75.72% |

For example, the F1-score of YOLO11n was calculated using its precision of 93.10% and recall of 74.65%.

#### 4.3.4 Intersection over Union (IoU)

Intersection over Union measures how closely the predicted bounding box around a gun matches the actual labeled bounding box.

`IoU = Area of Intersection / Area of Union`

The IoU value ranges from 0 to 1. A value of 0 means there is no overlap between the two bounding boxes, while a value of 1 means they match perfectly.

In this research, IoU was used as part of the AP50 and AP50–95 evaluation metrics.

#### 4.3.5 Average Precision (AP)

Average Precision measures detection performance by considering precision and recall at different confidence levels.

In this research, I used two types of Average Precision:

- AP50: Average Precision calculated at an IoU threshold of 0.50.

- AP50–95: Average Precision calculated across ten IoU thresholds ranging from 0.50 to 0.95.

| Model | AP50 | AP50–95 |
| --- | --- | --- |
| YOLO11n | 88.67% | 54.78% |
| Faster R-CNN | 85.97% | 48.42% |
| SSDLite320 | 80.71% | 42.80% |

AP50–95 uses stricter bounding box matching requirements, which explains why its values are lower than AP50 in my experimental results.

Since the dataset contains only one object class (gun), AP and mean Average Precision (mAP) have the same value when the same evaluation method is used.

#### 4.3.6 Latency

Latency measures the time required to process an input image. It is measured in milliseconds (ms).

| Model | Reported Latency |
| --- | --- |
| YOLO11n | 1.00 ms |
| Faster R-CNN | 3.49 ms |
| SSDLite320 | 1.90 ms |

These are the processing times recorded during my experiments. The measurement methods may include different processing steps, which should be considered when interpreting the results.

#### 4.3.7 Frames Per Second (FPS)

Frames Per Second measures how many images or video frames are processed in one second.

| Model | Reported FPS |
| --- | --- |
| YOLO11n | Not recorded |
| Faster R-CNN | 286.5 |
| SSDLite320 | 527.5 |

These values represent the reported processing rates during testing, rather than measured video-stream performance.

#### 4.3.8 Number of Parameters

Parameters are the internal numerical values, such as weights and biases, that a deep learning model learns during training. The number of parameters helps describe the size and complexity of a model.

| Model | Number of Parameters |
| --- | --- |
| YOLO11n | 2.60 million |
| Faster R-CNN | 18.93 million |
| SSDLite320 | 2.21 million |

#### 4.3.9 Model Size

Model size refers to the storage space required to save a trained deep learning model. It is measured in megabytes (MB).

After training, the recorded file sizes of the three models were:

| Model | Model Size |
| --- | --- |
| YOLO11n | 5.3 MB |
| Faster R-CNN | 73 MB |
| SSDLite320 | 8.7 MB |

Model file size depends on the number of parameters, numerical precision, and how the model is saved.

#### 4.3.10 Training Time

Training time is the total time required to train a deep learning model on the selected dataset.

In this research, each model was trained for 30 epochs using an NVIDIA GeForce RTX 4060 GPU.

| Model | Training Epochs | Training Time |
| --- | --- | --- |
| YOLO11n | 30 | 21.24 minutes |
| Faster R-CNN | 30 | 51.27 minutes |
| SSDLite320 | 30 | 35.98 minutes |

These measurements describe the training duration of each model under its experimental settings.

## 5. Experimental Results

### 5.1 Validation Results

After training, I evaluated all three deep learning models using the validation dataset. This dataset contains 2,250 images with 2,092 labeled gun objects.

I evaluated the models using precision, recall, F1-score, AP50, and AP50–95. Average Precision was calculated using the standard COCO evaluation method for all three models on the same validation dataset.

| Evaluation Metric | YOLO11n | Faster R-CNN | SSDLite320 |
| --- | --- | --- | --- |
| Validation Images | 2,250 | 2,250 | 2,250 |
| Labeled Objects | 2,092 | 2,092 | 2,092 |
| Precision | 90.60% | 87.12% | 80.47% |
| Recall | 82.10% | 84.03% | 70.51% |
| F1-Score | 86.00%\* | 85.55% | 75.16% |
| AP50 | 89.79% | 84.87% | 78.75% |
| AP50–95 | 55.33% | 47.93% | 41.73% |

Table 3. Validation results of the three deep learning models.

The validation results show differences in the detection performance of the three models. YOLO11n recorded an AP50 of 89.79%, Faster R-CNN recorded 84.87%, and SSDLite320 recorded 78.75%.

All three models were evaluated on the same validation dataset using the standard COCO evaluation method to calculate AP50 and AP50–95. Precision, recall, and F1-score were also recorded to assess detection performance.

The F1-score of YOLO11n represents the highest value recorded in its validation graph.

### 5.2 Test Results

After completing the training and validation process, I evaluated the three models using the test dataset. The test dataset contains 498 images with 434 labeled gun objects. These images were not used during training.

To make the evaluation more consistent, I used the standard COCO evaluation method to calculate AP50 and AP50–95 for all three models. Precision, recall, and F1-score were calculated using a confidence threshold of 0.50 and an IoU threshold of 0.50.

| Evaluation Metric | YOLO11n | Faster R-CNN | SSDLite320 |
| --- | --- | --- | --- |
| Test Images | 498 | 498 | 498 |
| Labeled Objects | 434 | 434 | 434 |
| True Positives | 324 | 374 | 315 |
| False Positives | 24 | 57 | 83 |
| False Negatives | 110 | 60 | 119 |
| Precision | 93.10% | 86.77% | 79.15% |
| Recall | 74.65% | 86.18% | 72.58% |
| F1-Score | 82.86% | 86.47% | 75.72% |
| AP50 | 88.67% | 85.97% | 80.71% |
| AP50–95 | 54.78% | 48.42% | 42.80% |

Table 4. Final test results of the three deep learning models.

The test results describe the performance of each model on unseen images. The number of true positives, false positives, and false negatives helps explain the precision and recall values obtained during testing.

On the test set, YOLO11n recorded the highest precision (93.10%) and the fewest false positives (24). It also recorded the highest AP50 (88.67%) and AP50–95 (54.78%).

Faster R-CNN recorded the highest recall (86.18%) and F1-score (86.47%). It correctly detected 374 labeled objects and missed 60. SSDLite320 recorded a precision of 79.15%, a recall of 72.58%, and an F1-score of 75.72%. These results show how the models differed on this test dataset under the selected evaluation settings.

### 5.3 Training Observations

All three deep learning models were trained for 30 epochs. During training, I recorded the loss values and training time of each model.

The training process of YOLO11n and SSDLite320 remained numerically stable, while Faster R-CNN produced NaN (Not a Number) loss values during six epochs: 8, 11, 13, 23, 26, and 28. Despite these issues, Faster R-CNN reached epoch 30 and was successfully evaluated.

Since the three models have different architectures and loss functions, their training loss values cannot be directly compared. Therefore, I used precision, recall, F1-score, AP50, and AP50–95 to evaluate their detection performance.

| Training Metric | YOLO11n | Faster R-CNN | SSDLite320 |
| --- | --- | --- | --- |
| Training Epochs | 30 | 30 | 30 |
| Training Time (Minutes) | 21.24 | 51.27 | 35.98 |
| Epochs with NaN Loss | 0 | 6 | 0 |

Table 5. Training observations of the three models.

## 6. Comparative Analysis

In this section, I compare the experimental results of YOLO11n, Faster R-CNN, and SSDLite320. The comparison includes detection performance, training time, processing time, model size, and the number of parameters.

### 6.1 Comparison of Evaluation Results

I evaluated all three models using the standard COCO evaluation method to calculate AP50 and AP50–95. The same validation and test datasets were used for all three models to ensure consistency in the evaluation.

For the final test results, precision, recall, and F1-score were calculated using a confidence threshold of 0.50 and an IoU threshold of 0.50.

The following table presents the final Average Precision results obtained from the validation and test datasets.

| Model | Validation AP50 | Test AP50 | Validation AP50–95 | Test AP50–95 |
| --- | --- | --- | --- | --- |
| YOLO11n | 89.79% | 88.67% | 55.33% | 54.78% |
| Faster R-CNN | 84.87% | 85.97% | 47.93% | 48.42% |
| SSDLite320 | 78.75% | 80.71% | 41.73% | 42.80% |

Table 6. Comparison of validation and test AP results.

The AP values obtained from the validation and test datasets are relatively close for each model. This indicates that the models achieved similar detection performance on the validation and test sets.

### 6.2 Processing Speed and Model Size

In addition to detection performance, I measured the computational requirements of each model, including the number of parameters, model size, training time, latency, and FPS.

| Evaluation Metric | YOLO11n | Faster R-CNN | SSDLite320 |
| --- | --- | --- | --- |
| Parameters (Millions) | 2.60 | 18.93 | 2.21 |
| Model Size (MB) | 5.3 | 73 | 8.7 |
| Training Time (Minutes) | 21.24 | 51.27 | 35.98 |
| Latency (ms) | 1.00 | 3.49 | 1.90 |
| FPS | Not recorded | 286.5 | 527.5 |

Table 7. Computational measurements of the three deep learning models.

The results show differences in model size, number of parameters, training time, and processing speed. Faster R-CNN contains the largest number of parameters and requires the longest training time, while SSDLite320 contains the fewest parameters. YOLO11n has the smallest saved model file.

The latency and FPS measurements may include different processing operations depending on the model's implementation. Therefore, these measurements should be interpreted with this difference in mind.

## 7. Discussion and Ethical Considerations

### 7.1 Discussion of Experimental Results

The experimental results show that all three deep learning models were able to learn and detect the object class included in the dataset.

The results also show that precision, recall, F1-score, and Average Precision measure different aspects of model performance. A higher value in one metric does not necessarily mean that the model will have a higher value in every other metric.

Using the same dataset and the standard COCO evaluation method improved the consistency of the AP results in this research.

### 7.2 Research Limitations

Although the experiments produced useful results, this research has some limitations.

- The experiments were conducted using a subset of 14,998 images from the original dataset.

- The test dataset contains only 498 images.

- Similar images or related video frames may still exist across different dataset splits.

- Faster R-CNN experienced numerical problems during six training epochs.

- The processing time measurements were not collected using a fully standardized timing method.

These limitations should be considered when interpreting the experimental results.

### 7.3 Privacy and Ethical Considerations

Object detection datasets may contain images of people and personal information. Therefore, dataset ownership, privacy, and licensing are important considerations in computer vision research.

Deep learning models can also produce incorrect predictions. A detected object should not be used by itself to make conclusions about a person's identity or intentions.

The NIST AI Risk Management Framework [8] explains the importance of considering accuracy, reliability, privacy, and risks when developing and evaluating artificial intelligence systems.

## 8. Conclusion

In this research, I studied gun detection using three deep learning models: YOLO11n, Faster R-CNN, and SSDLite320.

I selected a subset of 14,998 images from the 70k Guns dataset and divided it into training, validation, and test sets. Each model was trained for 30 epochs and evaluated using different object detection metrics.

The final test AP50 values were 88.67% for YOLO11n, 85.97% for Faster R-CNN, and 80.71% for SSDLite320. The corresponding AP50–95 values were 54.78%, 48.42%, and 42.80%.

The experiments provided useful information about the differences between single-stage and two-stage object detection models. They also helped me understand the importance of dataset quality, model architecture, evaluation methods, and computational requirements in deep learning research.

This study demonstrates the application of deep learning to gun detection in images and provides an experimental comparison of three existing object detection architectures.

Future research may include independent evaluation on additional datasets, further examination of annotation quality, and more consistent computational performance measurements.

## References

[1] Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS. [https://arxiv.org/abs/1506.01497](https://arxiv.org/abs/1506.01497)

[2] Liu, W., et al. (2016). SSD: Single Shot MultiBox Detector. ECCV. [https://arxiv.org/abs/1512.02325](https://arxiv.org/abs/1512.02325)

[3] Sandler, M., et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR. [https://arxiv.org/abs/1801.04381](https://arxiv.org/abs/1801.04381)

[4] Lin, T.-Y., et al. (2014). Microsoft COCO: Common Objects in Context. ECCV. [https://arxiv.org/abs/1405.0312](https://arxiv.org/abs/1405.0312)

[5] Ultralytics. YOLO11 Documentation. [https://docs.ultralytics.com/models/yolo11/](https://docs.ultralytics.com/models/yolo11/)

[6] Murugan, T., et al. (2025). AI-Based Weapon Detection for Security Surveillance: Recent Research Advances (2016–2025). Electronics, 14(23), 4609. [https://doi.org/10.3390/electronics14234609](https://doi.org/10.3390/electronics14234609)

[7] Lavrador, P. (2022). 70k Guns Dataset. Roboflow Universe. [https://universe.roboflow.com/phillip-lavrador/70k-guns](https://universe.roboflow.com/phillip-lavrador/70k-guns)

[8] NIST. (2023). AI Risk Management Framework 1.0. [https://www.nist.gov/itl/ai-risk-management-framework](https://www.nist.gov/itl/ai-risk-management-framework)
