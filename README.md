# LFAT: Deepfake Detection using Frequency-Aware Lightweight Transformer

## Overview
This repository presents the implementation of **LFAT (Frequency-Aware Lightweight Transformer)**, a deepfake detection framework designed to achieve strong cross-dataset generalization while remaining computationally efficient.

The proposed approach integrates **frequency-domain representations** with a **lightweight attention-based transformer architecture**, addressing the limitations of conventional CNN-based deepfake detection models that tend to overfit spatial artifacts.

The primary objective of this project is to develop a **robust, efficient, and deployable deepfake detection system** suitable for real-world applications.

---

## Motivation
Recent advancements in generative models have enabled the creation of highly realistic deepfake media, making traditional visual artifact-based detection approaches increasingly unreliable. Conventional CNN-based methods often:
- Overfit spatial features
- Fail to generalize across datasets
- Require heavy computational resources

This project addresses these challenges by:
- Leveraging **frequency-domain information** to capture manipulation artifacts
- Employing a **lightweight transformer-based attention mechanism**
- Balancing **detection performance and computational efficiency**

---

## Methodology
The LFAT framework consists of the following key components:

### Frequency-Domain Feature Extraction
Input facial frames are transformed into the frequency domain to highlight manipulation traces that are less apparent in the spatial domain.

### Lightweight CNN Backbone
A **MobileNet-based backbone** is used for efficient spatial feature extraction while maintaining a low computational footprint.

### Attention / Transformer Module
A transformer-based attention mechanism refines extracted features by modeling long-range dependencies and improving robustness against overfitting.

### Binary Classification Head
The refined feature representations are used to classify inputs as **Real** or **Fake**.

---

## Architecture Overview
The following diagram illustrates the complete LFAT pipeline.

![LFAT Architecture](assets/lfat_architecture.png)

---

## Datasets
The model has been evaluated on widely used deepfake benchmarks:
- Celeb-DF
- DFDC (subset)
- FaceForensics++
- 140K Real and Fake Faces Dataset

Datasets are **not included** due to licensing and size constraints.

---

## Evaluation Metrics
Performance is evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- AUC-ROC
- Model size and parameter count

---

## Results
LFAT demonstrates:
- Improved **cross-dataset generalization**
- Strong performance with **lightweight architecture**
- Suitability for real-world and edge deployment

### Model Complexity Comparison
![Model Comparison](assets/model_comparison.png)

### Model Size Comparison
![Model Size Comparison](assets/model_size_comparison.png)

### Performance Comparison (F1-score)
![F1 Comparison](assets/f1_comparison.png)

### ROC Curve (Combined Dataset)
![ROC Curve](assets/roc_combined.png)

---

## What is in this repository

| Path | Contents |
|---|---|
| [`notebook/lfat_training_evaluation.ipynb`](notebook/lfat_training_evaluation.ipynb) | The baseline experiments: a custom CNN, VGG16, ResNet50 and MobileNetV2, trained on Celeb-DF and on a combined split, plus a run on the 140K Real and Fake Faces dataset that stops partway through the first epoch |
| [`models/lfat_best_model.h5`](models/lfat_best_model.h5) | A saved Keras model: a MobileNetV2 backbone with a global-pooling, dropout and dense head |
| [`assets/`](assets) | The architecture diagram and the result figures shown above |
| [`requirement.txt`](requirement.txt) | Python dependencies |

The notebook covers the baselines only. The code for the frequency-domain features and the attention module described
above, and the evaluation that produced the LFAT results in the figures, are not in this repository yet. The saved
model's graph contains no attention layers. Treat the figures as results reported from that separate code.

A note on the baseline notebook: each model's `Test Accuracy` comes from `model.evaluate`, but the classification
reports next to it come from `model.predict` on a test generator created with Keras's default `shuffle=True`. The
predictions are then in a different order from `test_generator.classes`, which is why those reports sit near 50 %
whatever the model. Creating the test generator with `shuffle=False` fixes it.

---

## How to Run

```bash
pip install -r requirement.txt
jupyter notebook notebook/lfat_training_evaluation.ipynb
```

The notebook was written for Kaggle. Point the dataset paths in its first cells at local copies of the datasets.

---

## Limitations
- No temporal video-level modeling
- Dataset-dependent performance
- Not intended for forensic or legal decisions

---

## Related Publication
This project is associated with the manuscript:

**“Deepfake Detection using Frequency-Aware Lightweight Transformer (LFAT) Model”**

Submitted to peer-reviewed journals (Springer / Elsevier).  
Currently under review.

---

## Future Work
- Temporal modeling for video-level detection
- Explainable AI integration
- Multimodal audio-visual fusion
- Robustness to adversarial attacks

---

## Author
**Adhiswauran V**  
B.Tech (Computer Science / Artificial Intelligence)
