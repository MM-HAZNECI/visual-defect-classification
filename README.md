
# Visual Defect Classification

## Project Overview

Visual Defect Classification is an end-to-end Machine Learning and MLOps project focused on automated quality inspection of industrial metal surfaces.

The objective is to develop a system that classifies metal surface images into two categories:

- **Normal:** Metal surfaces without visible defects.
- **Defective:** Metal surfaces containing visible defects.

The system will support batch image processing, allowing users to upload multiple images and receive individual classification results.

## Project Objectives

- Explore and analyze industrial metal surface images.
- Develop a consistent image preprocessing and feature extraction pipeline using OpenCV.
- Train and evaluate classical Machine Learning models.
- Track experiments, metrics, and model versions using MLflow.
- Develop a REST API using FastAPI for batch image classification.
- Implement automated testing and reproducible development workflows.
- Package the application using Docker.

## Planned Technology Stack

| Category | Technology |
|----------|------------|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| Backend API | FastAPI |
| Data Validation | Pydantic |
| Testing | pytest |
| Containerization | Docker |
| Version Control | Git / GitHub |
| CI | GitHub Actions |

> The architecture and technologies may be refined during development.

## Dataset

**Name:** Metal Surface Defect Dataset v1

**Source:** [Hugging Face Dataset](https://huggingface.co/datasets/rltjr/metal-surface-defect-v1)

**Original Source:** [Roboflow Universe](https://universe.roboflow.com/msdd/msdd-prompt-learning-qjz4o/dataset/9)

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset contains industrial metal surface images labeled for defect inspection.

Dataset files will not be stored in this GitHub repository. Dataset access and preparation instructions will be documented separately.

## Planned System Architecture

The system will separate model training from model inference.

### Training Pipeline

Dataset → Image Preprocessing → Feature Extraction → Model Training → Evaluation → MLflow

### Inference Pipeline

Batch Image Upload → FastAPI → Image Validation → Preprocessing → Feature Extraction → Trained Model → Classification Results

The training and inference components will share the same preprocessing and feature extraction logic to maintain consistency.

## Model Evaluation

Model performance will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Cross-Validation

## Development Status

**Status:** Classical ML baseline development.

Completed work:

- Dataset inventory and image readability checks.
- Image-to-label consistency validation.
- Binary label extraction from YOLO segmentation annotations.
- Shared grayscale preprocessing with OpenCV.
- Handcrafted feature extraction:
  - Mean intensity
  - Texture standard deviation
  - Edge density
  - Local contrast
- HOG feature extraction.
- Logistic Regression baseline experiments.
- Automated unit tests with pytest.
- Continuous Integration workflow with GitHub Actions.

Model training, final test evaluation, MLflow integration, API development, and deployment are still in progress.

## Preliminary Validation Results

| Feature Set | Logistic Regression C | Validation Accuracy | Validation Balanced Accuracy |
|---|---:|---:|---:|
| Handcrafted features | 1.0 | 0.667 | 0.667 |
| HOG | 1.0 | 0.687 | 0.594 |
| HOG | 0.001 | 0.700 | 0.746 |

These are preliminary validation results, not final test results. The test split remains untouched during feature and model selection.

The HOG model with `C=1.0` overfit the training data. Stronger regularization with `C=0.001` reduced the generalization gap and improved validation balanced accuracy.

## Local Development

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate