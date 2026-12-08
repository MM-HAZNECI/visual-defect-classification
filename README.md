
# Visual Defect Classification

![Surface Inspector web UI](docs/images/web-ui.png)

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

## Data Summary

| Split | Images | Normal | Defective | Physical part groups |
|---|---:|---:|---:|---:|
| Train | 1195 | 183 | 1012 | 239 |
| Validation | 150 | 36 | 114 | 30 |
| Test | 150 | 25 | 125 | 30 |

- Every physical part appears in exactly five images (different captures of the same part). The group ID is extracted from the filename (`<sequence>_<part code>`).
- No part group is shared between train, validation and test.
- The classes are strongly imbalanced, so **balanced accuracy** is the primary metric. Accuracy alone is misleading: a model that predicts "defective" for every image reaches about 85% accuracy on the training distribution.

## Target Definition and a Known Label Conflict

The binary target used in V1 is derived from the annotation files:

- Empty label file → **normal** (0)
- Label file with at least one defect polygon → **defective** (1)

The filenames also contain an `OK` / `NG` tag. This tag is constant within each part group, so it behaves like a **part-level pass/fail decision**. The polygon labels are **image-level** and mark every visible anomaly.

The two sources disagree on a large share of the data:

| Split | Filename OK + defect polygon | Filename NG + no polygon | Conflicting images |
|---|---:|---:|---:|
| Train | 393 | 41 | 434 / 1195 (36%) |
| Validation | 53 | 19 | 72 / 150 (48%) |
| Test | 55 | 20 | 75 / 150 (50%) |

The meaning of the `OK` / `NG` tag is not documented by the dataset source, so this is reported as an observation, not as a confirmed labeling error. V1 therefore answers the question *"Does this image contain an annotated surface anomaly?"*, which is not necessarily the same as *"Should this part be rejected?"*.

## Evaluation Protocol

1. Feature and hyperparameter choices were made on the training data and the validation split.
2. Models were compared with **5-fold StratifiedGroupKFold** cross-validation on the training split (`shuffle=True`, `random_state=42`).
   - **Group:** all five images of a physical part stay in the same fold. Otherwise the model could recognize the part's surface instead of the defect (group leakage), and the validation score would be optimistic.
   - **Stratified:** the normal/defective ratio is kept similar across folds where the group constraint allows it.
   - Fold audit: zero shared groups between train and validation in every fold. Validation normal ratio ranged from 6.8% to 19.2% (overall 15.3%). The fold with the fewest normal images (16) produces a noisier score.
3. Preprocessing (StandardScaler) is inside a scikit-learn `Pipeline`, so it is fitted only on the training part of each fold.
4. All decisions, including the decision thresholds, were **frozen before the test set was used**. The test set was evaluated once.

## Validation Split Baseline (feature and C selection)

| Feature Set | Logistic Regression C | Validation Accuracy | Validation Balanced Accuracy |
|---|---:|---:|---:|
| Handcrafted features | 1.0 | 0.667 | 0.667 |
| HOG | 1.0 | 0.687 | 0.594 |
| HOG | 0.001 | 0.700 | 0.746 |

The HOG model with `C=1.0` reached 1.00 training balanced accuracy and overfit. Stronger regularization (`C=0.001`) reduced the generalization gap. Because the validation split was used for this selection, it is no longer an unbiased estimate.

## Cross-Validation Results (HOG features, balanced accuracy)

| Model | Mean | Std |
|---|---:|---:|
| **Logistic Regression** (C=0.001, class_weight="balanced") | **0.708** | 0.051 |
| SVM, RBF kernel (C=1.0, class_weight="balanced", untuned) | 0.615 | 0.042 |
| Random Forest (300 trees, class_weight="balanced") | 0.498 | 0.004 |

- Random Forest predicted "defective" for almost every image (e.g. 0 normal predictions out of 240 in a fold), which gives a balanced accuracy of 0.50.
- SVM used default hyperparameters, while the Logistic Regression C value had been tuned, so this comparison favors Logistic Regression.
- The single validation split reported 0.746 for the same Logistic Regression model. Cross-validation shows that a realistic estimate is closer to 0.71, with fold-to-fold variation of about ±0.05.

## Decision Threshold Analysis

Out-of-fold probabilities from the Logistic Regression cross-validation were used to study the trade-off between missing defects and rejecting good parts:

| Threshold | Defective recall | Normal recall | Balanced accuracy |
|---:|---:|---:|---:|
| 0.20 | 0.935 | 0.219 | 0.577 |
| 0.30 | 0.851 | 0.426 | 0.639 |
| 0.40 | 0.725 | 0.617 | 0.671 |
| **0.50** | 0.572 | 0.836 | **0.704** |
| 0.60 | 0.398 | 0.945 | 0.672 |

Selection rule: catch at least 90% of defective images, and among those thresholds keep the highest normal recall. This selects **0.20**, but at that point about 78% of normal images are flagged as defective. No threshold gives good recall on both classes at the same time, which indicates a limitation of the model and features rather than of the threshold. Two operating points were frozen for the test: **0.50** (best balanced accuracy) and **0.20** (90% defect recall target).

## Final Test Results (evaluated once)

| Threshold | Accuracy | Balanced accuracy | Normal recall | Defective recall |
|---:|---:|---:|---:|---:|
| 0.50 | 0.593 | **0.644** | 0.720 (18/25) | 0.568 (71/125) |
| 0.20 | 0.793 | 0.572 | 0.240 (6/25) | 0.904 (113/125) |

- Defective recall on the test set closely matches the cross-validation estimate at both thresholds.
- Normal recall at 0.50 is lower than in cross-validation (0.72 vs 0.84). The test set contains only 25 normal images, so the difference corresponds to three images.
- At 0.20, accuracy looks better (0.79) only because most images are predicted as defective; balanced accuracy shows that this operating point is worse.

## Error Analysis

Out-of-fold predictions on the training split (threshold 0.50) were compared with the label/filename conflict described above:

| | Value |
|---|---:|
| Total errors | 463 / 1195 |
| Errors on conflicting images | 215 (46%) |
| Error rate, non-conflicting images | 0.326 |
| Error rate, conflicting images | 0.495 |
| Agreement with polygon labels (balanced accuracy) | 0.704 |
| Agreement with filename OK/NG tags (balanced accuracy) | 0.609 |

Interpretation:

- Conflicting images are much harder: the model is close to random on them.
- The model follows the polygon labels more than the filename tags, so it did learn the intended target.
- Even on non-conflicting images, about one prediction in three is wrong. The handcrafted HOG representation is a limiting factor on its own.

## Limitations and Next Steps

- **Model capacity:** HOG + Logistic Regression reaches about 0.64–0.71 balanced accuracy. V2 will learn features directly from images with a CNN (PyTorch, transfer learning).
- **Target definition:** the part-level `OK` / `NG` decision and the image-level polygons disagree on about 36% of training images. A part-level model that aggregates the five captures of each part is planned.
- **SVM** was not tuned; a fair comparison would tune its hyperparameters inside cross-validation.
- **Known warning:** scikit-learn emits `RuntimeWarning` messages from a matrix multiplication during Logistic Regression training on this setup. Results are produced and reproducible; the cause is still to be investigated.
- Planned engineering work: model persistence, MLflow experiment tracking, batch inference, FastAPI service, Docker image.

## Development Status

**Status:** V1 classical ML evaluation completed; model persistence, batch inference and a FastAPI service are available.

Completed work:

- Dataset inventory, image readability and image-to-label consistency checks.
- Binary label extraction from YOLO segmentation annotations.
- Shared grayscale preprocessing and feature extraction (handcrafted features and HOG).
- Logistic Regression baseline and regularization analysis.
- Group-aware cross-validation and model comparison (Logistic Regression, SVM, Random Forest).
- Out-of-fold decision threshold analysis.
- One-time final test evaluation with frozen settings.
- Error analysis of the label/filename conflict.
- Model persistence: the frozen model is saved with joblib together with its decision threshold, class names and scikit-learn version.
- Single-image and batch inference with per-file error handling (partial success).
- FastAPI service with `/health` and `/predict` endpoints, and a web UI served at `/`.
- Docker image for the API, built and smoke-tested in CI.
- MLflow experiment tracking for cross-validation runs and the final model.
- Unit tests with pytest (prediction, batch handling, API) and CI with GitHub Actions (Python 3.12).
- Linting and formatting with Ruff, enforced in CI.

## Local Development

Create and activate a virtual environment (Python 3.12):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Run the tests:

```bash
python -m pytest -v
```

Check linting and formatting (also enforced in CI):

```bash
ruff check src tests
ruff format --check src tests
```

Run the experiments (the dataset must be placed under `data/raw/`):

```bash
python src/train_baseline.py      # validation-split baseline
python src/evaluate_models.py     # group-aware CV, thresholds, error analysis
python src/evaluate_test.py       # one-time final test evaluation
```

## Running the API

Train and save the final model once (requires the dataset under `data/raw/`):

```bash
python src/train_final_model.py
```

Start the API:

```bash
uvicorn api:app --app-dir src --reload
```

A web interface for drag-and-drop batch inspection is available at `http://127.0.0.1:8000/`. It calls the same `/predict` endpoint as any other client.

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

Example request with two files:

```bash
curl -F "files=@image_1.jpg" -F "files=@image_2.jpg" http://127.0.0.1:8000/predict
```

Example response:

```json
{
  "total": 2,
  "succeeded": 1,
  "failed": 1,
  "results": [
    {"filename": "image_1.jpg", "label": "kusurlu", "defect_probability": 0.7207, "status": "success"},
    {"filename": "image_2.jpg", "status": "error", "error": "Görüntü dosyası okunamadı veya geçerli bir görüntü değil."}
  ]
}
```

Design notes:

- The model is loaded once at startup. If the model file is missing, `/health` reports `"model_loaded": false` and `/predict` returns HTTP 503.
- Uploaded files are written to a temporary directory under server-generated names, so client-supplied filenames are never used as file system paths (path traversal protection). The temporary directory is removed after each request.
- An unreadable file is reported as an error for that file only; it is never labeled as normal or defective. Error messages returned to clients do not include internal file paths.
- The decision threshold is read from the saved model bundle, not hard-coded in the API.

## Running with Docker

Build the image:

```bash
docker build -t visual-defect-classifier:0.1.0 .
```

Run the API, mounting the trained model from the host (create it first with `python src/train_final_model.py`):

```bash
docker run --rm -p 8000:8000 -v "$(pwd)/models:/app/models:ro" visual-defect-classifier:0.1.0
```

Then open `http://127.0.0.1:8000/` for the web UI or `http://127.0.0.1:8000/docs` for the API documentation.

Design notes:

- The image contains the code and its dependencies, but not the model file. The model is mounted read-only at runtime, so a new model can be deployed without rebuilding the image, and the image can be built in CI where no model exists.
- Dependencies are installed before the source code is copied, so code changes reuse the cached dependency layer.
- The server runs as a non-root user inside the container.
- `opencv-python-headless` is used because the service never opens GUI windows.
- Predictions from the container match the local environment (for example, 0.411 defect probability for the same test image on macOS and in the Linux container).
- CI builds the image and checks that the container starts and answers `/health`.

## Experiment Tracking (MLflow)

Cross-validation runs and the final model are tracked with MLflow in a local SQLite store (`mlflow.db`, not committed).

```bash
python src/evaluate_models.py      # logs one run per model: parameters, mean/std and per-fold balanced accuracy
python src/train_final_model.py    # logs the final model's parameters and the saved model file as an artifact
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Open `http://127.0.0.1:5001` and switch to "Model training" to compare runs.

Design notes:

- MLflow is a development dependency (`requirements-dev.txt`). It is not installed in the API image, which only needs what serving requires.
- Model parameters are read from the fitted pipeline instead of being typed again, so the logged values cannot drift from the trained model.
- The final model file used by the API is stored as an MLflow artifact, so the deployed model can be traced back to its parameters and library versions.

