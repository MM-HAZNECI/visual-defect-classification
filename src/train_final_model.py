import json
from pathlib import Path

import joblib
import mlflow
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset_builder import build_feature_dataset

FEATURE_SET = "hog"
DECISION_THRESHOLD = 0.50

project_dir = Path(__file__).resolve().parents[1]
raw_dir = project_dir / "data" / "raw"
models_dir = project_dir / "models"
models_dir.mkdir(exist_ok=True)

X_train, y_train, _ = build_feature_dataset(raw_dir, "train", FEATURE_SET)
print("Eğitim verisi:", X_train.shape)

model_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                C=0.001,
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
                solver="liblinear",
            ),
        ),
    ]
)
model_pipeline.fit(X_train, y_train)

model_bundle = {
    "pipeline": model_pipeline,
    "feature_set": FEATURE_SET,
    "decision_threshold": DECISION_THRESHOLD,
    "class_names": ["normal", "kusurlu"],
    "sklearn_version": sklearn.__version__,
}

model_path = models_dir / "defect_classifier.joblib"
joblib.dump(model_bundle, model_path)
print("Model kaydedildi:", model_path)

metadata = {key: value for key, value in model_bundle.items() if key != "pipeline"}

print("Metadata:", json.dumps(metadata, indent=2))


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("visual-defect-classification")

with mlflow.start_run(run_name="final-model"):
    model_params = model_pipeline.named_steps["model"].get_params()
    mlflow.log_params({f"lr_{key}": value for key, value in model_params.items()})
    mlflow.log_params(
        {
            "feature_set": FEATURE_SET,
            "decision_threshold": DECISION_THRESHOLD,
            "training_images": X_train.shape[0],
            "sklearn_version": sklearn.__version__,
        }
    )
    mlflow.log_artifact(str(model_path), artifact_path="model")

print("MLflow 'final-model' run'ı kaydedildi.")
