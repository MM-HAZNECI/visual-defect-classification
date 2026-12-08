from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset_builder import build_feature_dataset

project_dir = Path(__file__).resolve().parents[1]
raw_dir = project_dir / "data" / "raw"
FEATURE_SET = "hog"

X_train, y_train, train_filenames = build_feature_dataset(
    raw_dir,
    "train",
    FEATURE_SET,
)
X_val, y_val, val_filenames = build_feature_dataset(
    raw_dir,
    "val",
    FEATURE_SET,
)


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


print("Feature set:", FEATURE_SET)

model_pipeline.fit(X_train, y_train)

y_train_pred = model_pipeline.predict(X_train)
y_val_pred = model_pipeline.predict(X_val)

print(
    "Train balanced accuracy:",
    balanced_accuracy_score(y_train, y_train_pred),
)

print("Train X şekli:", X_train.shape)
print("Validation X şekli:", X_val.shape)

print("\nAccuracy:", accuracy_score(y_val, y_val_pred))
print(
    "Balanced accuracy:",
    balanced_accuracy_score(y_val, y_val_pred),
)

print("\nConfusion matrix:")
print(confusion_matrix(y_val, y_val_pred))

print("\nClassification report:")
print(
    classification_report(
        y_val,
        y_val_pred,
        target_names=["normal", "kusurlu"],
    )
)
