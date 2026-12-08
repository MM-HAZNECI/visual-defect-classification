from pathlib import Path

import numpy as np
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

FEATURE_SET = "hog"
FROZEN_THRESHOLDS = (0.50, 0.20)

project_dir = Path(__file__).resolve().parents[1]
raw_dir = project_dir / "data" / "raw"

X_train, y_train, train_filenames = build_feature_dataset(raw_dir, "train", FEATURE_SET)
X_test, y_test, test_filenames = build_feature_dataset(raw_dir, "test", FEATURE_SET)

print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Test [normal, kusurlu]:", np.bincount(y_test, minlength=2))


def to_group(filename):
    return filename.split("_CAM1", maxsplit=1)[0]


train_groups = {to_group(filename) for filename in train_filenames}
test_groups = {to_group(filename) for filename in test_filenames}
common_groups = train_groups & test_groups
print("Train-test ortak grup:", len(common_groups))

if common_groups:
    raise ValueError(
        f"Train ve test arasında ortak parça var: {sorted(common_groups)[:5]}"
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

model_pipeline.fit(X_train, y_train)
test_proba = model_pipeline.predict_proba(X_test)[:, 1]

for threshold in FROZEN_THRESHOLDS:
    y_test_pred = (test_proba >= threshold).astype(int)

    print(f"\n========== TEST SONUCU | eşik = {threshold:.2f} ==========")
    print(f"Accuracy:          {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, y_test_pred):.4f}")

    print("\nConfusion matrix (satır: gerçek, sütun: tahmin) [normal, kusurlu]:")
    print(confusion_matrix(y_test, y_test_pred))

    print("\nClassification report:")
    print(
        classification_report(
            y_test, y_test_pred, target_names=["normal", "kusurlu"], digits=3
        )
    )

    wrong_indices = np.flatnonzero(y_test_pred != y_test)
    print("Hatalı tahmin sayısı:", len(wrong_indices))
    print("İlk 10 hatalı tahmin:")
    for index in wrong_indices[:10]:
        print(
            f"  gerçek={y_test[index]} tahmin={y_test_pred[index]} "
            f"olasılık={test_proba[index]:.3f} | {test_filenames[index]}"
        )
