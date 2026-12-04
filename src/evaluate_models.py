from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset_builder import build_feature_dataset

project_dir = Path(__file__).resolve().parents[1]
raw_dir = project_dir / "data" / "raw"

X_train, y_train, train_filenames = build_feature_dataset(
    raw_dir,
    "train",
    "hog",
)

groups = np.array(
    [filename.split("_CAM1", maxsplit=1)[0] for filename in train_filenames]
)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("Grup sayısı:", len(np.unique(groups)))

mixed_label_groups = []

for group_id in np.unique(groups):
    group_mask = groups == group_id
    group_labels = np.unique(y_train[group_mask])

    if len(group_labels) > 1:
        mixed_label_groups.append(group_id)

print("Karışık etiketli grup sayısı:", len(mixed_label_groups))
print("Karışık etiketli gruplar:", mixed_label_groups[:10])


def build_models():
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    C=0.001,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                    solver="liblinear",
                )),
            ]
        ),
        "SVM(RBF)":Pipeline(
            [
                ("scaler",StandardScaler()),
                ("model",SVC(
                    kernel="rbf",
                    C=1.0,
                    class_weight="balanced",
                )),
            ]
        ),
        "Random Forest":RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=32,
            n_jobs=-1
        ),
    }


print("Modeller:", list(build_models().keys()))

cv_scores = {}
for model_name in build_models():
    cv_scores[model_name] = []

print("Boş skor tablosu:", cv_scores)

cross_validator = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

overall_normal_ratio = np.mean(y_train == 0)
print(f"\nGenel normal oranı: {overall_normal_ratio:.3f}")

for fold_index, (training_indices, validation_indices) in enumerate(
    cross_validator.split(X_train, y_train, groups)
):
    training_groups = set(groups[training_indices])
    validation_groups = set(groups[validation_indices])
    common_groups = training_groups & validation_groups

    training_counts = np.bincount(y_train[training_indices], minlength=2)
    validation_counts = np.bincount(y_train[validation_indices], minlength=2)
    validation_normal_ratio = validation_counts[0] / len(validation_indices)

    print(f"\nFold {fold_index + 1}")
    print("Train görüntü:", len(training_indices), "| Validation görüntü:", len(validation_indices))
    print("Train grup:", len(training_groups), "| Validation grup:", len(validation_groups))
    print("Ortak grup:", len(common_groups))
    print("Train [normal, kusurlu]:", training_counts)
    print("Validation [normal, kusurlu]:", validation_counts)
    print(f"Validation normal oranı: {validation_normal_ratio:.3f}")

    X_fold_train = X_train[training_indices]
    y_fold_train = y_train[training_indices]
    X_fold_val = X_train[validation_indices]
    y_fold_val = y_train[validation_indices]

    print("X_fold_train:", X_fold_train.shape, "| X_fold_val:", X_fold_val.shape)

    models = build_models()
    for model_name, model_pipeline in models.items():
        model_pipeline.fit(X_fold_train, y_fold_train)
        y_fold_pred = model_pipeline.predict(X_fold_val)
        fold_score = balanced_accuracy_score(y_fold_val, y_fold_pred)
        cv_scores[model_name].append(fold_score)
        print(f"{model_name}: {fold_score:.4f}")
        print("  Tahmin [normal, kusurlu]:", np.bincount(y_fold_pred, minlength=2))

print("\n=== Cross-validation özeti (balanced accuracy) ===")
for model_name, scores in cv_scores.items():
    print(f"{model_name}: ortalama={np.mean(scores):.4f}, std={np.std(scores):.4f}")