from pathlib import Path

import mlflow
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset_builder import build_feature_dataset

TARGET_DEFECTIVE_RECALL = 0.90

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
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }


print("Modeller:", list(build_models().keys()))

cv_scores = {}
for model_name in build_models():
    cv_scores[model_name] = []

cross_validator = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

overall_normal_ratio = np.mean(y_train == 0)
print(f"\nGenel normal oranı: {overall_normal_ratio:.3f}")

lr_oof_proba = np.zeros(len(y_train))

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
    print(
        "Train görüntü:",
        len(training_indices),
        "| Validation görüntü:",
        len(validation_indices),
    )
    print(
        "Train grup:",
        len(training_groups),
        "| Validation grup:",
        len(validation_groups),
    )
    print("Ortak grup:", len(common_groups))
    print("Train [normal, kusurlu]:", training_counts)
    print("Validation [normal, kusurlu]:", validation_counts)
    print(f"Validation normal oranı: {validation_normal_ratio:.3f}")

    X_fold_train = X_train[training_indices]
    y_fold_train = y_train[training_indices]
    X_fold_val = X_train[validation_indices]
    y_fold_val = y_train[validation_indices]

    models = build_models()
    for model_name, model_pipeline in models.items():
        model_pipeline.fit(X_fold_train, y_fold_train)
        y_fold_pred = model_pipeline.predict(X_fold_val)
        fold_score = balanced_accuracy_score(y_fold_val, y_fold_pred)
        cv_scores[model_name].append(fold_score)
        print(f"{model_name}: {fold_score:.4f}")
        print("  Tahmin [normal, kusurlu]:", np.bincount(y_fold_pred, minlength=2))

        if model_name == "Logistic Regression":
            lr_oof_proba[validation_indices] = model_pipeline.predict_proba(X_fold_val)[
                :, 1
            ]

print("\n=== Cross-validation özeti (balanced accuracy) ===")
for model_name, scores in cv_scores.items():
    print(f"{model_name}: ortalama={np.mean(scores):.4f}, std={np.std(scores):.4f}")

print("\n=== Logistic Regression out-of-fold olasılıkları ===")
print("min =", lr_oof_proba.min().round(3), "| max =", lr_oof_proba.max().round(3))
print("İlk 5:", lr_oof_proba[:5].round(3))

print(f"\n=== Eşik taraması (hedef: kusurlu recall >= {TARGET_DEFECTIVE_RECALL}) ===")
print("eşik | kusurlu recall | normal recall | balanced acc")

best_threshold = None
best_normal_recall = -1.0

for threshold in np.arange(0.05, 0.96, 0.05):
    y_threshold_pred = (lr_oof_proba >= threshold).astype(int)
    defective_recall = recall_score(y_train, y_threshold_pred, pos_label=1)
    normal_recall = recall_score(y_train, y_threshold_pred, pos_label=0)
    balanced_score = (defective_recall + normal_recall) / 2

    print(
        f"{threshold:.2f} | {defective_recall:.3f}          | {normal_recall:.3f}         | {balanced_score:.3f}"
    )

    if (
        defective_recall >= TARGET_DEFECTIVE_RECALL
        and normal_recall > best_normal_recall
    ):
        best_threshold = threshold
        best_normal_recall = normal_recall

if best_threshold is None:
    print("\nHedefi sağlayan eşik bulunamadı.")
else:
    print(
        f"\nSeçilen eşik: {best_threshold:.2f} (normal recall = {best_normal_recall:.3f})"
    )

print("\n=== Hata analizi: label ile dosya adı çelişkisi (OOF, eşik 0.50) ===")

filename_tags = np.array(
    [1 if "_NG_" in filename else 0 for filename in train_filenames]
)
oof_pred = (lr_oof_proba >= 0.5).astype(int)

is_conflict = filename_tags != y_train
is_error = oof_pred != y_train

print("Toplam görüntü:", len(y_train))
print("Çelişkili görüntü:", is_conflict.sum())
print("Toplam hatalı tahmin:", is_error.sum())
print("Hataların çelişkili görüntülerden gelen kısmı:", (is_error & is_conflict).sum())
print(f"Hata oranı | çelişkisiz görüntüler: {is_error[~is_conflict].mean():.3f}")
print(f"Hata oranı | çelişkili görüntüler:  {is_error[is_conflict].mean():.3f}")

print(
    f"\nTahmin, label ile uyumu (balanced acc):      {balanced_accuracy_score(y_train, oof_pred):.3f}"
)
print(
    f"Tahmin, dosya adı ile uyumu (balanced acc):  {balanced_accuracy_score(filename_tags, oof_pred):.3f}"
)

print("\n=== MLflow'a kaydediliyor ===")
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("visual-defect-classification")

for model_name, scores in cv_scores.items():
    with mlflow.start_run(run_name=f"cv-{model_name}"):
        mlflow.log_params(
            {
                "model": model_name,
                "estimator": str(build_models()[model_name])[:500],
                "feature_set": "hog",
                "cv_method": "StratifiedGroupKFold",
                "n_splits": 5,
                "cv_random_state": 42,
            }
        )
        mlflow.log_metric("cv_balanced_accuracy_mean", float(np.mean(scores)))
        mlflow.log_metric("cv_balanced_accuracy_std", float(np.std(scores)))
        for fold_number, score in enumerate(scores, start=1):
            mlflow.log_metric("fold_balanced_accuracy", float(score), step=fold_number)

print("MLflow kayıtları tamamlandı.")
