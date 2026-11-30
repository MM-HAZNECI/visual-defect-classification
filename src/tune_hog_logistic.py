from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset_builder import build_feature_dataset

project_dir = Path(__file__).resolve().parents[1]
raw_dir = project_dir / "data" / "raw"

X_train,y_train,_ = build_feature_dataset(
    raw_dir,
    "train",
    "hog",
)

X_val,y_val,_ = build_feature_dataset(
    raw_dir ,
    "val",
    "hog"
)

print("Train:",X_train.shape,y_train.shape)
print("Validation:",X_val.shape,y_val.shape)

C_VALUES = (0.001,0.01,0.1,1.0)

for c_value in C_VALUES:
    print("Denenen C:",c_value)
    model_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    model_pipeline.fit(X_train,y_train)
    y_train_pred = model_pipeline.predict(X_train)
    y_val_pred = model_pipeline.predict(X_val)

    train_score = balanced_accuracy_score(
            y_train,
            y_train_pred
        )

    val_score = balanced_accuracy_score(
            y_val,
            y_val_pred
        )
    generalization_gap = train_score-val_score
    print(
            f"C={c_value:<5} | "
            f"train={train_score:.4f} | "
            f"validation={val_score:.4f} | "
            f"fark={generalization_gap:.4f}"
        )
