from pathlib import Path

import joblib
import numpy as np

from feature_extraction import extract_hog_features
from preprocessing import preprocess_image

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "defect_classifier.joblib"


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {model_path}. Önce src/train_final_model.py çalıştırın."
        )
    return joblib.load(model_path)


def predict_image(image_path: Path, model_bundle: dict) -> dict:
    grayscale_image = preprocess_image(image_path)
    features = extract_hog_features(grayscale_image).reshape(1, -1)

    # macOS Accelerate BLAS, doğru sonuç verdiği halde sahte matmul uyarıları üretiyor.
    # Uyarıları sadece burada susturuyor, sonucun sonlu olduğunu ayrıca doğruluyoruz.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        probabilities = model_bundle["pipeline"].predict_proba(features)

    if not np.isfinite(probabilities).all():
        raise ValueError(f"Model geçersiz olasılık üretti (NaN/inf): {image_path}")

    defect_probability = float(probabilities[0, 1])
    is_defective = defect_probability >= model_bundle["decision_threshold"]

    return {
        "filename": Path(image_path).name,
        "label": model_bundle["class_names"][int(is_defective)],
        "defect_probability": round(defect_probability, 4),
    }


if __name__ == "__main__":
    import sys

    bundle = load_model_bundle()
    for path_text in sys.argv[1:]:
        print(predict_image(Path(path_text), bundle))