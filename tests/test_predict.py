import cv2
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from predict import load_model_bundle, predict_image, predict_images


def make_test_bundle(threshold=0.5):
    rng = np.random.default_rng(42)
    X = rng.random((20, 8100))
    y = np.array([0, 1] * 10)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(solver="liblinear", max_iter=1000)),
        ]
    )
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        pipeline.fit(X, y)

    return {
        "pipeline": pipeline,
        "feature_set": "hog",
        "decision_threshold": threshold,
        "class_names": ["normal", "kusurlu"],
    }


def write_test_image(folder):
    image = np.full((512, 512, 3), 128, dtype=np.uint8)
    image_path = folder / "sample.jpg"
    assert cv2.imwrite(str(image_path), image)
    return image_path


def test_predict_image_returns_valid_result(tmp_path):
    result = predict_image(write_test_image(tmp_path), make_test_bundle())

    assert set(result) == {"filename", "label", "defect_probability"}
    assert result["filename"] == "sample.jpg"
    assert result["label"] in ("normal", "kusurlu")
    assert 0.0 <= result["defect_probability"] <= 1.0


def test_predict_image_uses_threshold_from_bundle(tmp_path):
    image_path = write_test_image(tmp_path)

    always_defective = predict_image(image_path, make_test_bundle(threshold=0.0))
    never_defective = predict_image(image_path, make_test_bundle(threshold=1.01))

    assert always_defective["label"] == "kusurlu"
    assert never_defective["label"] == "normal"


def test_load_model_bundle_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_bundle(tmp_path / "olmayan_model.joblib")


def test_predict_images_keeps_valid_results_when_one_file_is_broken(tmp_path):
    valid_path = write_test_image(tmp_path)
    broken_path = tmp_path / "broken.jpg"
    broken_path.write_bytes(b"not a real image")

    results = predict_images([valid_path, broken_path], make_test_bundle())

    assert len(results) == 2
    assert results[0]["status"] == "success"
    assert results[0]["label"] in ("normal", "kusurlu")
    assert results[1]["status"] == "error"
    assert results[1]["filename"] == "broken.jpg"
    assert "label" not in results[1]
