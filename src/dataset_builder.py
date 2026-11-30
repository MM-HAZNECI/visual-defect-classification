from pathlib import Path

import numpy as np

from feature_extraction import extract_features
from feature_extraction import extract_hog_features
from preprocessing import preprocess_image



CLASS_MAPPING = {
    "normal": 0,
    "kusurlu": 1,
}


def build_feature_dataset(
    raw_dir: Path,
    split: str,
    feature_set: str = "handcrafted",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    images_dir = raw_dir / "images" / split
    labels_dir = raw_dir / "labels" / split

    feature_rows = []
    targets = []
    filenames = []

    for image_path in sorted(images_dir.glob("*.jpg")):
        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.is_file():
            raise FileNotFoundError(
                f"Etiket dosyası bulunamadı: {label_path}"
            )

        if label_path.stat().st_size == 0:
            target = CLASS_MAPPING["normal"]
        else:
            target = CLASS_MAPPING["kusurlu"]

        grayscale_image = preprocess_image(image_path)

        if feature_set == "handcrafted":
            features = extract_features(grayscale_image)

        elif feature_set == "hog":
            features = extract_hog_features(grayscale_image)

        elif feature_set == "combined":
            handcrafted_features = extract_features(grayscale_image)
            hog_features = extract_hog_features(grayscale_image)

            features = np.concatenate(
                [handcrafted_features, hog_features]
            )

        else:
            raise ValueError(
                f"Geçersiz feature set: {feature_set}"
            )

        feature_rows.append(features)
        targets.append(target)
        filenames.append(image_path.name)

    feature_matrix = np.vstack(feature_rows)
    target_array = np.array(targets, dtype=np.int64)

    return feature_matrix, target_array, filenames