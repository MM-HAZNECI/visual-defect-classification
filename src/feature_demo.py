from pathlib import Path

from feature_extraction import FEATURE_NAMES, extract_features
from preprocessing import preprocess_image

project_dir = Path(__file__).resolve().parents[1]
train_images_dir = project_dir / "data" / "raw" / "images" / "train"

samples = {
    "normal": (
        "00613_S57442-41-_CAM1_CAP4_UPPER_OK_png."
        "rf.c51106b423751d1b1803c532cb8eb6e5.jpg"
    ),
    "kusurlu": (
        "00035_S57993-31-_CAM1_CAP4_LOWER_NG_png."
        "rf.b839ea874e927c09d062aecf4ecc7329.jpg"
    ),
}

for label, filename in samples.items():
    image_path = train_images_dir / filename

    grayscale_image = preprocess_image(image_path)
    features = extract_features(grayscale_image)

    print(f"\n{label.upper()}")

    for feature_name, feature_value in zip(FEATURE_NAMES, features):
        print(f"{feature_name}: {feature_value:.4f}")
