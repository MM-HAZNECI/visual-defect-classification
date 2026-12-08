from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from feature_extraction import FEATURE_NAMES, extract_features
from preprocessing import preprocess_image

project_dir = Path(__file__).resolve().parents[1]
images_dir = project_dir / "data" / "raw" / "images" / "train"
labels_dir = project_dir / "data" / "raw" / "labels" / "train"

features_by_class = {
    "normal": [],
    "kusurlu": [],
}

for image_path in sorted(images_dir.glob("*.jpg")):
    label_path = labels_dir / f"{image_path.stem}.txt"

    if label_path.stat().st_size == 0:
        image_class = "normal"
    else:
        image_class = "kusurlu"

    grayscale_image = preprocess_image(image_path)
    features = extract_features(grayscale_image)

    features_by_class[image_class].append(features)

for image_class, feature_rows in features_by_class.items():
    feature_matrix = np.vstack(feature_rows)

    print(f"\n{image_class.upper()}")
    print("Görüntü sayısı:", len(feature_rows))

    for feature_index, feature_name in enumerate(FEATURE_NAMES):
        values = feature_matrix[:, feature_index]

        print(
            f"{feature_name}: "
            f"ortalama={np.mean(values):.4f}, "
            f"medyan={np.median(values):.4f}, "
            f"standart_sapma={np.std(values):.4f}"
        )

normal_features = np.vstack(features_by_class["normal"])
defective_features = np.vstack(features_by_class["kusurlu"])

figure, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

for feature_index, feature_name in enumerate(FEATURE_NAMES):
    axis = axes[feature_index]

    axis.hist(
        normal_features[:, feature_index],
        bins=30,
        alpha=0.6,
        density=True,
        label="Normal",
    )

    axis.hist(
        defective_features[:, feature_index],
        bins=30,
        alpha=0.6,
        density=True,
        label="Kusurlu",
    )

    axis.set_title(feature_name)
    axis.set_xlabel("Özellik değeri")
    axis.set_ylabel("Yoğunluk")
    axis.legend()

output_dir = project_dir / "reports" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "feature_distributions.png"

figure.suptitle("Normal ve Kusurlu Görüntülerin Özellik Dağılımları")
figure.tight_layout()
figure.savefig(output_path, dpi=150)

print(f"\nGrafik kaydedildi: {output_path}")
