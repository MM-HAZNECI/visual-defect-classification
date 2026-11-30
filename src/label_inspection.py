from pathlib import Path

project_dir = Path(__file__).resolve().parents[1]
raw_dir = project_dir / "data" / "raw"

for split in ("train", "val", "test"):
    images_dir = raw_dir / "images" / split
    labels_dir = raw_dir / "labels" / split

    missing_labels = []
    normal_count = 0
    defective_count = 0

    for image_path in images_dir.glob("*.jpg"):
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            missing_labels.append(image_path.name)
            continue
        if label_path.stat().st_size == 0:
            normal_count += 1
        else:
            defective_count += 1
    print(split, "normal:", normal_count, "kusurlu:", defective_count)
    print(split, "etiketi eksik görüntü:", len(missing_labels))
