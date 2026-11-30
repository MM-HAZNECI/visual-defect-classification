from collections import Counter
from pathlib import Path

import cv2


project_dir = Path(__file__).resolve().parents[1]
images_dir = project_dir / "data" / "raw" / "images"

for split in ("train", "val", "test"):
    split_dir = images_dir / split

    if not split_dir.is_dir():
        print(f"\n{split}: Klasör bulunamadı: {split_dir}")
        continue

    files = [path for path in split_dir.iterdir() if path.is_file()]
    extensions = Counter(path.suffix.lower() for path in files)

    unreadable_files = []
    sample_path = None
    sample_image = None

    for path in files:
        if path.suffix.lower() != ".jpg":
            continue

        image = cv2.imread(str(path))
        if image is None:
            unreadable_files.append(path.name)
        elif sample_image is None:
            sample_path = path
            sample_image = image

    print(f"\n{split}: {len(files)} dosya")
    print("Uzantılar:", dict(extensions))
    print("Okunamayan JPG sayısı:", len(unreadable_files))

    for name in unreadable_files:
        print("Okunamadı:", name)

    if sample_image is not None:
        height, width, channels = sample_image.shape
        print("Örnek:", sample_path.name)
        print(f"Genişlik: {width}, Yükseklik: {height}, Kanal: {channels}")
    else:
        print("Okunabilir örnek JPG bulunamadı.")