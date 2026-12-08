import cv2
import numpy as np
import pytest

from preprocessing import preprocess_image


def test_preprocess_converts_color_image_to_grayscale(tmp_path):
    color_image = np.zeros(
        (32, 32, 3),
        dtype=np.uint8,
    )
    color_image[:, :, 2] = 255

    image_path = tmp_path / "sample.png"
    image_written = cv2.imwrite(
        str(image_path),
        color_image,
    )

    assert image_written is True

    grayscale_image = preprocess_image(image_path)

    assert grayscale_image.shape == (32, 32)
    assert grayscale_image.ndim == 2
    assert grayscale_image.dtype == np.uint8


def test_preprocess_rejects_unreadable_image(tmp_path):
    invalid_image_path = tmp_path / "invalid.jpg"
    invalid_image_path.write_bytes(b"not a real image")

    with pytest.raises(
        ValueError,
        match="Goruntu Okunamadı",
    ):
        preprocess_image(invalid_image_path)
