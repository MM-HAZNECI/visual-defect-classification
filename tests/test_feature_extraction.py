import numpy as np

from feature_extraction import extract_hog_features


def test_hog_returns_expected_feature_vector():
    grayscale_image = np.zeros(
        (512, 512),
        dtype=np.uint8,
    )

    features = extract_hog_features(grayscale_image)

    assert features.shape == (8100,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
