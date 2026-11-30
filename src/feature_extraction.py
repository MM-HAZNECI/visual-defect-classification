import cv2
import numpy as np
FEATURE_NAMES = (
    "mean_intensity",
    "texture_std",
    "edge_density",
    "local_contrast"
)

def extract_features(grayscale_image : np.ndarray) -> np.ndarray:
    mean_intensity = np.mean(grayscale_image)
    texture_std = np.std(grayscale_image)

    edges = cv2.Canny(grayscale_image,100,200)
    edge_density = np.count_nonzero(edges) / edges.size

    blurred_image = cv2.GaussianBlur(grayscale_image,(5,5),0)
    difference = cv2.absdiff(grayscale_image,blurred_image)
    local_contrast = np.mean(difference)

    return np.array(
        [
            mean_intensity,
            texture_std,
            edge_density,
            local_contrast,
        ],
        dtype=np.float32,
    )

def extract_hog_features(grayscale_image:np.ndarray) -> np.ndarray:
    resized_image = cv2.resize(grayscale_image,(128,128),interpolation=cv2.INTER_AREA)
    hog_descriptor = cv2.HOGDescriptor(
        (128,128),
        (16,16),
        (8,8),
        (8,8),
        9
    )
    hog_features = hog_descriptor.compute(resized_image)
    return hog_features.flatten().astype(np.float32)
