"""Facial feature extraction using FaceNet."""

import cv2
from .facenet_engine import extract_faces


def extract_features(image, face=None):
    """Return FaceNet embeddings for detected faces."""
    if image is None or not hasattr(image, "shape") or image.size == 0:
        raise ValueError("Image is empty or invalid.")

    if image.dtype != "uint8":
        image = image.clip(0, 255).astype("uint8")

    if image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError("Expected a grayscale or BGR image.")

    locations, embeddings = extract_faces(rgb)

    if face is None:
        return embeddings

    for location, embedding in zip(locations, embeddings):
        if tuple(location) == tuple(face):
            return embedding

    raise ValueError("Requested face was not detected.")