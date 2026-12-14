
"""Shared paths and FaceNet embedding persistence helpers."""

from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

EMBEDDING_SIZE = 512

ENCODINGS_PATH = PROCESSED_DIR / "facenet_encodings.npy"
LABELS_PATH = PROCESSED_DIR / "facenet_labels.npy"
CLASSIFIER_PATH = MODELS_DIR / "facenet_recognition_model.pkl"


def save_encodings(encodings, labels, enc_file=ENCODINGS_PATH, label_file=LABELS_PATH):
    """Save aligned FaceNet embeddings and labels."""
    encodings = np.asarray(encodings, dtype=np.float32)
    labels = np.asarray(labels, dtype=str)

    if encodings.size == 0:
        encodings = np.empty((0, EMBEDDING_SIZE), dtype=np.float32)

    if encodings.ndim != 2 or encodings.shape[1] != EMBEDDING_SIZE:
        raise ValueError("Expected FaceNet embeddings with shape (n, 512).")

    if labels.ndim != 1 or len(encodings) != len(labels):
        raise ValueError("The number of face encodings must match the number of labels.")

    if not np.isfinite(encodings).all():
        raise ValueError("Embeddings contain invalid values.")

    Path(enc_file).parent.mkdir(parents=True, exist_ok=True)
    Path(label_file).parent.mkdir(parents=True, exist_ok=True)

    np.save(enc_file, encodings)
    np.save(label_file, labels)


def load_encodings(enc_file=ENCODINGS_PATH, label_file=LABELS_PATH):
    """Load and validate aligned FaceNet embeddings and labels."""
    if not Path(enc_file).is_file() or not Path(label_file).is_file():
        raise FileNotFoundError(
            "FaceNet encodings are missing. Run `python -m src.prepare_dataset` first."
        )

    encodings = np.load(enc_file, allow_pickle=False)
    labels = np.load(label_file, allow_pickle=False)

    if encodings.ndim != 2 or encodings.shape[1] != EMBEDDING_SIZE:
        raise ValueError("Expected FaceNet embeddings with shape (n, 512).")

    if labels.ndim != 1 or len(encodings) != len(labels):
        raise ValueError("Encoding and label files contain different numbers of entries.")

    if not np.isfinite(encodings).all():
        raise ValueError("Embeddings contain invalid values.")

    if len(encodings) == 0:
        raise ValueError("No face encodings are available.")

    return encodings, labels
