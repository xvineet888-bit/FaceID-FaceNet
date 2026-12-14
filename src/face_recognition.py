
"""Distance-based matching helpers for FaceNet embeddings."""

import numpy as np

from src.facenet_engine import (
    cosine_distances,
    EMBEDDING_SIZE,
    MATCH_THRESHOLD,
)

DEFAULT_TOLERANCE = MATCH_THRESHOLD


def recognize_faces(
    known_face_encodings,
    face_encoding,
    tolerance=DEFAULT_TOLERANCE
):
    """Return the closest matching index or None."""
    known = np.asarray(known_face_encodings, dtype=np.float32)
    query = np.asarray(face_encoding, dtype=np.float32)

    if known.size == 0:
        return None

    if (
        known.ndim != 2
        or known.shape[1] != EMBEDDING_SIZE
        or query.shape != (EMBEDDING_SIZE,)
    ):
        raise ValueError(
            "Known and query encodings must have 512 values per face."
        )

    if not 0.0 < tolerance <= 2.0:
        raise ValueError(
            "tolerance must be greater than 0 and at most 2."
        )

    distances = cosine_distances(known, query)
    best = int(np.argmin(distances))

    return best if distances[best] <= tolerance else None


def main():
    raise SystemExit(
        "Use `python -m src.prepare_dataset` to create encodings for a labeled dataset."
    )


if __name__ == "__main__":
    main()
