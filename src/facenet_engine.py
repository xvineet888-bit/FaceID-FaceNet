
import threading

import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

DEVICE = torch.device("cpu")
EMBEDDING_SIZE = 512
MATCH_THRESHOLD = 0.25

torch.set_num_threads(4)

detector = MTCNN(
    image_size=160,
    margin=0,
    keep_all=True,
    post_process=True,
    device=DEVICE
)

model = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(DEVICE)

_lock = threading.Lock()


@torch.inference_mode()
def extract_faces(rgb_image):
    image = Image.fromarray(rgb_image).convert("RGB")

    with _lock:
        boxes, probs = detector.detect(image)

        if boxes is None or len(boxes) == 0:
            return [], np.empty((0, EMBEDDING_SIZE), dtype=np.float32)

        # Filter low-confidence face detections
        valid = np.asarray(probs, dtype=np.float32) >= 0.95
        boxes = boxes[valid]

        if len(boxes) == 0:
            return [], np.empty((0, EMBEDDING_SIZE), dtype=np.float32)

        faces = detector.extract(image, boxes, None)

        embeddings = model(faces.to(DEVICE))
        embeddings = torch.nn.functional.normalize(
            embeddings, p=2, dim=1
        )

    locations = []
    width, height = image.size

    for x1, y1, x2, y2 in boxes:
        locations.append((
            max(0, int(y1)),
            min(width, int(np.ceil(x2))),
            min(height, int(np.ceil(y2))),
            max(0, int(x1))
        ))

    return locations, embeddings.cpu().numpy()


def cosine_distances(known_embeddings, embedding):
    known = np.asarray(known_embeddings, dtype=np.float32)
    query = np.asarray(embedding, dtype=np.float32)

    if known.size == 0:
        return np.empty(0, dtype=np.float32)

    known = known / np.maximum(
        np.linalg.norm(known, axis=1, keepdims=True), 1e-12
    )
    query = query / max(np.linalg.norm(query), 1e-12)

    return 1.0 - np.clip(known @ query, -1.0, 1.0)
