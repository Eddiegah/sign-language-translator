"""
preprocessing.py — Landmark normalization utilities.

Both collect_data.py and infer_live.py import from here so the
normalization is identical at collection time and inference time.
That consistency is critical: if you normalize differently during
training vs inference, the model will give garbage predictions.

Normalization strategy
----------------------
1. Translate so that landmark 0 (the wrist) is at the origin.
2. Scale so that the maximum distance from the wrist to any other
   landmark is 1.0.  This makes the features invariant to hand size
   and distance from the camera.
3. Flatten the result to a 1-D vector of length 63 (21 landmarks × 3).
"""

import numpy as np


def normalize_landmarks(landmarks) -> np.ndarray | None:
    """Convert a MediaPipe hand landmark list to a normalized 63-D vector.

    Parameters
    ----------
    landmarks : mediapipe.framework.formats.landmark_pb2.NormalizedLandmarkList
        The `.hand_landmarks[0]` result from MediaPipe Hands.

    Returns
    -------
    np.ndarray of shape (63,) with dtype float32, or None if the input
    has fewer than 21 landmarks (shouldn't happen in practice).
    """
    if landmarks is None:
        return None

    # Collect all (x, y, z) coordinates into a numpy array.
    # MediaPipe returns normalized image coordinates (0–1 range).
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks.landmark],
        dtype=np.float32,
    )  # shape: (21, 3)

    if len(coords) < 21:
        return None

    # Step 1: Translate — subtract wrist position (landmark index 0)
    wrist = coords[0]
    coords = coords - wrist  # now wrist is at origin

    # Step 2: Scale — divide by max distance from wrist to any landmark.
    # Adding a small epsilon to avoid division by zero (e.g. if all points
    # somehow collapse to a single location).
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist < 1e-6:
        return None  # degenerate hand detection, skip this frame
    coords = coords / max_dist

    # Step 3: Flatten to 1-D
    return coords.flatten()  # shape: (63,)


# Labels: ASL A-Z excluding J and Z (which require motion).
# These 24 letters are what the classifier will be trained to predict.
LABELS = [ch for ch in "ABCDEFGHIKLMNOPQRSTUVWXY"]  # 24 labels
NUM_CLASSES = len(LABELS)
FEATURE_DIM = 63  # 21 landmarks × 3 coordinates


def label_to_index(letter: str) -> int:
    """Convert a letter string like 'A' to its class index."""
    return LABELS.index(letter.upper())


def index_to_label(idx: int) -> str:
    """Convert a class index back to the letter string."""
    return LABELS[idx]
