"""Turn 21 hand landmarks into a rotation- and size-independent feature vector."""

from __future__ import annotations

import numpy as np


def hand_scale(lm: np.ndarray) -> float:
    """Distance wrist -> middle finger base. Used to normalize distances."""
    return float(max(np.linalg.norm(lm[9][:2] - lm[0][:2]), 1e-6))


def extract(lm: np.ndarray) -> np.ndarray:
    """63 numbers (21 points x xyz), moved to the wrist and scaled to unit hand size."""
    arr = np.asarray(lm, dtype=np.float32)
    pts = arr[:, :2]
    scale = hand_scale(arr)
    centered = (pts - pts[0]) / scale
    z = (arr[:, 2] - arr[0, 2]) / scale
    return np.concatenate([centered.reshape(-1), z], axis=0).astype(np.float32)


def distance(lm: np.ndarray, a: int, b: int) -> float:
    """2D distance between two landmarks, in hand-size units."""
    return float(np.linalg.norm(lm[a][:2] - lm[b][:2]) / hand_scale(lm))
