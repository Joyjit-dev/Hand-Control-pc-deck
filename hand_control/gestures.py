"""Gesture classification: rules (default) and a small trainable k-NN model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import distance, extract, hand_scale

THUMB_TIP, INDEX_TIP, MIDDLE_TIP = 4, 8, 12
INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 5, 9, 13, 17

FINGERS = {
    "thumb": (2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

LABELS = [
    "point",
    "pinch",
    "pinch_middle",
    "fist",
    "v_sign",
    "palm3",
    "palm4",
    "palm5",
    "pinky",
    "thumbs_up",
    "both_v_sign",
]

# Gesture that needs two hands. The rules detect it before the per-hand classifier.
TWO_HAND_LABEL = "both_v_sign"


def two_hand_label(hands: list[np.ndarray]) -> str | None:
    """Return the two-hand gesture name, or None.

    Both hands must show index and middle up (a V sign), with ring and pinky
    folded. Thumb position is ignored, because it varies between people.
    """
    if len(hands) < 2:
        return None
    for lm in hands[:2]:
        ext = fingers_extended(lm)
        if not (ext["index"] and ext["middle"]):
            return None
        if ext["ring"] or ext["pinky"]:
            return None
    return TWO_HAND_LABEL


def fingers_extended(lm: np.ndarray) -> dict[str, bool]:
    """True when the finger is straight. Works with the hand in any direction.

    A finger counts as extended when its tip is farther from the wrist than its
    middle joint, and the joint chain does not turn back sharply.
    """
    wrist = lm[0][:2]
    out: dict[str, bool] = {}
    for name, joints in FINGERS.items():
        tip = joints[-1]
        if name == "thumb":
            # Thumb: the tip moves clearly away from the wrist when it is out.
            ii = joints[1]
            tip_d = float(np.linalg.norm(lm[tip][:2] - wrist) / hand_scale(lm))
            ip_d = float(np.linalg.norm(lm[ii][:2] - wrist) / hand_scale(lm))
            out[name] = tip_d > ip_d * 1.12
            continue
        pip = joints[1]
        tip_d = float(np.linalg.norm(lm[tip][:2] - wrist) / hand_scale(lm))
        pip_d = float(np.linalg.norm(lm[pip][:2] - wrist) / hand_scale(lm))
        straight = tip_d > pip_d * 1.06
        out[name] = bool(straight)
    return out


class RuleClassifier:
    """Fast geometric gesture detection. No training needed."""

    name = "rules"

    def __init__(self, click_distance: float = 0.42):
        self.click_distance = click_distance

    def predict(self, lm: np.ndarray) -> tuple[str, float]:
        ext = fingers_extended(lm)
        count = sum(1 for f in ("index", "middle", "ring", "pinky") if ext[f])
        thumb = ext["thumb"]

        if thumb and count == 0:
            return "thumbs_up", 0.9
        if count == 0:
            return "fist", 0.9

        d_index = distance(lm, THUMB_TIP, INDEX_TIP)
        d_middle = distance(lm, THUMB_TIP, MIDDLE_TIP)
        # A pinch only counts when the finger that meets the thumb is straight.
        # A folded middle finger rests near the thumb and looks like a pinch,
        # so a pointing hand must not become a right click.
        pinch_index = d_index < self.click_distance and ext["index"]
        pinch_middle = d_middle < self.click_distance and ext["middle"]

        if pinch_index and pinch_middle:
            return ("pinch_middle", 0.8) if d_middle < d_index else ("pinch", 0.85)
        if pinch_index:
            return "pinch", 0.85
        # Index finger alone is a point, even if the thumb leans on the folded
        # middle finger.
        if count == 1 and ext["index"]:
            return "point", 0.9
        if pinch_middle:
            return "pinch_middle", 0.8
        if count == 2 and ext["index"] and ext["middle"]:
            return "v_sign", 0.9
        if count == 1 and ext["pinky"]:
            return "pinky", 0.8
        if count == 3 and ext["index"] and ext["middle"] and ext["ring"]:
            return "palm3", 0.85
        if count == 4 and thumb:
            return "palm5", 0.85
        if count == 4:
            return "palm4", 0.85
        return "unknown", 0.0


class KNNModel:
    """Trainable k-NN classifier over normalized landmark features."""

    name = "knn"

    def __init__(self, data: dict | None = None, k: int = 5):
        self.k = int(data.get("k", k)) if data else k
        self.loaded = False
        self.x = None
        self.y = None
        self.mean = None
        self.std = None
        if data:
            self.x = np.asarray(data["x"], dtype=np.float32)
            self.y = np.asarray(data["y"]).astype(str)
            self.mean = np.asarray(data["mean"], dtype=np.float32)
            self.std = np.asarray(data["std"], dtype=np.float32)
            self.loaded = True

    @classmethod
    def load(cls, path: str | Path) -> "KNNModel":
        path = Path(path)
        if not path.exists():
            return cls()
        with np.load(path, allow_pickle=False) as npz:
            data = {key: npz[key] for key in npz.files}
        return cls(data)

    def predict(self, lm: np.ndarray) -> tuple[str, float]:
        if not self.loaded:
            return "unknown", 0.0
        feats = (extract(lm) - self.mean) / self.std
        dists = np.linalg.norm(self.x - feats[None, :], axis=1)
        k = min(self.k, len(dists))
        nearest = np.argsort(dists)[:k]
        labels, counts = np.unique(self.y[nearest], return_counts=True)
        best = int(np.argmax(counts))
        return str(labels[best]), float(counts[best] / k)
