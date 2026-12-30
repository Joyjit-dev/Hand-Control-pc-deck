"""Camera capture and MediaPipe hand landmarks (21 points)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
except ImportError as exc:  # pragma: no cover - guided by README
    raise SystemExit(
        "Missing packages. Run: pip install -r requirements.txt\n" f"Original error: {exc}"
    )

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

class Hand(np.ndarray):
    """Landmarks (21, 3) that also know which hand it is: 'Left' or 'Right'."""

    handedness: str = ""

    def __new__(cls, landmarks, handedness: str = ""):
        obj = np.asarray(landmarks, dtype=np.float32).view(cls)
        obj.handedness = handedness
        return obj

    
def default_model_path() -> Path:
    here = Path(__file__).resolve().parent.parent
    return here / "models" / MODEL_FILENAME


def ensure_model(path: Path | None = None) -> Path:
    """Return the MediaPipe hand model path, downloading it once if missing."""
    path = Path(path) if path else default_model_path()
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[info] downloading hand model to {path} (one time, about 8 MB)")
    try:
        import urllib.request

        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            data = response.read()
        path.write_bytes(data)
        return path
    except Exception as exc:
        raise SystemExit(
            "Cannot download the hand model. Check your internet once, or copy\n"
            f"  {MODEL_FILENAME}\n"
            f"into this folder: {path.parent}\n"
            f"Download link: {MODEL_URL}\n"
            f"Original error: {exc}"
        )


class HandTracker:
    """Wraps the MediaPipe HandLandmarker task. Returns up to two hands, each a
    (21, 3) array of normalized x, y, z points."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        mirror: bool = True,
        complexity: int = 1,
        detection_confidence: float = 0.6,
        tracking_confidence: float = 0.6,
        model_path: str | Path | None = None,
        max_hands: int = 2,
    ):
        model = ensure_model(Path(model_path) if model_path else None)
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.mirror = mirror
        self.max_hands = max(1, min(int(max_hands), 2))
        self._cap = None
        self._last_ts = 0
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=float(detection_confidence),
            min_hand_presence_confidence=float(detection_confidence),
            min_tracking_confidence=float(tracking_confidence),
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def open(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap or not cap.isOpened():
            raise RuntimeError(
                f"cannot open camera {self.camera_index}. Close other apps that use it, "
                "or pass --camera N with another index."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap

    def read(self):
        """Return (list of hands, frame). The list is empty when no hand is seen."""
        ok, frame = self._cap.read()
        if not ok:
            return [], np.zeros((self.height, self.width, 3), dtype=np.uint8)
        return self.detect(frame)

    def detect(self, frame):
        """Find the hands in one BGR frame. Returns (list of hands, frame)."""
        if self.mirror:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._last_ts = max(self._last_ts + 1, int(_monotonic_ms()))
        result = self._landmarker.detect_for_video(image, self._last_ts)
        hands = []
        for hand, side in zip(result.hand_landmarks or [], result.handedness or []):
            label = side[0].category_name if side else ""
            # The picture is mirrored, so MediaPipe swaps left and right.
            if self.mirror and label in ("Left", "Right"):
                label = "Left" if label == "Right" else "Right"
            hands.append(Hand([[p.x, p.y, p.z] for p in hand], label))
        return hands, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        try:
            self._landmarker.close()
        except Exception:
            pass


def _monotonic_ms() -> float:
    import time

    return time.monotonic() * 1000.0
