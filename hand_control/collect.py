"""Collect your own gesture samples for training.

Usage:
    python -m hand_control.collect --label point
    python -m hand_control.collect --label palm3 --samples 200

Keys in the camera window:
    SPACE  capture the current hand pose
    q      quit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .features import extract
from .gestures import LABELS, RuleClassifier
from .landmarks import HandTracker


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Collect gesture samples")
    parser.add_argument("--label", required=True, help=f"one of: {', '.join(LABELS)}")
    parser.add_argument("--samples", type=int, default=150, help="number of samples to take")
    parser.add_argument("--out", default="data/samples.csv", help="CSV file to append to")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--camera", type=int, default=None)
    args = parser.parse_args(argv)

    if args.label not in LABELS:
        print(f"[error] unknown label '{args.label}'. Choose from: {', '.join(LABELS)}")
        return 2

    cfg = load_config(args.config)
    if args.camera is not None:
        cfg.camera.index = args.camera
    tracker = HandTracker(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.mirror)
    rules = RuleClassifier(cfg.control.click_distance)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    tracker.open()

    taken = 0
    last_save = 0.0
    print(f"collecting '{args.label}' -> {out}  (SPACE = save, q = stop)")
    try:
        with open(out, "a", encoding="utf-8") as fh:
            if new_file:
                header = ",".join([f"f{i}" for i in range(63)])
                fh.write(f"label,{header}\n")
            while taken < args.samples:
                lm, frame = tracker.read()
                now = time.time()
                if lm is not None:
                    guess, _ = rules.predict(lm)
                    cv2.putText(frame, f"label: {args.label}   saved: {taken}/{args.samples}",
                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"rules see: {guess}", (10, 58),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    cv2.putText(frame, "SPACE = save sample", (10, 88),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 1)
                cv2.imshow("Collect samples", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == 32 and lm is not None and now - last_save > 0.12:
                    feats = extract(lm)
                    fh.write(args.label + "," + ",".join(f"{v:.5f}" for v in feats) + "\n")
                    fh.flush()
                    taken += 1
                    last_save = now
                    time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        tracker.close()
        cv2.destroyAllWindows()
    print(f"saved {taken} samples to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
