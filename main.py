"""Hand Control Agent - control your mouse and keyboard with hand gestures.

Usage:
    python main.py                 # start control (camera preview on)
    python main.py --dry-run       # see gestures, move nothing
    python main.py --no-preview    # run without the camera window
    python main.py --model models/gesture_model.npz   # use a trained model
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from hand_control.actions import build_backend
from hand_control.config import load_config
from hand_control.controller import Controller
from hand_control.gestures import KNNModel, RuleClassifier
from hand_control.landmarks import HandTracker


def draw_overlay(frame, hands, event, fps, voice_state=""):
    """Draw hand landmarks and status text on the camera frame."""
    h, w = frame.shape[:2]
    if isinstance(hands, np.ndarray):
        hands = [hands]
    for landmarks in hands or []:
        pts = [(int(p[0] * w), int(p[1] * h)) for p in landmarks]
        for a, b in (
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
        ):
            cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
        for p in pts:
            cv2.circle(frame, p, 3, (0, 0, 255), -1)

    label = event.get("label") or "-"
    state = event.get("status", "")
    color = (0, 255, 0) if event.get("enabled", True) else (0, 140, 255)
    cv2.putText(frame, f"gesture: {label}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"state: {state}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, f"fps: {fps:4.1f}", (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if voice_state:
        cv2.putText(frame, voice_state, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 200, 0), 2)
    if not event.get("enabled", True):
        cv2.putText(frame, "PAUSED - thumbs up to resume", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
    return frame


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Control your computer with hand gestures.")
    p.add_argument("--config", default="config.json", help="path to config JSON")
    p.add_argument("--model", default=None, help="trained model (.npz) from hand_control.train")
    p.add_argument("--camera", type=int, default=None, help="camera index (overrides config)")
    p.add_argument("--dry-run", action="store_true", help="do not touch the real mouse/keyboard")
    p.add_argument("--no-preview", action="store_true", help="no camera window")
    p.add_argument("--self-test", action="store_true", help="run logic checks and exit")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.self_test:
        from hand_control.selftest import run_selftest

        return 0 if run_selftest() else 1

    cfg = load_config(args.config)
    if args.camera is not None:
        cfg.camera.index = args.camera

    classifier = KNNModel.load(args.model) if args.model else RuleClassifier(cfg.control.click_distance)
    if args.model and not getattr(classifier, "loaded", False):
        print(f"[warn] model not found: {args.model} - using rule gestures")
        classifier = RuleClassifier(cfg.control.click_distance)

    backend = build_backend(cfg, dry_run=args.dry_run)
    controller = Controller(cfg, backend, classifier)

    tracker = HandTracker(
        camera_index=cfg.camera.index,
        width=cfg.camera.width,
        height=cfg.camera.height,
        mirror=cfg.camera.mirror,
        complexity=cfg.camera.model_complexity,
        detection_confidence=cfg.camera.min_detection_confidence,
        tracking_confidence=cfg.camera.min_tracking_confidence,
        model_path=cfg.camera.hand_model or None,
        max_hands=2,
    )

    voice_line = {"text": ""}
    dictator = None
    if cfg.voice.enabled:
        try:
            from hand_control.voice import Dictator

            dictator = Dictator(
                backend,
                model_dir=cfg.voice.model_dir or None,
                sample_rate=cfg.voice.sample_rate,
                send_words=cfg.voice.send_words,
                min_confidence=cfg.voice.min_confidence,
                enabled_check=lambda: controller.enabled,
                on_state=lambda msg: voice_line.update(text=msg),
            )
            # Always listening: no key to press.
            dictator.start()
        except Exception as exc:
            print(f"[warn] dictation is off: {exc}")
            dictator = None

    print("Hand Control Agent")
    print(f"  camera {cfg.camera.index}, screen {controller.screen_width}x{controller.screen_height}")
    print(f"  backend: {backend.name}, classifier: {classifier.name}")
    print("  controls: [q] quit   [p] pause/resume   [d] toggle dry-run")
    if dictator is not None:
        send_word = (cfg.voice.send_words or ["send"])[0]
        print("  dictation: always listening, speak to type")
        print(f"  say '{send_word}' to press Enter; thumbs up mutes dictation")
    print("  show your hand 40-70 cm from the camera, palm or index finger up")

    try:
        tracker.open()
    except RuntimeError as exc:
        print(f"[error] {exc}")
        return 2

    fps = 0.0
    last = time.time()
    last_event = {"status": "starting", "enabled": controller.enabled}

    try:
        while True:
            hands, frame = tracker.read()
            now = time.time()
            last_event = controller.process(hands, now)

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now

            if not args.no_preview:
                cv2.imshow("Hand Control Agent",
                           draw_overlay(frame, hands, last_event, fps, voice_line["text"]))
                key = cv2.waitKey(1) & 0xFF
            else:
                key = -1

            if key == ord("q") or key == 27:
                break
            if key == ord("p"):
                controller.enabled = not controller.enabled
            if key == ord("d"):
                controller.dry_run = not controller.dry_run
    except KeyboardInterrupt:
        pass
    finally:
        if dictator is not None:
            dictator.close()
        controller.shutdown()
        tracker.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
