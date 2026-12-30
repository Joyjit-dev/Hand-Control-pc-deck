"""Logic checks with synthetic hands. Runs without a camera or a mouse.

    python -m hand_control.selftest
"""

from __future__ import annotations

import numpy as np

from .actions import DryRunBackend
from .config import Config
from .controller import Controller
from .features import extract
from .gestures import KNNModel, RuleClassifier, two_hand_label

CENTER = (0.5, 0.55)
SCALE = 0.32


def _make_hand(extended, thumb_extended=True, pinch=None, noise=0.0):
    """Build 21 landmarks for a hand pose. 'pinch' = 'index', 'middle' or None."""
    c = np.array(CENTER)
    s = SCALE
    lm = np.zeros((21, 3), dtype=np.float32)

    def put(idx, dx, dy):
        lm[idx] = [c[0] + dx * s, c[1] + dy * s, 0.0]

    put(0, 0.0, 0.95)
    mcp_rel = {
        "index": (-0.36, -0.45),
        "middle": (0.0, -0.5),
        "ring": (0.34, -0.44),
        "pinky": (0.62, -0.3),
    }
    dirs = {
        "index": (-0.08, -1.0),
        "middle": (0.0, -1.0),
        "ring": (0.08, -1.0),
        "pinky": (0.16, -1.0),
    }
    base = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    wrist = lm[0, :2]
    for name, (mx, my) in mcp_rel.items():
        put(base[name], mx, my)
        mcp = np.array([c[0] + mx * s, c[1] + my * s])
        d = np.array(dirs[name])
        d = d / np.linalg.norm(d)
        to_wrist = wrist - mcp
        to_wrist = to_wrist / max(np.linalg.norm(to_wrist), 1e-6)
        if extended.get(name, False):
            tip = mcp + d * 0.95 * s
            dip = mcp + d * 0.72 * s
            pip = mcp + d * 0.42 * s
        else:
            tip = mcp + d * 0.15 * s + to_wrist * 0.25 * s
            dip = mcp + d * 0.30 * s + to_wrist * 0.1 * s
            pip = mcp + d * 0.42 * s
        for idx, p in zip((base[name] + 1, base[name] + 2, base[name] + 3), (pip, dip, tip)):
            lm[idx] = [p[0], p[1], 0.0]

    # Thumb: 1 = CMC, 2 = MCP, 3 = IP, 4 = tip
    put(1, -0.25, 0.55)
    put(2, -0.45, 0.25)
    if thumb_extended:
        put(3, -0.7, 0.05)
        put(4, -0.9, -0.15)
    else:
        put(3, -0.5, 0.2)
        put(4, -0.3, 0.05)

    if pinch == "index":
        lm[3] = lm[8] + np.array([0.05, 0.05, 0.0], dtype=np.float32)
        lm[4] = lm[8]
    elif pinch == "middle":
        lm[3] = lm[12] + np.array([0.02, 0.05, 0.0], dtype=np.float32)
        lm[4] = lm[12]

    if noise:
        rng = np.random.default_rng(0)
        lm[:, :2] += rng.normal(0, noise, size=(21, 2)).astype(np.float32)
    return lm


def pose(label: str) -> np.ndarray:
    folded = {"index": False, "middle": False, "ring": False, "pinky": False}
    table = {
        "point": ({"index": True}, True, None),
        "pinch": ({"index": True}, True, "index"),
        "pinch_middle": ({"index": True, "middle": True}, True, "middle"),
        "fist": ({}, False, None),
        "v_sign": ({"index": True, "middle": True}, False, None),
        "palm3": ({"index": True, "middle": True, "ring": True}, False, None),
        "palm4": ({"index": True, "middle": True, "ring": True, "pinky": True}, False, None),
        "palm5": ({"index": True, "middle": True, "ring": True, "pinky": True}, True, None),
        "pinky": ({"pinky": True}, False, None),
        "thumbs_up": ({}, True, None),
    }
    ext, thumb, pinch = table[label]
    if label == "thumbs_up":
        return _make_hand(ext, thumb_extended=True)  # thumb out, fingers folded
    return _make_hand({**folded, **ext}, thumb_extended=thumb, pinch=pinch)


def two_hands(label: str = "v_sign") -> list[np.ndarray]:
    """Two copies of one pose, placed side by side like a left and a right hand."""
    left = pose(label)
    right = pose(label)
    right[:, 0] += 0.45
    return [left, right]


def run_selftest() -> bool:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and bool(cond)

    print("gesture rules")
    rules = RuleClassifier(Config().control.click_distance)
    for label in ["point", "pinch", "pinch_middle", "fist", "v_sign",
                  "palm3", "palm4", "palm5", "pinky", "thumbs_up"]:
        got, conf = rules.predict(pose(label))
        check(f"{label:<13} -> {got} ({conf})", got == label)

    print("feature vector")
    feats = extract(pose("point"))
    check("63 features", feats.shape == (63,))
    check("finite values", bool(np.isfinite(feats).all()))

    print("controller actions")
    cfg = Config()
    cfg.control.hold_time = 0.6
    cfg.control.gesture_cooldown = 1.0
    cfg.control.active_region_x = [0.15, 0.85]
    cfg.control.active_region_y = [0.15, 0.75]
    cfg.control.screen_width = 1920
    cfg.control.screen_height = 1080
    backend = DryRunBackend()
    ctrl = Controller(cfg, backend, rules)

    t = 0.0
    ctrl.process(pose("point"), t)
    check("point moves the cursor", any(a[0] == "move" for a in backend.log))

    backend.log.clear()
    for _ in range(3):
        t += 0.05
        ctrl.process(pose("pinch"), t)
    clicks = [a for a in backend.log if a[0] == "click"]
    check("pinch clicks once", len(clicks) == 1)

    backend.log.clear()
    ctrl.process(pose("fist"), t)
    ctrl.process(pose("point"), t + 0.05)
    downs = [a for a in backend.log if a[0] == "down"]
    ups = [a for a in backend.log if a[0] == "up"]
    check("fist drags and releases", len(downs) == 1 and len(ups) == 1)

    backend.log.clear()
    for i in range(12):
        moving = pose("v_sign")
        moving[:, 1] -= 0.006 * i  # move the hand up across frames
        ctrl.process(moving, t + 0.1 * i)
    checks = [a for a in backend.log if a[0] == "scroll"]
    check("v_sign scrolls", len(checks) > 0)

    backend.log.clear()
    launched = False
    for i in range(30):
        ev = ctrl.process(pose("palm4"), t + 0.1 * i)
        if ev["status"].startswith("opened"):
            launched = True
            break
    apps = [a for a in backend.log if a[0] == "open_app"]
    check("palm4 opens an app after hold", launched and len(apps) == 1)

    backend.log.clear()
    paused = None
    for i in range(30):
        ev = ctrl.process(pose("thumbs_up"), t + 1.0 + 0.1 * i)
        if not ev["enabled"]:
            paused = ev["enabled"]
            break
    check("thumbs up pauses control", paused is False)
    before = len(backend.log)
    ctrl.process(pose("point"), t + 5.0)
    check("paused: nothing moves", len(backend.log) == before)

    for i in range(60):
        ev = ctrl.process(pose("thumbs_up"), t + 6.0 + 0.1 * i)
        if ev["enabled"]:
            break
    check("thumbs up resumes control", ctrl.enabled is True)

    print("two-hand gesture")
    check("two hands in V sign give both_v_sign", two_hand_label(two_hands("v_sign")) == "both_v_sign")
    check("one V sign is not a two-hand gesture", two_hand_label([pose("v_sign")]) is None)
    check("V sign + point is not a two-hand gesture",
          two_hand_label([pose("v_sign"), pose("point")]) is None)

    backend.log.clear()
    launched = False
    for i in range(30):
        ev = ctrl.process(two_hands("v_sign"), t + 30.0 + 0.1 * i)
        if ev["status"].startswith("opened"):
            launched = True
            break
    apps = [a for a in backend.log if a[0] == "open_app"]
    opened = [a for a in apps if "vscode" in str(a)]
    check("both hands V sign opens vscode after hold", launched and len(opened) == 1)
    check("two-hand gesture does not move the pointer",
          not any(a[0] == "move" for a in backend.log))
    ev = ctrl.process([pose("v_sign")], t + 35.0)
    check("one V sign still means scroll", ev["status"] == "scroll")

    backend.log.clear()
    ctrl.process(None, t + 20)
    check("hand lost releases everything", ctrl._dragging is False)

    print("k-NN model")
    rows, labels = [], []
    rng = np.random.default_rng(1)
    for i in range(40):
        for label in ["point", "pinch", "fist", "palm5"]:
            lm = pose(label).copy()
            lm[:, :2] += rng.normal(0, 0.004, size=(21, 2)).astype(np.float32)
            rows.append(extract(lm))
            labels.append(label)
    x = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std < 1e-6] = 1.0
    model = KNNModel({"x": (x - mean) / std, "y": y, "mean": mean, "std": std, "k": np.int32(5)})
    correct = 0
    for i in range(20):
        lm = pose(["point", "pinch", "fist", "palm5"][i % 4]).copy()
        lm[:, :2] += rng.normal(0, 0.004, size=(21, 2)).astype(np.float32)
        pred, _ = model.predict(lm)
        correct += int(pred == labels_for(i))
    check(f"model classifies {correct}/20 new poses", correct >= 19)

    print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


def labels_for(i: int) -> str:
    return ["point", "pinch", "fist", "palm5"][i % 4]


if __name__ == "__main__":
    raise SystemExit(0 if run_selftest() else 1)
