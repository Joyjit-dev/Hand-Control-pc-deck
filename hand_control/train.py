"""Train the gesture model from collected samples.

Usage:
    python -m hand_control.train
    python -m hand_control.train --data data/samples.csv --out models/gesture_model.npz --k 5

The model is a k-nearest-neighbour classifier. Training is instant and needs no GPU.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    labels: list[str] = []
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if len(header) < 64:
            raise SystemExit(f"{path}: expected 64 columns (label + 63 features), got {len(header)}")
        for row in reader:
            if len(row) < 64:
                continue
            labels.append(row[0].strip())
            rows.append([float(v) for v in row[1:64]])
    if not rows:
        raise SystemExit(f"{path}: no samples found")
    return np.asarray(rows, dtype=np.float32), np.asarray(labels)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train the hand gesture model")
    parser.add_argument("--data", default="data/samples.csv")
    parser.add_argument("--out", default="models/gesture_model.npz")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--test-split", type=float, default=0.2)
    args = parser.parse_args(argv)

    path = Path(args.data)
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Collect samples first:\n"
            "  python -m hand_control.collect --label point\n"
            "  python -m hand_control.collect --label pinch\n"
            "  ... repeat for each gesture you want to train"
        )

    x, y = load_csv(path)
    print(f"loaded {len(x)} samples, {len(set(y.tolist()))} gestures: {sorted(set(y.tolist()))}")
    counts = {label: int((y == label).sum()) for label in sorted(set(y.tolist()))}
    for label, count in counts.items():
        print(f"  {label:<14} {count}")

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    xs = (x - mean) / std

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(xs))
    split = int(len(xs) * (1.0 - args.test_split))
    train_idx, test_idx = idx[:split], idx[split:]

    if len(test_idx) and len(train_idx):
        correct = 0
        for i in test_idx:
            dists = np.linalg.norm(xs[train_idx] - xs[i][None, :], axis=1)
            k = min(args.k, len(train_idx))
            nearest = train_idx[np.argsort(dists)[:k]]
            labels, votes = np.unique(y[nearest], return_counts=True)
            correct += int(labels[int(np.argmax(votes))] == y[i])
        acc = correct / len(test_idx)
        print(f"hold-out accuracy: {acc * 100:.1f}%  ({len(test_idx)} test samples)")
        if acc < 0.8:
            print("[note] accuracy is low. Collect more samples, and vary distance and angle.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=xs.astype(np.float32), y=y.astype(str),
                        mean=mean.astype(np.float32), std=std.astype(np.float32),
                        k=np.int32(args.k))
    print(f"saved model to {out}")
    print("use it with:  python main.py --model " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
