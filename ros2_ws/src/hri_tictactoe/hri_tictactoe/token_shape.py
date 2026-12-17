"""Tell an X token from an O token by the shape embossed on it.

The tokens are black, so colour carries nothing. A small linear model on HOG
features of the cube's crop does the job. Pure OpenCV and numpy, so it trains
on the Mac and runs on the VM without extra packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SIZE = 48
LABELS = ("X", "O")
_HOG = cv2.HOGDescriptor((SIZE, SIZE), (16, 16), (8, 8), (8, 8), 9)


def prepare(crop: np.ndarray) -> np.ndarray:
    """Square grey crop, local contrast equalised, SIZE x SIZE uint8."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g = cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(3.0, (4, 4)).apply(g)


def features(crop: np.ndarray) -> np.ndarray:
    return _HOG.compute(prepare(crop)).reshape(-1).astype(np.float64)


def blob_crop(frame: np.ndarray, reference: np.ndarray, threshold: int = 25,
              area: tuple[int, int] = (1500, 6000),
              max_mean: float = 110.0) -> tuple[np.ndarray, tuple] | None:
    """Crop of the largest dark, cube-sized blob that differs from the empty table.

    Hands, cables and glare are bright or the wrong size, so they are skipped."""
    def grey(f: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (7, 7), 0)

    diff = cv2.absdiff(grey(frame), grey(reference))
    binary = (diff > threshold).astype(np.uint8) * 255
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(cv2.morphologyEx(binary, cv2.MORPH_OPEN, kern),
                              cv2.MORPH_CLOSE, kern)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = None
    for i in range(1, count):
        a = int(stats[i, cv2.CC_STAT_AREA])
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if not area[0] <= a <= area[1] or not 0.6 <= w / h <= 1.6:
            continue
        if gray[labels == i].mean() > max_mean:
            continue
        if best is None or a > stats[best, cv2.CC_STAT_AREA]:
            best = i
    if best is None:
        return None
    x, y, w, h = (int(stats[best, k]) for k in
                  (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    s = int(max(w, h) * 1.15)
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = max(0, cx - s // 2), max(0, cy - s // 2)
    return frame[y0:y0 + s, x0:x0 + s].copy(), (x, y, w, h)


def augment(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small shifts, rotation, scale, brightness and blur, as lighting and the
    placement of a token vary."""
    h, w = crop.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-12, 12)),
                                float(rng.uniform(0.9, 1.1)))
    m[:, 2] += rng.uniform(-0.06, 0.06, 2) * (w, h)
    out = cv2.warpAffine(crop, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    out = out.astype(np.float64) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
    if rng.random() < 0.4:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return np.clip(out, 0, 255).astype(np.uint8)


@dataclass
class TokenModel:
    w: np.ndarray
    b: float
    mean: np.ndarray
    std: np.ndarray

    def prob_o(self, crop: np.ndarray) -> float:
        z = (features(crop) - self.mean) / self.std
        return float(1.0 / (1.0 + np.exp(-(z @ self.w + self.b))))

    def predict(self, crop: np.ndarray) -> tuple[str, float]:
        p = self.prob_o(crop)
        return ("O", p) if p >= 0.5 else ("X", 1.0 - p)

    def save(self, path: Path) -> None:
        np.savez(path, w=self.w, b=self.b, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: Path) -> TokenModel:
        d = np.load(path)
        return cls(d["w"], float(d["b"]), d["mean"], d["std"])


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-2, steps: int = 600,
        lr: float = 0.1) -> TokenModel:
    """Logistic regression by gradient descent. y is 1 for O, 0 for X."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    w, b = np.zeros(z.shape[1]), 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
        g = p - y
        w -= lr * (z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return TokenModel(w, b, mean, std)
