"""Synthetic videos with drawn "faces" and a pixel-based test detector (CPU, no weights).

A face is a skin-coloured ellipse with two dark eyes on a grey background. The test
detector finds skin-coloured blobs with real image processing (colour threshold +
connected components), so the pipeline is exercised on actual decoded pixels, including
codec noise, frames without faces and frames with several faces.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from dfdet.preprocess.detectors import Detection

BG = (90, 90, 90)
SKIN = (120, 170, 230)  # BGR
TOL = 45

# (cx, cy, half-width); half-height is 1.25x half-width.
Face = tuple[int, int, int]


def draw_frame(faces: list[Face], w: int = 320, h: int = 240) -> np.ndarray:
    img = np.full((h, w, 3), BG, dtype=np.uint8)
    for cx, cy, r in faces:
        cv2.ellipse(img, (cx, cy), (r, int(r * 1.25)), 0, 0, 360, SKIN, -1)
        for ex in (cx - r // 2, cx + r // 2):
            cv2.circle(img, (ex, cy - r // 3), max(r // 8, 1), (30, 30, 30), -1)
    return img


def write_video(
    path: Path, n_frames: int, faces_at: Callable[[int], list[Face]], fps: float = 25.0
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame0 = draw_frame(faces_at(0))
    h, w = frame0.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), "OpenCV cannot write mp4v video here"
    for i in range(n_frames):
        writer.write(draw_frame(faces_at(i), w, h))
    writer.release()
    return path


class BlobFaceDetector:
    """Finds skin-coloured blobs. Implements the FaceDetector protocol."""

    name = "blob"

    def __init__(self, min_area: int = 30, **_: object) -> None:
        self.min_area = min_area
        self.calls = 0

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        self.calls += 1
        lo = np.clip(np.array(SKIN) - TOL, 0, 255).astype(np.uint8)
        hi = np.clip(np.array(SKIN) + TOL, 0, 255).astype(np.uint8)
        mask = cv2.inRange(image_bgr, lo, hi)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for x, y, bw, bh, area in stats[1:n]:
            if area >= self.min_area:
                out.append(Detection((float(x), float(y), float(x + bw), float(y + bh)), 0.99))
        return out
