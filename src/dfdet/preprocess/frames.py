"""Frame sampling, video decoding and face cropping.

Sampling: ``k`` frames spread uniformly over the whole video (centre of ``k`` equal segments),
so every part of the clip is represented and the result is deterministic.

Cropping: a square around the detected box, side = ``margin`` x the longer box side, centred
on the box. Parts outside the frame are filled with black rather than shifting the square,
so the face stays centred and the scale is the same for every crop. Then resize to
``size`` x ``size``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def sample_indices(n_frames: int, k: int) -> np.ndarray:
    """``k`` frame indices spread uniformly over ``[0, n_frames)``; unique and sorted."""
    if n_frames <= 0 or k <= 0:
        return np.zeros(0, dtype=np.int64)
    if k >= n_frames:
        return np.arange(n_frames, dtype=np.int64)
    idx = np.floor((np.arange(k) + 0.5) * n_frames / k).astype(np.int64)
    return np.unique(np.clip(idx, 0, n_frames - 1))


@dataclass(frozen=True)
class VideoInfo:
    n_frames: int  # as decoded when the container's count was unusable, else as reported
    fps: float
    width: int
    height: int


def probe_video(path: str | Path) -> VideoInfo:
    """Read container metadata. Falls back to counting frames if the count is missing."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open video: {path}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if n <= 0:
            n = 0
            while cap.grab():
                n += 1
        return VideoInfo(n, fps, w, h)
    finally:
        cap.release()


def read_frames(path: str | Path, indices: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(index, BGR frame)`` for the requested indices, decoding sequentially.

    Sequential ``grab`` is slower than seeking but exact: seeking in compressed video can
    land on the wrong frame. Indices past the real end of the video are silently absent
    from the output; callers compare against what they asked for.
    """
    wanted = set(int(i) for i in indices)
    if not wanted:
        return
    last = max(wanted)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open video: {path}")
        for i in range(last + 1):
            if not cap.grab():
                break
            if i in wanted:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    yield i, frame
    finally:
        cap.release()


def square_box(box: tuple[float, float, float, float], margin: float) -> tuple[int, int, int, int]:
    """Square ``(x1, y1, x2, y2)`` centred on ``box`` with side ``margin * max(w, h)``."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * margin
    side = max(int(round(side)), 1)
    sx, sy = int(round(cx - side / 2)), int(round(cy - side / 2))
    return sx, sy, sx + side, sy + side


def crop_face(
    image: np.ndarray, box: tuple[float, float, float, float], margin: float, size: int
) -> np.ndarray:
    """Square face crop (black padding outside the frame), resized to ``size`` x ``size``."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = square_box(box, margin)
    side = x2 - x1
    canvas = np.zeros((side, side, image.shape[2]), dtype=image.dtype)
    ix1, iy1, ix2, iy2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if ix2 > ix1 and iy2 > iy1:
        canvas[iy1 - y1 : iy2 - y1, ix1 - x1 : ix2 - x1] = image[iy1:iy2, ix1:ix2]
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(canvas, (size, size), interpolation=interp)


def encode_jpeg(image_bgr: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def decode_jpeg(data: bytes | np.ndarray) -> np.ndarray:
    """JPEG bytes -> BGR uint8 image."""
    arr = np.frombuffer(data, dtype=np.uint8) if isinstance(data, bytes) else data
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("JPEG decoding failed")
    return img
