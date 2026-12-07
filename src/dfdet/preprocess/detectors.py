"""Face detectors behind one small interface, so the backend can be swapped.

Phase 1 uses insightface SCRFD. Its pretrained packs (e.g. ``buffalo_l``) are licensed for
non-commercial research only, which is why the Phase 2 service will swap in MediaPipe: any
class with a ``detect`` method returning :class:`Detection` objects plugs in unchanged.

Images are ``uint8`` arrays in OpenCV's BGR channel order, shape ``(H, W, 3)``. Boxes are
``(x1, y1, x2, y2)`` in pixel coordinates of that image.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float
    landmarks: np.ndarray | None = None  # (5, 2) eyes, nose, mouth corners, if available

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def area(self) -> float:
        return max(self.width, 0.0) * max(self.height, 0.0)


@runtime_checkable
class FaceDetector(Protocol):
    """Anything that finds faces in a BGR image."""

    name: str

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        """Return all faces found, in any order (selection happens downstream)."""
        ...


def largest_face(detections: list[Detection], min_size: float = 0.0) -> Detection | None:
    """The detection with the largest box area whose shorter side is at least ``min_size``."""
    valid = [d for d in detections if min(d.width, d.height) >= min_size]
    return max(valid, key=lambda d: d.area) if valid else None


class SCRFDDetector:
    """insightface SCRFD (the detector of the ``buffalo_*`` model packs).

    The model pack is fetched by insightface into ``~/.insightface`` on first use. That is
    a runtime cache, never part of this repository.
    """

    name = "scrfd"

    def __init__(
        self,
        model_pack: str = "buffalo_l",
        det_size: int = 640,
        det_thresh: float = 0.5,
        device: str = "cuda",
    ) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "SCRFD needs insightface + onnxruntime: pip install -e '.[preprocess]' "
                "(onnxruntime-gpu on Colab)"
            ) from e

        use_gpu = device.startswith("cuda")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else None
        providers = providers or ["CPUExecutionProvider"]
        app = FaceAnalysis(name=model_pack, allowed_modules=["detection"], providers=providers)
        app.prepare(ctx_id=0 if use_gpu else -1, det_thresh=det_thresh, det_size=(det_size,) * 2)
        self._model = app.det_model
        self.model_pack = model_pack

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        boxes, kps = self._model.detect(image_bgr, max_num=0, metric="default")
        out = []
        for i, row in enumerate(boxes):
            lm = None if kps is None else np.asarray(kps[i], dtype=np.float32)
            out.append(Detection(tuple(float(v) for v in row[:4]), float(row[4]), lm))
        return out


# Registry: config name -> factory(**kwargs). Phase 2 adds "mediapipe" here.
DETECTORS: dict[str, Callable[..., FaceDetector]] = {"scrfd": SCRFDDetector}


def build_detector(name: str, params: Mapping[str, Any] | None = None) -> FaceDetector:
    if name not in DETECTORS:
        raise KeyError(f"Unknown face detector '{name}'. Available: {sorted(DETECTORS)}")
    return DETECTORS[name](**dict(params or {}))
