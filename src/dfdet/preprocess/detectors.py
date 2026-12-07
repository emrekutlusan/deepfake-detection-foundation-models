"""Face detectors behind one small interface, so the backend can be swapped.

Phase 1 uses insightface SCRFD. Its pretrained packs (e.g. ``buffalo_l``) are licensed for
non-commercial research only, which is why the Phase 2 service will swap in MediaPipe: any
class with a ``detect`` method returning :class:`Detection` objects plugs in unchanged.

Images are ``uint8`` arrays in OpenCV's BGR channel order, shape ``(H, W, 3)``. Boxes are
``(x1, y1, x2, y2)`` in pixel coordinates of that image.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)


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


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes (0 if either is empty)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def select_face(
    detections: list[Detection],
    prev_box: tuple[float, float, float, float] | None,
    iou_thresh: float,
) -> tuple[Detection | None, bool]:
    """Pick the face to crop, following the same person through a video.

    Without a previous box (first frame with a face) the largest face is taken. After that,
    the face with the highest IoU to the previously selected box is taken; if even the best
    IoU is below ``iou_thresh`` (the tracked face vanished, a jump cut, a big move), fall back
    to the largest face.

    Returns:
        ``(face, fell_back)``; ``fell_back`` is True only when tracking was possible (there
        was a previous box and a face) but no candidate overlapped enough.
    """
    if not detections:
        return None, False
    if prev_box is None:
        return largest_face(detections), False
    ious = [box_iou(d.box, prev_box) for d in detections]
    best = max(range(len(detections)), key=lambda i: (ious[i], detections[i].area))
    if ious[best] >= iou_thresh:
        return detections[best], False
    return largest_face(detections), True


class SCRFDDetector:
    """insightface SCRFD (the detector of the ``buffalo_*`` model packs).

    Only the pack's detection model (``det_*.onnx``) is loaded. insightface's
    ``FaceAnalysis(allowed_modules=["detection"])`` would still open an ONNX session for every
    model in the pack (recognition, landmarks, gender/age) before discarding them, which costs
    GPU memory and start-up time. The pack itself is still fetched whole by insightface into
    ``~/.insightface`` on first use: a runtime cache, never part of this repository.

    After loading, :attr:`providers` holds the onnxruntime execution providers the session
    *actually* uses. onnxruntime silently falls back to CPU when CUDA/cuDNN libraries are
    missing, so this is logged, with a loud warning if a GPU was requested but not obtained.
    """

    name = "scrfd"

    def __init__(
        self,
        model_pack: str = "buffalo_l",
        det_size: int = 640,
        det_thresh: float = 0.5,
        device: str = "cuda",
        root: str = "~/.insightface",
    ) -> None:
        try:
            import onnxruntime as ort
            from insightface.model_zoo import get_model
            from insightface.utils import ensure_available
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "SCRFD needs insightface + onnxruntime: pip install -e '.[preprocess]' "
                "(onnxruntime-gpu on Colab)"
            ) from e

        use_gpu = device.startswith("cuda")
        if use_gpu and hasattr(ort, "preload_dlls"):  # onnxruntime-gpu >= 1.21
            try:
                ort.preload_dlls()  # find CUDA/cuDNN libraries shipped with e.g. torch
            except Exception as e:  # pragma: no cover - environment specific
                log.warning("onnxruntime.preload_dlls() failed: %s", e)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else None
        providers = providers or ["CPUExecutionProvider"]

        pack_dir = Path(ensure_available("models", model_pack, root=root))
        det_files = sorted(pack_dir.glob("det_*.onnx"))
        if len(det_files) != 1:
            raise FileNotFoundError(
                f"expected exactly one det_*.onnx in {pack_dir}, "
                f"found {[f.name for f in det_files]}"
            )
        model = get_model(str(det_files[0]), providers=providers)
        if model is None or getattr(model, "taskname", None) != "detection":
            raise RuntimeError(f"{det_files[0]} is not an insightface detection model")
        model.prepare(
            ctx_id=0 if use_gpu else -1, input_size=(det_size, det_size), det_thresh=det_thresh
        )
        self._model = model
        self.model_pack = model_pack
        self.model_file = det_files[0].name
        self.providers: list[str] = list(model.session.get_providers())
        self.on_gpu = bool(self.providers) and self.providers[0] == "CUDAExecutionProvider"
        log.info(
            "SCRFD %s/%s: onnxruntime %s, available providers %s, session providers %s",
            model_pack,
            self.model_file,
            ort.__version__,
            ort.get_available_providers(),
            self.providers,
        )
        if use_gpu and not self.on_gpu:
            log.warning(
                "\n%s\nSCRFD IS NOT RUNNING ON THE GPU (session providers: %s).\n"
                "onnxruntime fell back to CPU: preprocessing will be very slow.\n"
                "On Colab: pip uninstall -y onnxruntime && pip install onnxruntime-gpu,\n"
                "then restart the runtime.\n%s",
                "!" * 72,
                self.providers,
                "!" * 72,
            )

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
