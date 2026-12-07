"""One crop file ("shard") per video: an uncompressed ``.npz`` that needs no pickle to load.

Keys::

    jpeg        uint8 (B,)       all crops' JPEG bytes, concatenated
    offsets     int64 (n+1,)     crop i is jpeg[offsets[i]:offsets[i+1]]
    frame_idx   int64 (n,)       source frame index of each stored crop
    boxes       float32 (n, 4)   detected box (x1, y1, x2, y2) in source-frame pixels
    scores      float32 (n,)     detector confidence
    landmarks   float32 (n,5,2)  5-point landmarks (NaN if the detector has none)
    sampled_idx int64 (m,)       every frame index that was sampled
    n_faces     int16 (m,)       faces found per sampled frame (-1 = frame not decodable)
    meta        str (0-d)        JSON: ids, status, counts, video info, settings hash

A shard is written for *every* processed video, including ones with too few faces or that
could not be read: those carry a status flag, so nothing disappears silently and the run
knows it has already handled them. Writes are atomic (temp file + rename), so an
interrupted run never leaves a half-written shard behind; rerunning skips finished videos.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

FORMAT_VERSION = 1
SUFFIX = ".npz"

STATUS_OK = "ok"
STATUS_TOO_FEW = "too_few_frames"  # fewer than min_valid_frames crops
STATUS_READ_ERROR = "read_error"  # video could not be opened / no frame decoded
STATUSES = (STATUS_OK, STATUS_TOO_FEW, STATUS_READ_ERROR)


def shard_path(crops_root: str | Path, root_key: str, rel_path: str) -> Path:
    """``<crops_root>/<root_key>/<rel_path minus extension>.npz``.

    Keyed by source file, not by manifest: a video listed in two manifests (e.g. FF++ test
    reals, which are also the reals of the FaceShifter test set) is cropped once.
    """
    rel = PurePosixPath(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"rel_path must be relative and inside the root: {rel_path}")
    return Path(crops_root) / root_key / rel.with_suffix(SUFFIX)


def shard_key(root_key: str, rel_path: str) -> str:
    """Store-relative POSIX key of a shard, e.g. ``ffpp/original_sequences/.../000.npz``."""
    return shard_path(PurePosixPath(), root_key, rel_path).as_posix()


@dataclass
class Shard:
    meta: dict[str, Any]
    jpegs: list[bytes] = field(default_factory=list)
    frame_idx: list[int] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    landmarks: list[np.ndarray | None] = field(default_factory=list)
    sampled_idx: list[int] = field(default_factory=list)
    n_faces: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.jpegs)

    def to_arrays(self) -> dict[str, np.ndarray]:
        n = len(self.jpegs)
        sizes = np.array([len(b) for b in self.jpegs], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        lms = np.full((n, 5, 2), np.nan, dtype=np.float32)
        for i, lm in enumerate(self.landmarks):
            if lm is not None:
                lms[i] = lm
        return {
            "jpeg": np.frombuffer(b"".join(self.jpegs), dtype=np.uint8),
            "offsets": offsets,
            "frame_idx": np.asarray(self.frame_idx, dtype=np.int64),
            "boxes": np.asarray(self.boxes, dtype=np.float32).reshape(n, 4),
            "scores": np.asarray(self.scores, dtype=np.float32),
            "landmarks": lms,
            "sampled_idx": np.asarray(self.sampled_idx, dtype=np.int64),
            "n_faces": np.asarray(self.n_faces, dtype=np.int16),
            "meta": np.array(json.dumps({**self.meta, "format_version": FORMAT_VERSION})),
        }


def write_shard(shard: Shard, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as fh:  # a file object stops numpy from appending ".npz"
        np.savez(fh, **shard.to_arrays())
    os.replace(tmp, path)
    return path


def read_meta(path: str | Path) -> dict[str, Any]:
    """Only the metadata (cheap: npz members are loaded lazily)."""
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta"]))


def read_meta_or_none(path: str | Path) -> dict[str, Any] | None:
    """Metadata, or None if the shard is missing or unreadable (e.g. a broken Drive copy)."""
    try:
        return read_meta(path)
    except (OSError, ValueError, KeyError):
        return None


@dataclass
class LoadedShard:
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.arrays["frame_idx"])

    def jpeg(self, i: int) -> np.ndarray:
        o = self.arrays["offsets"]
        return self.arrays["jpeg"][o[i] : o[i + 1]]


def load_shard(path: str | Path) -> LoadedShard:
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    return LoadedShard(meta, arrays)
