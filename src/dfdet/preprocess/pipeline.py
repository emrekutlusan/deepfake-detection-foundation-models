"""Video -> face-crop shard, and a resumable loop over a manifest.

Per sampled frame: detect faces, keep only faces whose shorter box side is at least
``min_face_px``, select one, crop it. Selection follows one person through the video: the
largest face on the first frame with a face, then the face overlapping most (IoU) with the
previously selected box; below ``track_iou`` it falls back to the largest face and counts a
*track fallback*. A frame with no such face is a *detection failure*: it is skipped and
counted. A frame with more than one such face is counted as *multi-face*. A video with
fewer than ``min_valid_frames`` crops is written with status ``too_few_frames`` and is never
dropped silently; the loader decides what to do with it, and the QA report lists it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter
from collections.abc import Container, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
from tqdm import tqdm

from dfdet.preprocess import shards as sh
from dfdet.preprocess.detectors import FaceDetector, select_face
from dfdet.preprocess.frames import (
    crop_face,
    encode_jpeg,
    probe_video,
    read_frames,
    sample_indices,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CropSettings:
    frames_per_video: int = 32
    min_valid_frames: int = 8
    size: int = 224
    margin: float = 1.3
    jpeg_quality: int = 95
    min_face_px: int = 32
    track_iou: float = 0.3  # below this IoU to the previous face: take the largest


class StaleShardError(RuntimeError):
    """An existing shard was made with different settings; refusing to mix them."""


def crop_settings_from_config(p: Any) -> CropSettings:
    """CropSettings from the ``preprocess`` config section."""
    return CropSettings(
        frames_per_video=int(p.frames_per_video),
        min_valid_frames=int(p.min_valid_frames),
        size=int(p.crop.size),
        margin=float(p.crop.margin),
        jpeg_quality=int(p.crop.jpeg_quality),
        min_face_px=int(p.min_face_px),
        track_iou=float(p.face_selection.track_iou),
    )


def record_settings(crops_root: str | Path, settings_id: str, preprocess_cfg: Mapping) -> Path:
    """Write ``settings_<hash>.json`` once, and refuse a store made with other settings.

    Shards are keyed by video, not by settings, so two settings in one store would overwrite
    each other's crops. Use a new store directory to change settings deliberately.
    """
    root = Path(crops_root)
    root.mkdir(parents=True, exist_ok=True)
    record = root / f"settings_{settings_id}.json"
    others = sorted(p.name for p in root.glob("settings_*.json") if p != record)
    if others:
        raise StaleShardError(
            f"{root} already holds crops made with other settings ({others}); current "
            f"settings are {settings_id}. Use a new crops directory to change settings."
        )
    if not record.exists():
        payload = {"settings_hash": settings_id, "preprocess": dict(preprocess_cfg)}
        record.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return record


def settings_hash(settings: CropSettings, detector_cfg: Mapping[str, Any]) -> str:
    """Hash of everything that changes the crops (not *where* or *on what device* they run)."""
    det = {k: v for k, v in dict(detector_cfg).items() if k != "device"}
    payload = json.dumps({"crop": asdict(settings), "detector": det}, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def process_video(
    path: str | Path,
    detector: FaceDetector,
    settings: CropSettings,
    meta: Mapping[str, Any] | None = None,
) -> sh.Shard:
    """Sample, detect, crop one video. Read errors become a flagged shard, not an exception."""
    t0 = time.perf_counter()
    shard = sh.Shard(meta=dict(meta or {}))
    error = None
    info = None
    try:
        info = probe_video(path)
        wanted = sample_indices(info.n_frames, settings.frames_per_video)
        shard.sampled_idx = [int(i) for i in wanted]
        decoded = dict(read_frames(path, wanted))
    except (OSError, cv2.error) as e:
        error, decoded = f"{type(e).__name__}: {e}", {}

    n_multi = n_no_face = n_tracked = n_fallback = 0
    prev_box = None
    for idx in shard.sampled_idx:
        frame = decoded.get(idx)
        if frame is None:
            shard.n_faces.append(-1)
            continue
        dets = [d for d in detector.detect(frame) if min(d.width, d.height) >= settings.min_face_px]
        shard.n_faces.append(len(dets))
        tracking = prev_box is not None
        face, fell_back = select_face(dets, prev_box, settings.track_iou)
        if face is None:
            n_no_face += 1
            continue
        n_multi += len(dets) > 1
        n_tracked += tracking
        n_fallback += fell_back
        prev_box = face.box
        crop = crop_face(frame, face.box, settings.margin, settings.size)
        shard.jpegs.append(encode_jpeg(crop, settings.jpeg_quality))
        shard.frame_idx.append(idx)
        shard.boxes.append(face.box)
        shard.scores.append(face.score)
        shard.landmarks.append(face.landmarks)

    n_decoded = len(decoded)
    if n_decoded == 0:
        status = sh.STATUS_READ_ERROR
        error = error or "no frame could be decoded"
    elif len(shard) < settings.min_valid_frames:
        status = sh.STATUS_TOO_FEW
    else:
        status = sh.STATUS_OK
    shard.meta.update(
        status=status,
        error=error,
        n_sampled=len(shard.sampled_idx),
        n_decoded=n_decoded,
        n_valid=len(shard),
        n_no_face=n_no_face,
        n_multi_face=int(n_multi),
        n_tracked=int(n_tracked),
        n_track_fallback=int(n_fallback),
        min_valid_frames=settings.min_valid_frames,
        video=None if info is None else asdict(info),
        detector=detector.name,
        seconds=round(time.perf_counter() - t0, 3),
    )
    return shard


def run_manifest(
    manifest: pd.DataFrame,
    roots: Mapping[str, str | Path],
    dataset_root: Mapping[str, str],
    crops_root: str | Path,
    detector: FaceDetector,
    settings: CropSettings,
    settings_id: str,
    *,
    done: Container[str] | None = None,
    overwrite: bool = False,
    retry_errors: bool = False,
    limit: int | None = None,
    progress: bool = True,
) -> Counter:
    """Crop every video of a manifest into its shard. Safe to interrupt and rerun.

    Args:
        roots: root key -> directory holding the raw videos (e.g. ``{"ffpp": ...}``).
        dataset_root: manifest ``dataset`` value -> root key.
        settings_id: :func:`settings_hash`; existing shards with another hash raise
            :class:`StaleShardError` unless ``overwrite``.
        done: shard keys (:func:`shards.shard_key`) already finished elsewhere, e.g. synced
            to the persistent store; they are skipped without touching ``crops_root``.
        retry_errors: reprocess shards whose status is ``read_error``.
        limit: process at most this many *new* videos (smoke tests).

    Returns:
        Counter of outcomes: ``skipped`` (already done) and one key per new status.
    """
    counts: Counter = Counter()
    tracked = fallbacks = 0
    rows = manifest.to_dict("records")
    for row in tqdm(rows, desc="crops", disable=not progress, mininterval=5):
        if limit is not None and sum(counts[s] for s in sh.STATUSES) >= limit:
            break
        key = dataset_root[row["dataset"]]
        if done is not None and sh.shard_key(key, row["rel_path"]) in done:
            counts["skipped"] += 1
            continue
        out = sh.shard_path(crops_root, key, row["rel_path"])
        old = sh.read_meta_or_none(out) if out.exists() else None
        if old is not None and not overwrite:
            if old.get("settings_hash") != settings_id:
                raise StaleShardError(
                    f"{out} was made with settings {old.get('settings_hash')}, current are "
                    f"{settings_id}. Use a new crops directory, or overwrite deliberately."
                )
            if not (retry_errors and old.get("status") == sh.STATUS_READ_ERROR):
                counts["skipped"] += 1
                continue
        meta = {
            "video_id": row["video_id"],
            "dataset": row["dataset"],
            "rel_path": row["rel_path"],
            "root_key": key,
            "settings_hash": settings_id,
        }
        shard = process_video(Path(roots[key]) / row["rel_path"], detector, settings, meta)
        sh.write_shard(shard, out)
        counts[shard.meta["status"]] += 1
        tracked += shard.meta["n_tracked"]
        fallbacks += shard.meta["n_track_fallback"]
        if shard.meta["status"] != sh.STATUS_OK:
            log.warning("%s: %s %s", row["video_id"], shard.meta["status"], shard.meta["error"])
    if tracked:
        log.info(
            "face tracking fell back to the largest face on %d of %d tracked frames (%.2f%%)",
            fallbacks,
            tracked,
            100 * fallbacks / tracked,
        )
    return counts
