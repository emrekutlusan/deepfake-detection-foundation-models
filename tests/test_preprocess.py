"""Preprocessing on synthetic videos (CPU only, no detector weights, no licensed data)."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

from dfdet.config import default_configs_root, load_config  # noqa: E402
from dfdet.data import manifests as mf  # noqa: E402
from dfdet.preprocess import detectors, qa  # noqa: E402
from dfdet.preprocess import shards as sh  # noqa: E402
from dfdet.preprocess.detectors import (  # noqa: E402
    Detection,
    FaceDetector,
    box_iou,
    largest_face,
    select_face,
)
from dfdet.preprocess.frames import (  # noqa: E402
    crop_face,
    decode_jpeg,
    encode_jpeg,
    probe_video,
    sample_indices,
    square_box,
)
from dfdet.preprocess.pipeline import (  # noqa: E402
    CropSettings,
    StaleShardError,
    process_video,
    run_manifest,
    settings_hash,
)
from synthetic_media import BlobFaceDetector, draw_frame, write_video  # noqa: E402

N_FRAMES = 60
BIG, SMALL = (160, 120, 40), (40, 40, 14)


def faces_mixed(i: int):
    """Every 4th frame: no face. Every 3rd (else): a big and a small face. Otherwise one."""
    if i % 4 == 0:
        return []
    if i % 3 == 0:
        return [SMALL, BIG]
    return [BIG]


SETTINGS = CropSettings(frames_per_video=12, min_valid_frames=4, size=224, min_face_px=10)


# --------------------------------------------------------------------------- sampling / crops


def test_sample_indices_uniform_unique_sorted():
    idx = sample_indices(300, 32)
    assert len(idx) == 32 and np.all(np.diff(idx) > 0)
    assert idx[0] >= 0 and idx[-1] < 300
    gaps = np.diff(idx)
    assert gaps.max() - gaps.min() <= 1  # evenly spread
    assert list(sample_indices(5, 32)) == [0, 1, 2, 3, 4]
    assert len(sample_indices(0, 32)) == 0


def test_square_box_and_crop_centre_and_padding():
    assert square_box((10, 20, 30, 60), 1.0) == (0, 20, 40, 60)  # w=20, h=40 -> side 40
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    # Face in the top-left corner: the crop must keep it centred and pad with black.
    crop = crop_face(img, (0, 0, 20, 20), margin=2.0, size=64)
    assert crop.shape == (64, 64, 3)
    assert crop[2, 2].max() == 0  # padded region
    assert crop[48, 48].min() > 150  # image region


def test_jpeg_roundtrip():
    img = draw_frame([BIG])
    back = decode_jpeg(encode_jpeg(img, 95))
    assert back.shape == img.shape
    assert np.abs(back.astype(int) - img.astype(int)).mean() < 3


def test_largest_face_and_min_size():
    small = Detection((0, 0, 10, 10), 0.9)
    big = Detection((0, 0, 50, 40), 0.6)
    assert largest_face([small, big]) is big
    assert largest_face([small], min_size=20) is None


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_select_face_tracks_then_falls_back():
    small = Detection((0, 0, 20, 20), 0.9)
    big = Detection((100, 100, 160, 160), 0.9)
    assert select_face([], None, 0.3) == (None, False)
    assert select_face([small, big], None, 0.3) == (big, False)  # first frame: largest
    # Tracking keeps the (smaller) face that overlaps the previous one.
    assert select_face([small, big], (2, 1, 21, 20), 0.3) == (small, False)
    # Nothing overlaps enough: largest face, and the fallback is reported.
    assert select_face([small, big], (50, 50, 70, 70), 0.3) == (big, True)
    assert select_face([small, big], (12, 0, 32, 20), 0.5) == (big, True)  # IoU 1/3 < 0.5


def test_process_video_follows_one_face(tmp_path):
    """Face A is largest at first; B later grows larger (largest-face would switch to B);
    then A leaves the video (a jump), so selection must fall back to B and count it."""

    def faces(i):
        a, b = (90, 120, 35), (240, 120, 20 if i < 10 else 45)
        return [b] if i >= 25 else [a, b]

    path = write_video(tmp_path / "two.mp4", 30, faces)
    shard = process_video(path, BlobFaceDetector(), SETTINGS)
    centres = [(x1 + x2) / 2 for x1, _, x2, _ in shard.boxes]
    late = [i >= 25 for i in shard.frame_idx]
    assert sum(late) == 2 and len(shard) == 12
    for c, is_late in zip(centres, late, strict=True):
        assert abs(c - (240 if is_late else 90)) <= 4
    assert shard.meta["n_tracked"] == 11
    assert shard.meta["n_track_fallback"] == 1


def test_blob_detector_satisfies_interface():
    det = BlobFaceDetector()
    assert isinstance(det, FaceDetector)
    found = det.detect(draw_frame([SMALL, BIG]))
    assert len(found) == 2


def test_build_detector_registry():
    with pytest.raises(KeyError, match="Unknown face detector"):
        detectors.build_detector("nope")
    try:
        import insightface  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="insightface"):
            detectors.build_detector("scrfd", {"device": "cpu"})


# --------------------------------------------------------------------------- one video


@pytest.fixture
def mixed_video(tmp_path):
    return write_video(tmp_path / "raw" / "vid.mp4", N_FRAMES, faces_mixed)


def test_probe_video(mixed_video):
    info = probe_video(mixed_video)
    assert info.n_frames == N_FRAMES and (info.width, info.height) == (320, 240)


def test_process_video_counts_failures_and_multi_faces(mixed_video):
    shard = process_video(mixed_video, BlobFaceDetector(), SETTINGS, {"video_id": "v"})
    m = shard.meta
    sampled = shard.sampled_idx
    exp_none = sum(1 for i in sampled if i % 4 == 0)
    exp_multi = sum(1 for i in sampled if i % 4 != 0 and i % 3 == 0)
    assert m["n_sampled"] == m["n_decoded"] == 12
    assert m["n_no_face"] == exp_none > 0
    assert m["n_multi_face"] == exp_multi > 0
    assert m["n_valid"] == 12 - exp_none and m["status"] == sh.STATUS_OK
    assert m["video_id"] == "v"
    assert shard.n_faces == [0 if i % 4 == 0 else (2 if i % 3 == 0 else 1) for i in sampled]
    # The largest face was taken everywhere: box width ~ 2 * 40 px, centred at (160, 120).
    for x1, _, x2, _ in shard.boxes:
        assert abs((x2 - x1) - 80) <= 4 and abs((x1 + x2) / 2 - 160) <= 3
    crop = decode_jpeg(shard.jpegs[0])
    assert crop.shape == (224, 224, 3)
    assert np.abs(crop[112, 112].astype(int) - np.array([120, 170, 230])).max() < 40


def test_too_few_frames_is_flagged_not_dropped(tmp_path):
    path = write_video(tmp_path / "few.mp4", N_FRAMES, lambda i: [BIG] if i < 8 else [])
    shard = process_video(path, BlobFaceDetector(), SETTINGS)
    assert 0 < shard.meta["n_valid"] < SETTINGS.min_valid_frames
    assert shard.meta["status"] == sh.STATUS_TOO_FEW
    assert len(shard) == shard.meta["n_valid"]  # the crops it did find are kept


def test_unreadable_video_is_flagged(tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video at all" * 10)
    shard = process_video(bad, BlobFaceDetector(), SETTINGS)
    assert shard.meta["status"] == sh.STATUS_READ_ERROR and shard.meta["error"]
    assert len(shard) == 0


def test_shard_roundtrip_without_pickle(mixed_video, tmp_path):
    shard = process_video(mixed_video, BlobFaceDetector(), SETTINGS, {"video_id": "v"})
    path = sh.write_shard(shard, tmp_path / "s" / "v.npz")
    assert not list(path.parent.glob("*.partial"))
    loaded = sh.load_shard(path)
    assert len(loaded) == len(shard) and loaded.meta["format_version"] == sh.FORMAT_VERSION
    assert bytes(loaded.jpeg(1)) == shard.jpegs[1]
    assert loaded.arrays["boxes"].shape == (len(shard), 4)
    assert np.isnan(loaded.arrays["landmarks"]).all()  # blob detector has no landmarks
    assert sh.read_meta(path)["n_valid"] == len(shard)


def test_shard_path_rejects_escape():
    p = sh.shard_path("/crops", "ffpp", "a/b/c.mp4")
    assert p.as_posix().endswith("/crops/ffpp/a/b/c.npz")
    with pytest.raises(ValueError):
        sh.shard_path("/crops", "ffpp", "../x.mp4")


# --------------------------------------------------------------------------- manifest runs

ROOTS_KEY = {"ffpp": "ffpp", "ffpp_faceshifter": "ffpp", "celebdf_v2": "celebdf_v2"}


def _manifest(tmp_path) -> tuple[pd.DataFrame, dict]:
    """5 FF++-style videos (one never has a face, one is corrupt) + 1 Celeb-DF video."""
    ffpp_root, celeb_root = tmp_path / "raw" / "ffpp", tmp_path / "raw" / "celeb"
    rows = []
    specs = [
        ("ffpp", "youtube", 0, "original_sequences/youtube/c23/videos/000.mp4", faces_mixed),
        ("ffpp", "Deepfakes", 1, "manipulated_sequences/Deepfakes/c23/videos/000_001.mp4",
         faces_mixed),
        ("ffpp", "Deepfakes", 1, "manipulated_sequences/Deepfakes/c23/videos/001_000.mp4",
         lambda i: []),
        ("ffpp", "Face2Face", 1, "manipulated_sequences/Face2Face/c23/videos/000_001.mp4", None),
        ("ffpp", "youtube", 0, "original_sequences/youtube/c23/videos/001.mp4", faces_mixed),
        ("celebdf_v2", "Celeb-real", 0, "Celeb-real/id0_0001.mp4", faces_mixed),
    ]  # fmt: skip
    for ds, method, label, rel, faces in specs:
        root = celeb_root if ds == "celebdf_v2" else ffpp_root
        if faces is None:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(b"\x00" * 100)
        else:
            write_video(root / rel, 30, faces)
        vid = f"{method}/{rel.rsplit('/', 1)[-1][:-4]}"
        rows.append(dict(video_id=vid, dataset=ds, method=method, label=label, split="test",
                         identities="", rel_path=rel, compression="c23"))  # fmt: skip
    df = pd.DataFrame(rows, columns=mf.COLUMNS)
    return df, {"ffpp": ffpp_root, "celebdf_v2": celeb_root}


def test_run_manifest_is_resumable(tmp_path):
    df, roots = _manifest(tmp_path)
    crops = tmp_path / "crops"
    sid = settings_hash(SETTINGS, {"name": "blob"})
    det = BlobFaceDetector()

    first = run_manifest(df, roots, ROOTS_KEY, crops, det, SETTINGS, sid, limit=2, progress=False)
    assert sum(first.values()) == 2
    calls = det.calls
    second = run_manifest(df, roots, ROOTS_KEY, crops, det, SETTINGS, sid, progress=False)
    assert second["skipped"] == 2
    assert second[sh.STATUS_OK] == 2 and second[sh.STATUS_TOO_FEW] == 1
    assert second[sh.STATUS_READ_ERROR] == 1
    third = run_manifest(df, roots, ROOTS_KEY, crops, det, SETTINGS, sid, progress=False)
    assert third == {"skipped": len(df)}
    assert det.calls > calls  # second run did new work; third did none:
    calls = det.calls
    run_manifest(df, roots, ROOTS_KEY, crops, det, SETTINGS, sid, progress=False)
    assert det.calls == calls
    assert (crops / "celebdf_v2" / "Celeb-real" / "id0_0001.npz").is_file()
    assert not list(crops.rglob("*.partial"))

    # A broken shard (e.g. bad Drive copy) is redone; read errors only with retry_errors.
    broken = sh.shard_path(crops, "ffpp", df.loc[0, "rel_path"])
    broken.write_bytes(b"garbage")
    again = run_manifest(df, roots, ROOTS_KEY, crops, det, SETTINGS, sid, progress=False)
    assert again[sh.STATUS_OK] == 1 and again["skipped"] == len(df) - 1
    retried = run_manifest(
        df, roots, ROOTS_KEY, crops, det, SETTINGS, sid, retry_errors=True, progress=False
    )
    assert retried[sh.STATUS_READ_ERROR] == 1


def test_run_manifest_refuses_to_mix_settings(tmp_path):
    df, roots = _manifest(tmp_path)
    crops = tmp_path / "crops"
    det = BlobFaceDetector()
    sid = settings_hash(SETTINGS, {"name": "blob"})
    run_manifest(df, roots, ROOTS_KEY, crops, det, SETTINGS, sid, limit=1, progress=False)
    other = CropSettings(frames_per_video=16, min_valid_frames=4, min_face_px=10)
    other_id = settings_hash(other, {"name": "blob"})
    assert other_id != sid
    assert settings_hash(SETTINGS, {"name": "blob", "device": "cpu"}) == sid  # device-agnostic
    with pytest.raises(StaleShardError):
        run_manifest(df, roots, ROOTS_KEY, crops, det, other, other_id, progress=False)
    redo = run_manifest(
        df, roots, ROOTS_KEY, crops, det, other, other_id, overwrite=True, progress=False
    )
    assert "skipped" not in redo


def test_qa_report(tmp_path):
    df, roots = _manifest(tmp_path)
    crops, out = tmp_path / "crops", tmp_path / "outputs" / "qa"
    sid = settings_hash(SETTINGS, {"name": "blob"})
    run_manifest(df.iloc[:-1], roots, ROOTS_KEY, crops, BlobFaceDetector(), SETTINGS, sid,
                 progress=False)  # fmt: skip
    stats = qa.collect_stats({"synthetic_test": df}, ROOTS_KEY, crops)
    by_vid = stats.set_index("video_id")["status"]
    assert by_vid["Deepfakes/001_000"] == sh.STATUS_TOO_FEW
    assert by_vid["Face2Face/000_001"] == sh.STATUS_READ_ERROR
    assert by_vid["Celeb-real/id0_0001"] == "missing"

    summary = qa.summarize_stats(stats).set_index(["dataset", "method"])
    yt = summary.loc[("ffpp", "youtube")]
    assert yt["videos"] == 2 and yt[sh.STATUS_OK] == 2
    sampled = sample_indices(30, SETTINGS.frames_per_video)
    exp_fail = np.mean([i % 4 == 0 for i in sampled])
    assert yt["face_fail_rate"] == pytest.approx(exp_fail, abs=1e-3)
    assert yt["multi_face_rate"] > 0
    assert summary.loc[("ffpp", "Deepfakes")]["flagged_rate"] == 0.5
    assert np.isnan(summary.loc[("ffpp", "Face2Face")]["face_fail_rate"])  # nothing decoded

    report = qa.write_report(stats, out, n_per_sheet=4)
    text = report.read_text(encoding="utf-8")
    assert "Flagged videos (3)" in text  # too_few + read_error + missing
    for name in ("summary.csv", "per_video.csv", "flagged.csv"):
        assert (out / name).is_file()
    sheet = cv2.imread(str(out / "contact_sheets" / "ffpp__youtube.png"))
    assert sheet is not None and sheet.shape[1] == 6 * 112
    assert not (out / "contact_sheets" / "ffpp__Face2Face.png").exists()  # no crops to show


# --------------------------------------------------------------------------- CLI


def test_preprocess_config_resolves_on_both_machines():
    for profile in ("local", "colab"):
        cfg = load_config(default_configs_root() / "data" / "preprocess.yaml",
                          paths_profile=profile)  # fmt: skip
        p = cfg.preprocess
        assert set(p.dataset_root.values()) <= set(p.roots)
        assert {"ffpp", "ffpp_faceshifter", "dfd", "celebdf_v2"} <= set(p.dataset_root)
        assert p.crop.size == 224 and p.crop.margin == 1.3 and p.crop.jpeg_quality == 95


def test_cli_end_to_end(tmp_path, monkeypatch):
    df, roots = _manifest(tmp_path)
    manifests_dir = tmp_path / "outputs" / "manifests"
    mf.write_manifest(df.astype({c: "string" for c in mf.COLUMNS if c != "label"}),
                      "synthetic_test", manifests_dir)  # fmt: skip
    for var, val in {
        "DFDET_FFPP_ROOT": roots["ffpp"],
        "DFDET_CELEBDF_ROOT": roots["celebdf_v2"],
        "DFDET_CROPS_STORE": tmp_path / "crops",
        "DFDET_OUTPUT_ROOT": tmp_path / "outputs",
    }.items():
        monkeypatch.setenv(var, str(val))
    monkeypatch.setitem(detectors.DETECTORS, "blob", BlobFaceDetector)
    monkeypatch.syspath_prepend(str(default_configs_root().parent / "scripts"))
    import preprocess as cli

    common = ["--manifests", "synthetic_test", "preprocess.detector.name=blob",
              "runtime.device=cpu"]  # fmt: skip
    for cmd in ("run", "qa"):
        monkeypatch.setattr(sys, "argv", ["preprocess.py", cmd, *common])
        assert cli.main() == 0
    assert len(list((tmp_path / "crops").rglob("*.npz"))) == len(df)
    assert len(list((tmp_path / "crops").glob("settings_*.json"))) == 1
    assert (tmp_path / "outputs" / "qa" / "preprocess" / "report.md").is_file()
