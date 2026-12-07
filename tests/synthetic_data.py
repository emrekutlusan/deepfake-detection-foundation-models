"""Synthetic dataset fixtures: tiny split JSONs and directory trees of empty .mp4 files.

They mirror the real on-disk layouts so the builders run exactly as they will on Colab,
without any licensed data. Everything is created under pytest's tmp_path.
"""

from __future__ import annotations

import json
from pathlib import Path

from dfdet.data import manifests as mf

# 3 / 1 / 1 pairs -> 6 / 2 / 2 videos per class per split.
FFPP_SPLITS = {
    "train": [["000", "001"], ["002", "003"], ["004", "005"]],
    "val": [["010", "011"]],
    "test": [["020", "021"]],
}
FFPP_EXPECTED = {"train": 6, "val": 2, "test": 2}

DFD_REAL = ["01__kitchen_pan.mp4", "02__outside_talking.mp4", "03__podium_speech.mp4"]
DFD_FAKE = [
    "01_02__kitchen_pan__ABCD1234.mp4",
    "02_01__outside_talking__EFGH5678.mp4",
    "03_01__podium_speech__IJKL9012.mp4",
    "01_03__kitchen_pan__MNOP3456.mp4",
    "oddly_named_clip.mp4",  # unparseable on purpose
]

# (folder-derived label, path). The official list uses "1 = real"; tests flip this.
CELEBDF_TEST = [
    (mf.REAL, "Celeb-real/id0_0001.mp4"),
    (mf.REAL, "Celeb-real/id1_0003.mp4"),
    (mf.REAL, "YouTube-real/00017.mp4"),
    (mf.FAKE, "Celeb-synthesis/id0_id1_0001.mp4"),
    (mf.FAKE, "Celeb-synthesis/id1_id0_0003.mp4"),
    (mf.FAKE, "Celeb-synthesis/id2_id0_0002.mp4"),
]


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def write_ffpp_splits(splits_dir: Path, splits=FFPP_SPLITS) -> Path:
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, pairs in splits.items():
        (splits_dir / f"{name}.json").write_text(json.dumps(pairs), encoding="utf-8")
    return splits_dir


def make_ffpp_tree(root: Path, splits=FFPP_SPLITS, compression: str = "c23") -> Path:
    methods = (*mf.FFPP_CLASSIC_METHODS, mf.FFPP_HELDOUT_METHOD)
    for pairs in splits.values():
        for t, s in pairs:
            for vid in (t, s):
                touch(root / mf.ffpp_real_path(vid, compression))
            for m in methods:
                touch(root / mf.ffpp_fake_path(m, t, s, compression))
                touch(root / mf.ffpp_fake_path(m, s, t, compression))
    return root


def make_dfd_tree(root: Path, compression: str = "c23") -> Path:
    for name in DFD_REAL:
        touch(root / mf.dfd_real_dir(compression) / name)
    for name in DFD_FAKE:
        touch(root / mf.dfd_fake_dir(compression) / name)
    return root


def make_celebdf_tree(root: Path, one_means_real: bool = True, entries=CELEBDF_TEST) -> Path:
    lines = []
    for label, rel in entries:
        touch(root / rel)
        list_label = (1 - label) if one_means_real else label
        lines.append(f"{list_label} {rel}")
    (root / "List_of_testing_videos.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root
