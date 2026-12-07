"""Official FaceForensics++ train/val/test splits.

The split JSONs are not committed. The FaceForensics repository licence (MIT-style) covers
"the Software", but the splits are part of the dataset definition, which is under separate
non-commercial terms of use. That makes redistribution unclear, so the files are fetched at
runtime from the official repository into a cache directory outside version control.

Each JSON is a list of ``[target, source]`` pairs of 3-digit video IDs.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path

SPLITS = ("train", "val", "test")
OFFICIAL_SPLITS_URL = (
    "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{split}.json"
)
_ID = re.compile(r"^\d{3}$")

Pair = tuple[str, str]


def _validate(data: object, split: str) -> list[Pair]:
    if not isinstance(data, list) or not data:
        raise ValueError(f"FF++ split '{split}': expected a non-empty list of pairs")
    pairs: list[Pair] = []
    for i, item in enumerate(data):
        if (
            not isinstance(item, list | tuple)
            or len(item) != 2
            or not all(isinstance(x, str) and _ID.match(x) for x in item)
        ):
            raise ValueError(
                f"FF++ split '{split}' entry {i} is not a pair of 3-digit IDs: {item!r}"
            )
        if item[0] == item[1]:
            raise ValueError(f"FF++ split '{split}' entry {i} pairs a video with itself: {item!r}")
        pairs.append((item[0], item[1]))
    return pairs


def fetch_ffpp_splits(
    splits_dir: str | Path, url_template: str = OFFICIAL_SPLITS_URL, timeout: float = 30.0
) -> Path:
    """Fetch any missing split JSONs from the official repository into ``splits_dir``."""
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        target = splits_dir / f"{split}.json"
        if target.is_file():
            continue
        url = url_template.format(split=split)
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (fixed https URL)
            payload = resp.read()
        _validate(json.loads(payload), split)  # never cache a malformed file
        fd, tmp = tempfile.mkstemp(dir=splits_dir, suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, target)
    return splits_dir


def load_ffpp_splits(splits_dir: str | Path) -> dict[str, list[Pair]]:
    """Load and validate ``train/val/test.json`` from ``splits_dir``."""
    splits_dir = Path(splits_dir)
    out: dict[str, list[Pair]] = {}
    for split in SPLITS:
        path = splits_dir / f"{split}.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Run with fetching enabled to get the official splits."
            )
        out[split] = _validate(json.loads(path.read_text(encoding="utf-8")), split)
    return out
