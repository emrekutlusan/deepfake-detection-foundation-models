"""Copy finished shards from a fast local work directory to the persistent store (Drive).

On Colab, shards are written to ``/content`` (local disk, atomic rename works) and then
copied to Google Drive in batches. The Drive FUSE mount does not guarantee that a rename is
atomic or that a file is fully uploaded when ``close`` returns. Instead, a copy counts as
finished only once it appears in a **ledger**: an append-only text file in the store with one
``<shard key>\\t<size in bytes>`` line per shard. A batch is copied, each copy's size is checked,
and only then are its lines appended (one write + fsync).

A disconnect mid-batch therefore leaves at worst some files on Drive that are not in the
ledger. The next run does not trust them: it redoes and recopies those videos. A torn last
ledger line (no newline or a malformed size) is ignored for the same reason.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from pathlib import Path

LEDGER_DIR = "_ledger"


def ledger_path(store_root: str | Path, settings_id: str) -> Path:
    return Path(store_root) / LEDGER_DIR / f"{settings_id}.tsv"


def read_ledger(path: str | Path) -> dict[str, int]:
    """Shard key -> size for every complete, well-formed ledger line."""
    path = Path(path)
    if not path.is_file():
        return {}
    out: dict[str, int] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for line in fh:
            if not line.endswith("\n"):
                continue  # torn final write
            key, sep, size = line.rstrip("\r\n").partition("\t")
            if sep and key and size.isdigit():
                out[key] = int(size)
    return out


def append_ledger(path: str | Path, entries: dict[str, int]) -> None:
    if not entries:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{k}\t{v}\n" for k, v in entries.items())
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                text = "\n" + text  # isolate a torn final line instead of extending it
    with open(path, "a", encoding="utf-8", newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def copy_verified(src: Path, dst: Path, attempts: int = 3) -> int:
    """Copy ``src`` to ``dst`` (overwriting) and check the size; returns the size."""
    size = src.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(attempts):
        shutil.copyfile(src, dst)
        if dst.stat().st_size == size:
            return size
    raise OSError(f"copy of {src} to {dst} has the wrong size after {attempts} attempts")


def sync_shards(
    keys: Iterable[str], work_root: str | Path, store_root: str | Path, ledger: str | Path
) -> dict[str, int]:
    """Copy the given shards from ``work_root`` to ``store_root`` and record them.

    Keys missing in ``work_root`` are an error: the caller only syncs what it just wrote.
    Returns the entries appended to the ledger.
    """
    work_root, store_root = Path(work_root), Path(store_root)
    entries: dict[str, int] = {}
    for key in keys:
        src = work_root / key
        if not src.is_file():
            raise FileNotFoundError(f"shard to sync does not exist: {src}")
        entries[key] = copy_verified(src, store_root / key)
    append_ledger(ledger, entries)
    return entries
