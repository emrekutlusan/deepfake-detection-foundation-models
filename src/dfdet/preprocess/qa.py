"""Preprocessing QA: per-video stats, failure rates per dataset/method, contact sheets.

Everything written here contains or describes dataset faces, so it goes under
``outputs/`` (git-ignored) and is never committed.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dfdet.preprocess import shards as sh
from dfdet.preprocess.frames import decode_jpeg

GROUP = ["dataset", "split", "method"]
COUNT_COLS = [
    "n_sampled",
    "n_decoded",
    "n_valid",
    "n_no_face",
    "n_multi_face",
    "n_tracked",
    "n_track_fallback",
]


def collect_stats(
    manifests: Mapping[str, pd.DataFrame],
    dataset_root: Mapping[str, str],
    crops_root: str | Path,
) -> pd.DataFrame:
    """One row per (manifest, video) with the shard's status and counts.

    Status ``missing`` = not processed yet; ``unreadable`` = shard exists but is broken.
    """
    rows = []
    for name, df in manifests.items():
        for r in df.to_dict("records"):
            path = sh.shard_path(crops_root, dataset_root[r["dataset"]], r["rel_path"])
            meta = sh.read_meta_or_none(path) if path.exists() else None
            status = meta["status"] if meta else ("unreadable" if path.exists() else "missing")
            row = {
                "manifest": name,
                **{k: r[k] for k in ("video_id", "dataset", "split", "method", "label")},
                "status": status,
                "shard": str(path),
                "error": (meta or {}).get("error"),
            }
            row.update({c: int((meta or {}).get(c, 0)) for c in COUNT_COLS})
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_stats(stats: pd.DataFrame) -> pd.DataFrame:
    """Per dataset/split/method: video statuses and frame-level failure / multi-face rates.

    Rates are over *decoded* frames, so a read error is not mistaken for a detector failure.
    """
    if stats.empty:
        return pd.DataFrame()
    g = stats.groupby(GROUP, observed=True, dropna=False)
    out = g.size().rename("videos").to_frame()
    statuses = [*sh.STATUSES, "missing", "unreadable"]
    for s in statuses:
        out[s] = g["status"].apply(lambda x, s=s: int((x == s).sum()))
    sums = g[COUNT_COLS].sum()
    out = out.join(sums)
    dec = out["n_decoded"].where(out["n_decoded"] > 0)
    out["face_fail_rate"] = (out["n_no_face"] / dec).round(4)
    out["multi_face_rate"] = (out["n_multi_face"] / dec).round(4)
    trk = out["n_tracked"].where(out["n_tracked"] > 0)
    out["track_fallback_rate"] = (out["n_track_fallback"] / trk).round(4)
    out["flagged_rate"] = (
        (out[sh.STATUS_TOO_FEW] + out[sh.STATUS_READ_ERROR]) / out["videos"]
    ).round(4)
    return out.reset_index()


def contact_sheet(
    shard_paths: list[str | Path],
    n: int = 36,
    cols: int = 6,
    tile: int = 112,
    seed: int = 0,
    title: str = "",
) -> np.ndarray | None:
    """Grid of ``n`` random crops: random videos, random frames.

    One frame per video when there are at least ``n`` videos (more variety), otherwise a
    few distinct frames from each.
    """
    rng = np.random.default_rng(seed)
    paths = list(shard_paths)
    rng.shuffle(paths)
    per_video = max(1, -(-n // max(len(paths), 1)))
    tiles = []
    for p in paths:
        if len(tiles) >= n:
            break
        try:
            s = sh.load_shard(p)
        except (OSError, ValueError, KeyError):
            continue
        k = min(per_video, len(s), n - len(tiles))
        for i in rng.choice(len(s), size=k, replace=False) if k else []:
            tiles.append(cv2.resize(decode_jpeg(s.jpeg(int(i))), (tile, tile)))
    if not tiles:
        return None
    rows = -(-len(tiles) // cols)
    grid = np.zeros((rows * tile, cols * tile, 3), dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile] = t
    if title:
        bar = np.full((24, grid.shape[1], 3), 255, dtype=np.uint8)
        cv2.putText(bar, title, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        grid = np.vstack([bar, grid])
    return grid


def write_report(
    stats: pd.DataFrame, out_dir: str | Path, n_per_sheet: int = 36, seed: int = 0
) -> Path:
    """Write summary/per-video/flagged CSVs, contact sheets and ``report.md``."""
    out_dir = Path(out_dir)
    sheets_dir = out_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_stats(stats)
    stats.to_csv(out_dir / "per_video.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    flagged = stats[stats["status"] != sh.STATUS_OK]
    flagged.to_csv(out_dir / "flagged.csv", index=False)

    sheets = []
    for (dataset, method), grp in stats.drop_duplicates("shard").groupby(
        ["dataset", "method"], observed=True
    ):
        paths = grp.loc[grp["status"].isin(sh.STATUSES), "shard"].tolist()
        img = contact_sheet(paths, n=n_per_sheet, seed=seed, title=f"{dataset} / {method}")
        if img is not None:
            p = sheets_dir / f"{dataset}__{method}.png"
            cv2.imwrite(str(p), img)
            sheets.append(p.name)

    lines = [
        "# Preprocessing QA",
        "",
        "Frame rates are over decoded frames. `face_fail_rate` = frames with no face kept;",
        "`multi_face_rate` = frames where more than one face passed the filters.",
        "`track_fallback_rate` = tracked frames (after a video's first face) where no face",
        "overlapped the previous one enough, so the largest face was taken instead.",
        "`flagged` videos (too_few_frames, read_error) are kept with a status, not dropped.",
        "",
        "## Summary",
        "",
        "```",
        summary.to_string(index=False) if not summary.empty else "(no videos)",
        "```",
        "",
        f"## Flagged videos ({len(flagged)})",
        "",
        "```",
        flagged[["manifest", "video_id", "status", "n_valid", "n_decoded"]]
        .assign(error=flagged["error"].fillna("").astype(str).str.slice(0, 60))
        .to_string(index=False)
        if not flagged.empty
        else "(none)",
        "```",
        "",
        "## Contact sheets",
        "",
        *[f"- contact_sheets/{s}" for s in sheets],
        "",
    ]
    report = out_dir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
