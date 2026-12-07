"""Crop faces from every video in the manifests into per-video shards, then write a QA report.

Examples (Colab):
    python scripts/preprocess.py run --paths colab                     # all manifests in config
    python scripts/preprocess.py run --paths colab --manifests ffpp_c23_val,dfd_c23_test --limit 5
    python scripts/preprocess.py qa --paths colab

`run` is resumable: finished videos are skipped, so just rerun it after a disconnect.
Shards made with different crop/detector settings are refused rather than mixed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from dfdet.config import default_configs_root, load_config, to_dict
from dfdet.data.manifests import read_manifest
from dfdet.preprocess import qa
from dfdet.preprocess.detectors import build_detector
from dfdet.preprocess.pipeline import CropSettings, run_manifest, settings_hash

DEFAULT_CONFIG = default_configs_root() / "data" / "preprocess.yaml"


def crop_settings(p) -> CropSettings:
    return CropSettings(
        frames_per_video=p.frames_per_video,
        min_valid_frames=p.min_valid_frames,
        size=p.crop.size,
        margin=p.crop.margin,
        jpeg_quality=p.crop.jpeg_quality,
        min_face_px=p.min_face_px,
    )


def load_manifests(cfg, names):
    root = Path(cfg.paths.manifests_root)
    out = {}
    for name in names:
        path = root / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"manifest {path} not found; run build_manifests.py first")
        out[name] = read_manifest(path)
    return out


def cmd_run(cfg, args) -> int:
    p = cfg.preprocess
    settings = crop_settings(p)
    det_cfg = {"name": p.detector.name, **to_dict(p.detector.params)}
    sid = settings_hash(settings, det_cfg)
    crops_root = Path(cfg.paths.crops_store)
    crops_root.mkdir(parents=True, exist_ok=True)
    record = crops_root / f"settings_{sid}.json"
    if not record.exists():
        record.write_text(
            json.dumps({"settings_hash": sid, "preprocess": to_dict(p)}, indent=2),
            encoding="utf-8",
        )

    detector = build_detector(
        p.detector.name, {**to_dict(p.detector.params), "device": cfg.runtime.device}
    )
    manifests = load_manifests(cfg, args.manifests or list(p.manifests))
    print(f"settings {sid} -> {crops_root}")
    for name, df in manifests.items():
        counts = run_manifest(
            df,
            to_dict(p.roots),
            to_dict(p.dataset_root),
            crops_root,
            detector,
            settings,
            sid,
            overwrite=args.overwrite,
            retry_errors=args.retry_errors,
            limit=args.limit,
        )
        print(f"{name}: {dict(counts)}")
    return 0


def cmd_qa(cfg, args) -> int:
    p = cfg.preprocess
    manifests = load_manifests(cfg, args.manifests or list(p.manifests))
    stats = qa.collect_stats(manifests, to_dict(p.dataset_root), cfg.paths.crops_store)
    report = qa.write_report(stats, p.qa.out_dir, p.qa.crops_per_sheet, p.qa.seed)
    print(qa.summarize_stats(stats).to_string(index=False))
    print(f"-> {report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=["run", "qa"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--paths", choices=["local", "colab"], help="paths profile to use")
    parser.add_argument(
        "--manifests", type=lambda v: [m for m in v.split(",") if m], help="comma-separated"
    )
    parser.add_argument("--limit", type=int, help="run: at most N new videos per manifest")
    parser.add_argument("--overwrite", action="store_true", help="run: redo existing shards")
    parser.add_argument(
        "--retry-errors", action="store_true", help="run: redo shards with status read_error"
    )
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_intermixed_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, overrides=args.overrides, paths_profile=args.paths)
    return cmd_run(cfg, args) if args.command == "run" else cmd_qa(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
