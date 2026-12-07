"""Staged preprocessing on Colab: fetch -> manifests -> crop -> sync to Drive -> delete raw.

Examples (Colab, after the notebook has put the secrets into the environment):
    python scripts/preprocess_staged.py smoke --paths colab --tos-accepted          # 5 per step
    python scripts/preprocess_staged.py smoke --paths colab --tos-accepted --n 3 --steps dfd
    python scripts/preprocess_staged.py full --paths colab --tos-accepted
    python scripts/preprocess_staged.py status --paths colab

Both modes are resumable: rerun the same command after a disconnect. Smoke mode writes a
QA report (contact sheets) for exactly the videos it cropped; for the full QA report run
``python scripts/preprocess.py qa --paths colab`` afterwards.

Steps, in order: ffpp_original, ffpp_Deepfakes, ffpp_Face2Face, ffpp_FaceSwap,
ffpp_NeuralTextures, ffpp_FaceShifter, dfd, celebdf_v2.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dfdet.config import default_configs_root, load_config, to_dict
from dfdet.preprocess import qa, sync
from dfdet.preprocess.detectors import build_detector
from dfdet.preprocess.pipeline import crop_settings_from_config, record_settings, settings_hash
from dfdet.preprocess.staged import (
    ColabFetcher,
    SetupError,
    StagedRunner,
    build_ffpp_from_splits,
    default_steps,
    free_gb,
    select_steps,
)

DEFAULT_CONFIG = default_configs_root() / "data" / "preprocess_staged.yaml"


def make_runner(cfg, args, detector=None, fetcher=None) -> StagedRunner:
    p, st = cfg.preprocess, cfg.staged
    settings = crop_settings_from_config(p)
    sid = settings_hash(settings, {"name": p.detector.name, **to_dict(p.detector.params)})
    record_settings(cfg.paths.crops_store, sid, to_dict(p))
    compression = cfg.data.ffpp.compression
    roots = to_dict(p.roots)
    if detector is None:
        params = {**to_dict(p.detector.params), "device": cfg.runtime.device}
        detector = build_detector(p.detector.name, params)
        on_gpu = getattr(detector, "on_gpu", True)
        if cfg.runtime.device.startswith("cuda") and not on_gpu and not args.allow_cpu:
            raise SetupError(
                "The face detector is not on the GPU (see the warning above). Fix the "
                "onnxruntime-gpu install, or pass --allow-cpu to run slowly on purpose."
            )
    if fetcher is None:
        fetcher = ColabFetcher(
            roots, compression, st.ffpp.script_path, st.ffpp.server, st.celebdf.archive,
            tos_accepted=args.tos_accepted,
        )  # fmt: skip
    print(f"crop settings {sid}: work {cfg.paths.crops_work} -> store {cfg.paths.crops_store}")
    return StagedRunner(
        roots=roots,
        dataset_root=to_dict(p.dataset_root),
        work_root=Path(cfg.paths.crops_work),
        store_root=Path(cfg.paths.crops_store),
        manifests_root=Path(cfg.paths.manifests_root),
        smoke_manifests_root=Path(st.smoke_manifests_root),
        state_dir=Path(st.state_dir),
        detector=detector,
        settings=settings,
        settings_id=sid,
        fetcher=fetcher,
        compression=compression,
        sync_batch=int(st.sync_batch),
        min_free_gb=float(st.min_free_gb),
        celebdf_list=Path(cfg.data.celebdf_v2.list_file),
        expected_celebdf=cfg.data.celebdf_v2.expected_test_videos,
        build_ffpp=build_ffpp_from_splits(
            cfg.data.ffpp.splits_dir, compression, to_dict(cfg.data.ffpp.expected_videos)
        ),
        delete_archives=() if st.celebdf.keep_archive else (Path(st.celebdf.archive),),
    )


def cmd_run(cfg, args, detector=None, fetcher=None) -> int:
    runner = make_runner(cfg, args, detector, fetcher)
    runner.ensure_ffpp_manifests()
    steps = select_steps(default_steps(cfg.data.ffpp.compression), args.steps)
    n = args.n or int(cfg.staged.smoke_videos)
    covered = {}
    for step in steps:
        rows = runner.run_step(step, args.command, n if args.command == "smoke" else None)
        covered[step.name] = rows.drop(columns="shard_key")
    if args.command == "smoke":
        stats = qa.collect_stats(covered, to_dict(cfg.preprocess.dataset_root), runner.store_root)
        report = qa.write_report(stats, cfg.staged.smoke_qa_dir, cfg.preprocess.qa.crops_per_sheet)
        print(qa.summarize_stats(stats).to_string(index=False))
        print(f"smoke QA report -> {report}")
    else:
        print(
            "\nAll requested steps complete. Full QA: python scripts/preprocess.py qa --paths colab"
        )
    return 0


def cmd_status(cfg, args) -> int:
    runner = make_runner(cfg, args, detector=object(), fetcher=object())
    ledger = sync.read_ledger(runner.ledger_file)
    print(f"shards on Drive (ledger): {len(ledger)}, {sum(ledger.values()) / 1024**3:.2f} GB")
    for step in default_steps(cfg.data.ffpp.compression):
        state = "complete" if runner.step_marker(step).is_file() else "not complete"
        print(f"  {step.name:22s} {state}")
    print(f"free raw disk: {free_gb(cfg.paths.raw_root):.1f} GB")
    return 0


def main(argv=None, detector=None, fetcher=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=["smoke", "full", "status"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--paths", choices=["local", "colab"], help="paths profile to use")
    parser.add_argument(
        "--steps",
        type=lambda v: [s for s in v.split(",") if s],
        help="comma-separated subset of steps (default: all, in order)",
    )
    parser.add_argument("--n", type=int, help="smoke: videos per step (default from config)")
    parser.add_argument("--tos-accepted", action="store_true",
                        help="answer the FF++ script's terms-of-use confirmation")  # fmt: skip
    parser.add_argument("--allow-cpu", action="store_true", help="run even if SCRFD is on CPU")
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_intermixed_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, overrides=args.overrides, paths_profile=args.paths)
    try:
        if args.command == "status":
            return cmd_status(cfg, args)
        return cmd_run(cfg, args, detector, fetcher)
    except SetupError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
