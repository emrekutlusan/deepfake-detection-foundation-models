"""Build video manifests (CSV + summary report) for FF++, DFD and Celeb-DF v2.

Examples:
    # FF++ from the official split JSONs alone (no videos needed):
    python scripts/build_manifests.py ffpp
    # ...and check every listed file exists (on Colab, after download):
    python scripts/build_manifests.py ffpp --verify --paths colab
    # DFD / Celeb-DF need the raw data present:
    python scripts/build_manifests.py dfd --paths colab
    python scripts/build_manifests.py celebdf --paths colab

After each build, every manifest in the output directory is re-checked for leakage together,
so datasets built in separate sessions are still checked against each other.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dfdet.config import default_configs_root, load_config
from dfdet.data import manifests as mf
from dfdet.data.ffpp_splits import fetch_ffpp_splits, load_ffpp_splits

DEFAULT_CONFIG = default_configs_root() / "data" / "manifests.yaml"


def _write(built: dict, out_dir: Path, extra: dict | None = None) -> None:
    for name, df in built.items():
        path = mf.write_manifest(df, name, out_dir, extra)
        print(mf.format_summary(name, df, extra))
        print(f"-> {path}\n")


def build_ffpp(cfg, verify: bool) -> dict:
    c = cfg.data.ffpp
    if c.fetch_splits:
        fetch_ffpp_splits(c.splits_dir)
    built = mf.build_ffpp_manifests(
        load_ffpp_splits(c.splits_dir), c.compression, dict(c.expected_videos)
    )
    if verify:
        root = Path(cfg.paths.ffpp_root)
        for name, df in built.items():
            missing = mf.verify_files(df, root)
            if missing:
                raise FileNotFoundError(
                    f"{name}: {len(missing)} of {len(df)} files missing under {root}, "
                    f"e.g. {missing[:5]}"
                )
            print(f"verified {name}: all {len(df)} files present")
    return built


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("dataset", choices=["ffpp", "dfd", "celebdf"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--paths", choices=["local", "colab"], help="paths profile to use")
    parser.add_argument("--verify", action="store_true", help="FF++: check every rel_path exists")
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_intermixed_args()

    cfg = load_config(args.config, overrides=args.overrides, paths_profile=args.paths)
    out_dir = Path(cfg.paths.manifests_root)

    if args.dataset == "ffpp":
        _write(build_ffpp(cfg, args.verify), out_dir)
    elif args.dataset == "dfd":
        c = cfg.data.dfd
        df, stats = mf.build_dfd_manifest(cfg.paths.ffpp_root, c.compression)
        _write({mf.manifest_name(mf.DFD, "test", c.compression): df}, out_dir, stats)
    else:
        c = cfg.data.celebdf_v2
        df, stats = mf.build_celebdf_manifest(
            cfg.paths.celebdf_root, c.list_file, c.expected_test_videos
        )
        _write({mf.manifest_name(mf.CELEBDF, "test"): df}, out_dir, stats)

    everything = mf.load_manifests(out_dir)
    mf.check_leakage(everything)
    print(f"Leakage checks passed across {len(everything)} manifests in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
