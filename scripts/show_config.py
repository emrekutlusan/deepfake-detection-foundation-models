"""Print a fully composed and resolved config, plus its run hash.

Usage:
    python scripts/show_config.py configs/base.yaml
    python scripts/show_config.py configs/base.yaml --paths colab seed=3
"""

from __future__ import annotations

import argparse

from omegaconf import OmegaConf

from dfdet.config import config_hash, load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", help="YAML config file")
    parser.add_argument("--paths", choices=["local", "colab"], help="Swap the paths profile")
    parser.add_argument("overrides", nargs="*", help="key=value overrides")
    args = parser.parse_intermixed_args()

    cfg = load_config(args.config, overrides=args.overrides, paths_profile=args.paths)
    print(OmegaConf.to_yaml(cfg, resolve=True))
    print(f"# config_hash: {config_hash(cfg)}")


if __name__ == "__main__":
    main()
