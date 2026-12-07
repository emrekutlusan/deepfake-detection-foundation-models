"""Configuration loading: YAML files composed via a ``defaults`` list, plus CLI overrides.

A config file may start with::

    defaults:
      - paths/local        # -> <configs_root>/paths/local.yaml
      - data/ffpp_c23

Defaults are loaded recursively and merged in order; the file's own keys are merged
on top, then any ``key=value`` overrides. Paths and machine-specific values come from
environment variables through OmegaConf's ``${oc.env:VAR,default}`` resolver, so the
same config runs locally, on Colab and (Phase 2) in a container.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

DEFAULTS_KEY = "defaults"

# Keys that describe *where* things run, not *what* is run. They are excluded from the
# config hash so the same experiment gets the same run ID on every machine.
NON_SEMANTIC_KEYS: tuple[str, ...] = ("paths", "runtime")


def default_configs_root() -> Path:
    """Repository ``configs/`` directory (works for editable installs and from a clone)."""
    return Path(__file__).resolve().parents[2] / "configs"


def _resolve_default(name: str, configs_root: Path) -> Path:
    path = configs_root / name
    if path.suffix != ".yaml":
        path = path.with_suffix(".yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Config default '{name}' not found at {path}")
    return path


def _load_recursive(path: Path, configs_root: Path, stack: tuple[Path, ...]) -> DictConfig:
    path = path.resolve()
    if path in stack:
        chain = " -> ".join(p.name for p in (*stack, path))
        raise ValueError(f"Cyclic config defaults: {chain}")

    raw = OmegaConf.load(path)
    if not isinstance(raw, DictConfig):
        raise TypeError(f"Top level of {path} must be a mapping")

    defaults = raw.pop(DEFAULTS_KEY, None) or []
    if isinstance(defaults, str):
        defaults = [defaults]

    merged = OmegaConf.create()
    for name in defaults:
        child = _load_recursive(
            _resolve_default(str(name), configs_root), configs_root, (*stack, path)
        )
        merged = OmegaConf.merge(merged, child)
    return OmegaConf.merge(merged, raw)


def load_config(
    path: str | Path,
    overrides: Sequence[str] | None = None,
    configs_root: str | Path | None = None,
    resolve: bool = True,
    paths_profile: str | None = None,
) -> DictConfig:
    """Load a composed config.

    Args:
        path: YAML file to load.
        overrides: ``["train.lr=1e-4", "seed=3"]`` style dotlist overrides.
        configs_root: Directory that ``defaults`` entries are relative to.
        resolve: Resolve interpolations now, so a missing env var fails at load time
            rather than halfway through a Colab run.
        paths_profile: e.g. ``"colab"``: merge ``paths/<profile>.yaml`` over whatever paths
            the config composed, *before* resolving, so every ``${paths.*}`` reference
            (also outside ``paths``) points at the chosen machine.
    """
    root = Path(configs_root) if configs_root is not None else default_configs_root()
    cfg = _load_recursive(Path(path), root, stack=())
    if paths_profile:
        profile = _load_recursive(_resolve_default(f"paths/{paths_profile}", root), root, ())
        cfg.pop("paths", None)  # replace, don't mix keys from two machines
        cfg = OmegaConf.merge(cfg, profile)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    if resolve:
        OmegaConf.resolve(cfg)
    # Struct mode: a typo in a later attribute access raises instead of returning None.
    OmegaConf.set_struct(cfg, True)
    return cfg


def to_dict(cfg: DictConfig) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def config_hash(
    cfg: DictConfig, exclude: Iterable[str] = NON_SEMANTIC_KEYS, length: int = 10
) -> str:
    """Stable short hash of the experiment-defining part of a config (used for run IDs)."""
    data = {k: v for k, v in to_dict(cfg).items() if k not in set(exclude)}
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]


def save_config(cfg: DictConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
