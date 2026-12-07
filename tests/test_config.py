from pathlib import Path

import pytest
from omegaconf.errors import ConfigAttributeError

from dfdet.config import config_hash, default_configs_root, load_config


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_are_merged_in_order_and_file_wins(tmp_path):
    _write(tmp_path / "a.yaml", "x: 1\ny: a\n")
    _write(tmp_path / "sub/b.yaml", "y: b\nz: b\n")
    exp = _write(tmp_path / "exp.yaml", "defaults: [a, sub/b]\nz: exp\n")

    cfg = load_config(exp, configs_root=tmp_path)

    assert (cfg.x, cfg.y, cfg.z) == (1, "b", "exp")
    assert "defaults" not in cfg


def test_cli_overrides_win(tmp_path):
    exp = _write(tmp_path / "exp.yaml", "train:\n  lr: 0.001\n")
    cfg = load_config(exp, overrides=["train.lr=0.01", "seed=4"], configs_root=tmp_path)
    assert cfg.train.lr == 0.01
    assert cfg.seed == 4


def test_env_vars_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("DFDET_TEST_ROOT", "/somewhere")
    exp = _write(tmp_path / "exp.yaml", "paths:\n  root: ${oc.env:DFDET_TEST_ROOT,./fallback}\n")
    assert load_config(exp, configs_root=tmp_path).paths.root == "/somewhere"

    monkeypatch.delenv("DFDET_TEST_ROOT")
    assert load_config(exp, configs_root=tmp_path).paths.root == "./fallback"


def test_missing_required_env_var_fails_at_load(tmp_path, monkeypatch):
    monkeypatch.delenv("DFDET_DEFINITELY_UNSET", raising=False)
    exp = _write(tmp_path / "exp.yaml", "p: ${oc.env:DFDET_DEFINITELY_UNSET}\n")
    with pytest.raises(Exception, match="DFDET_DEFINITELY_UNSET"):
        load_config(exp, configs_root=tmp_path)


def test_cycle_detected(tmp_path):
    _write(tmp_path / "a.yaml", "defaults: [b]\n")
    _write(tmp_path / "b.yaml", "defaults: [a]\n")
    with pytest.raises(ValueError, match="Cyclic"):
        load_config(tmp_path / "a.yaml", configs_root=tmp_path)


def test_struct_mode_catches_typos(tmp_path):
    cfg = load_config(_write(tmp_path / "exp.yaml", "lr: 1\n"), configs_root=tmp_path)
    with pytest.raises(ConfigAttributeError):
        _ = cfg.lrr


def test_hash_ignores_paths_but_not_hyperparameters(tmp_path):
    exp = _write(tmp_path / "exp.yaml", "paths:\n  root: /a\nlr: 1\n")
    h = config_hash(load_config(exp, configs_root=tmp_path))
    assert h == config_hash(load_config(exp, ["paths.root=/b"], configs_root=tmp_path))
    assert h != config_hash(load_config(exp, ["lr=2"], configs_root=tmp_path))


def test_repo_base_config_loads():
    cfg = load_config(default_configs_root() / "base.yaml")
    expected = {"raw_root", "crops_store", "crops_work", "manifests_root", "output_root"}
    assert expected <= set(cfg.paths)
    assert cfg.tracking.wandb is False


def test_paths_profile_swaps_before_resolving(tmp_path, monkeypatch):
    for var in ("DFDET_RAW_ROOT", "DFDET_CACHE_ROOT", "DFDET_FFPP_ROOT"):
        monkeypatch.delenv(var, raising=False)
    exp = default_configs_root() / "data" / "manifests.yaml"
    local = load_config(exp)
    colab = load_config(exp, paths_profile="colab", overrides=["seed=2"])
    assert local.paths.ffpp_root == "./data/raw/FaceForensics++"
    assert colab.paths.ffpp_root == "/content/raw/FaceForensics++"
    # references outside `paths` follow the swapped profile too
    assert colab.data.ffpp.splits_dir == "/content/drive/MyDrive/dfdet/cache/ffpp_splits"
    assert colab.seed == 2
