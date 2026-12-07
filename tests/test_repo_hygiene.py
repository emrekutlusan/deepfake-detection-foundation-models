"""Guards against accidentally committing licensed data or download tooling.

FaceForensics++, DFD and Celeb-DF are licensed for non-commercial research only, and
their terms forbid redistribution. This test fails if any tracked file looks like data,
derived frames/crops, weights or a dataset download script.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_SUFFIXES = {
    ".mp4", ".avi", ".mov", ".mkv",                  # videos
    ".jpg", ".jpeg", ".npz", ".npy", ".h5",          # frames / crops / arrays
    ".zip", ".tar", ".gz",                           # archives
    ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", # weights
}  # fmt: skip
IMAGE_SUFFIXES = {".png", ".svg"}
ALLOWED_IMAGE_DIR = "docs/figures/"
FORBIDDEN_NAME = re.compile(r"download", re.IGNORECASE)
# Dataset hosting endpoints that must never appear in tracked text files.
FORBIDDEN_TEXT = re.compile(r"drive\.google\.com/(file|uc|open)|vc\.in\.tum\.de", re.IGNORECASE)


def _tracked_files() -> list[str]:
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO_ROOT, check=True, capture_output=True
    ).stdout.decode("utf-8")
    return [f for f in out.split("\0") if f]


def test_no_data_or_weights_tracked():
    bad = []
    for f in _tracked_files():
        suffix = Path(f).suffix.lower()
        stray_image = suffix in IMAGE_SUFFIXES and not f.startswith(ALLOWED_IMAGE_DIR)
        if suffix in FORBIDDEN_SUFFIXES or stray_image:
            bad.append(f)
    assert not bad, f"Data/weights must not be committed: {bad}"


def test_no_download_scripts_tracked():
    bad = [f for f in _tracked_files() if FORBIDDEN_NAME.search(Path(f).name)]
    assert not bad, f"Dataset download scripts must not be committed: {bad}"


def test_no_dataset_links_in_tracked_text():
    bad = []
    for f in _tracked_files():
        path = REPO_ROOT / f
        if f == "tests/test_repo_hygiene.py" or path.suffix.lower() in IMAGE_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        if FORBIDDEN_TEXT.search(text):
            bad.append(f)
    assert not bad, f"Dataset download links must not be committed: {bad}"


CODE_DIRS = ("src", "configs", "scripts", "tests", "notebooks", "service", ".github")
CODE_SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".ipynb", ".md", ".txt", ".cfg"}


def test_code_is_never_gitignored():
    """Over-broad ignore rules (e.g. an unanchored `data/`) must not hide source files."""
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    candidates = [
        str(p.relative_to(REPO_ROOT).as_posix())
        for d in CODE_DIRS
        if (REPO_ROOT / d).is_dir()
        for p in (REPO_ROOT / d).rglob("*")
        if p.is_file()
        and p.suffix in CODE_SUFFIXES
        and not any(part == "__pycache__" or part.endswith(".egg-info") for part in p.parts)
    ]
    res = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"],
        cwd=REPO_ROOT,
        input="\0".join(candidates).encode("utf-8"),
        capture_output=True,
    )
    ignored = [f for f in res.stdout.decode("utf-8").split("\0") if f]
    assert not ignored, f"Source files are gitignored and would never be committed: {ignored}"


def test_notebooks_have_no_outputs():
    """Committed notebooks must be saved without outputs: outputs of the preprocessing
    launcher contain dataset faces (contact sheets) and run logs."""
    import json

    notebooks = [f for f in _tracked_files() if f.endswith(".ipynb")]
    bad = []
    for f in notebooks:
        nb = json.loads((REPO_ROOT / f).read_text(encoding="utf-8"))
        for i, cell in enumerate(nb.get("cells", [])):
            if cell.get("outputs") or cell.get("execution_count") is not None:
                bad.append(f"{f} cell {i}: outputs / execution count")
            if cell.get("attachments"):
                bad.append(f"{f} cell {i}: embedded attachments")
        if "widgets" in nb.get("metadata", {}):
            bad.append(f"{f}: saved widget state")
    assert not bad, "Clear all outputs before committing (Edit -> Clear all outputs): " + str(bad)
