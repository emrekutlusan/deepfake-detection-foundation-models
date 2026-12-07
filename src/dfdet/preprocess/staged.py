"""Staged preprocessing for a machine whose raw-video disk is small and ephemeral (Colab).

The datasets do not fit on the Colab disk next to each other, and the VM can be recycled at
any time. So preprocessing runs one **step** (one dataset or FF++ method) at a time::

    fetch raw videos to /content -> build/verify manifests -> crop into the local work dir
    -> copy finished shards to Drive in batches (ledger) -> delete raw videos -> check disk

Resumability:
    * A video counts as done only once its shard is in the Drive ledger (:mod:`.sync`).
      After a VM reset a step is fetched again and only the videos not in the ledger are
      cropped, so a disconnect costs at most the current sync batch.
    * A step that finished in full mode leaves a marker in the store and is skipped.
    * Raw fetches leave a marker on the local disk, so rerunning a cell in the same VM does
      not fetch again.

Smoke mode crops ``n`` videos per step (the first ``n`` manifest videos present on disk)
and writes manifests that are only partial (DFD, built from a directory listing) to a
separate directory. Its shards are ordinary shards: the full run skips them.

Download locations are never stored in this repository. The FF++ script URL and the
Celeb-DF archive's Drive file ID are read from environment variables, which the Colab
launcher fills from Colab Secrets.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import pandas as pd
from tqdm import tqdm

from dfdet.data import manifests as mf
from dfdet.data.ffpp_splits import SPLITS, fetch_ffpp_splits, load_ffpp_splits
from dfdet.preprocess import shards as sh
from dfdet.preprocess import sync
from dfdet.preprocess.detectors import FaceDetector
from dfdet.preprocess.pipeline import CropSettings, run_manifest

log = logging.getLogger(__name__)

FFPP_SCRIPT_URL_ENV = "DFDET_FFPP_SCRIPT_URL"
CELEBDF_FILE_ID_ENV = "DFDET_CELEBDF_FILE_ID"
CELEBDF_LIST = "List_of_testing_videos.txt"
STEPS_DIR = "_steps"
GB = 1024**3


class SetupError(RuntimeError):
    """Something the user has to fix before the run can continue (secrets, disk, data)."""


# --------------------------------------------------------------------------- steps


@dataclass(frozen=True)
class Step:
    name: str
    sources: tuple[str, ...]  # FF++ script dataset names, or "celebdf"
    manifests: tuple[str, ...]  # manifests whose rows this step crops
    methods: tuple[str, ...] | None  # keep rows of these methods only (None = all)
    root_key: str  # raw root this step fetches into
    raw_dirs: tuple[str, ...]  # relative to that root; deleted after a full step
    smoke_fetch_all: bool = False  # smoke mode cannot fetch a subset (see FaceShifter)


def default_steps(compression: str = "c23") -> list[Step]:
    """Protocol order: FF++ reals, the four training methods, FaceShifter, DFD, Celeb-DF."""
    c = compression
    ffpp = tuple(mf.manifest_name(mf.FFPP, s, c) for s in SPLITS)
    steps = [
        Step("ffpp_original", ("original",), ffpp, ("original",), "ffpp",
             (f"original_sequences/youtube/{c}",)),
    ]  # fmt: skip
    for m in mf.FFPP_CLASSIC_METHODS:
        steps.append(
            Step(f"ffpp_{m}", (m,), ffpp, (m,), "ffpp", (f"manipulated_sequences/{m}/{c}",))
        )
    fs = mf.FFPP_HELDOUT_METHOD
    steps += [
        # Only test-split FaceShifter videos are in a manifest, and the FF++ script can only
        # fetch "the first n" files, which are not test videos: smoke fetches all of them.
        Step(f"ffpp_{fs}", (fs,), (mf.manifest_name(mf.FFPP_FACESHIFTER, "test", c),), (fs,),
             "ffpp", (f"manipulated_sequences/{fs}/{c}",), smoke_fetch_all=True),
        Step("dfd", ("DeepFakeDetection_original", "DeepFakeDetection"),
             (mf.manifest_name(mf.DFD, "test", c),), None, "ffpp",
             (mf.dfd_real_dir(c).rsplit("/", 1)[0], mf.dfd_fake_dir(c).rsplit("/", 1)[0])),
        Step("celebdf_v2", ("celebdf",), (mf.manifest_name(mf.CELEBDF, "test"),), None,
             "celebdf_v2", ("",)),
    ]  # fmt: skip
    return steps


# --------------------------------------------------------------------------- fetching


class Fetcher(Protocol):
    def fetch(self, step: Step, n: int | None) -> None:
        """Put the step's raw videos under its root (``n``: at most n per source)."""
        ...


def require_env(name: str, what: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SetupError(
            f"{what} is not set (environment variable {name}). In Colab, add it as a "
            f"Colab Secret and run the 'Secrets' cell of the notebook again."
        )
    return value


def extract_celebdf_test(archive: str | Path, dest: str | Path) -> int:
    """Extract only the official test videos (+ the list) from the Celeb-DF v2 zip.

    Works whatever folder prefix the archive uses. Already-extracted files of the right size
    are kept. Returns the number of test videos.
    """
    archive, dest = Path(archive), Path(dest)
    with zipfile.ZipFile(archive) as z:
        infos = {i.filename: i for i in z.infolist() if not i.is_dir()}
        lists = [n for n in infos if n.rsplit("/", 1)[-1] == CELEBDF_LIST]
        if len(lists) != 1:
            raise SetupError(f"{archive}: expected one {CELEBDF_LIST}, found {lists}")
        prefix = lists[0][: -len(CELEBDF_LIST)]
        dest.mkdir(parents=True, exist_ok=True)
        (dest / CELEBDF_LIST).write_bytes(z.read(lists[0]))
        entries = mf.parse_celebdf_list(dest / CELEBDF_LIST)
        missing = [rel for _, rel in entries if prefix + rel not in infos]
        if missing:
            raise SetupError(f"{len(missing)} listed test videos not in {archive}: {missing[:5]}")
        for _, rel in tqdm(entries, desc="extract Celeb-DF test", mininterval=5):
            pp = PurePosixPath(rel)
            if pp.is_absolute() or ".." in pp.parts:
                raise SetupError(f"unsafe path in {CELEBDF_LIST}: {rel!r}")
            info, target = infos[prefix + rel], dest / rel
            if target.is_file() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".partial")
            with z.open(info) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
            os.replace(tmp, target)
    return len(entries)


class ColabFetcher:
    """Fetch FF++ (official script) and Celeb-DF v2 (Drive archive) to the local disk.

    Args:
        script_path: where the FF++ script is saved (outside the repository).
        tos_accepted: the FF++ script asks for confirmation that you agreed to the
            FaceForensics terms of use; with this set, the confirmation is answered for you.
    """

    def __init__(
        self,
        roots: Mapping[str, str | Path],
        compression: str,
        script_path: str | Path,
        server: str,
        celebdf_archive: str | Path,
        tos_accepted: bool,
    ) -> None:
        self.roots = {k: Path(v) for k, v in roots.items()}
        self.compression = compression
        self.script_path = Path(script_path)
        self.server = server
        self.celebdf_archive = Path(celebdf_archive)
        self.tos_accepted = tos_accepted

    def fetch(self, step: Step, n: int | None) -> None:
        for source in step.sources:
            if source == "celebdf":
                self._fetch_celebdf()
            else:
                self._fetch_ffpp(source, n)

    def _ffpp_script(self) -> Path:
        if self.script_path.is_file():
            return self.script_path
        url = require_env(FFPP_SCRIPT_URL_ENV, "The FF++ download script URL")
        self.script_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.script_path.with_name(self.script_path.name + ".partial")
        try:
            urllib.request.urlretrieve(url, tmp)  # noqa: S310 - URL from the user's secret
        except OSError as e:
            raise SetupError(f"could not fetch the FF++ script from your secret URL: {e}") from e
        head = tmp.read_text(encoding="utf-8", errors="replace")[:2000]
        if "argparse" not in head and "import" not in head:
            raise SetupError("the FF++ script URL did not return a Python script")
        os.replace(tmp, self.script_path)
        return self.script_path

    def _fetch_ffpp(self, dataset: str, n: int | None) -> None:
        if not self.tos_accepted:
            raise SetupError(
                "The FF++ script requires confirming the FaceForensics terms of use. Set "
                "FFPP_TOS_ACCEPTED = True in the notebook once you have agreed to them."
            )
        cmd = [sys.executable, str(self._ffpp_script()), str(self.roots["ffpp"]), "-d", dataset,
               "-c", self.compression, "-t", "videos", "--server", self.server]  # fmt: skip
        if n is not None:
            cmd += ["-n", str(n)]
        print(f"fetching FF++ {dataset} ({'all' if n is None else n} videos) ...", flush=True)
        res = subprocess.run(cmd, input="\n" * 4, text=True, check=False)
        if res.returncode != 0:
            raise SetupError(f"FF++ script failed for {dataset} (exit {res.returncode})")

    def _fetch_celebdf(self) -> None:
        archive = self.celebdf_archive
        if not archive.is_file():
            file_id = require_env(CELEBDF_FILE_ID_ENV, "The Celeb-DF v2 Drive file ID")
            try:
                import gdown
            except ImportError as e:  # pragma: no cover - Colab ships gdown
                raise SetupError("gdown is needed for Celeb-DF: pip install gdown") from e
            archive.parent.mkdir(parents=True, exist_ok=True)
            tmp = archive.with_name(archive.name + ".partial")
            print("fetching the Celeb-DF v2 archive (about 10 GB) ...", flush=True)
            out = gdown.download(id=file_id, output=str(tmp), quiet=False, resume=True)
            if not out or not zipfile.is_zipfile(tmp):
                raise SetupError(
                    "Celeb-DF archive could not be fetched or is not a zip. Check the file "
                    "ID secret; Drive also refuses files that hit their download quota."
                )
            os.replace(tmp, archive)
        n = extract_celebdf_test(archive, self.roots["celebdf_v2"])
        print(f"extracted {n} Celeb-DF v2 test videos", flush=True)


# --------------------------------------------------------------------------- runner


def free_gb(path: str | Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / GB


@dataclass
class StagedRunner:
    roots: Mapping[str, str | Path]
    dataset_root: Mapping[str, str]
    work_root: Path
    store_root: Path
    manifests_root: Path
    smoke_manifests_root: Path
    state_dir: Path
    detector: FaceDetector
    settings: CropSettings
    settings_id: str
    fetcher: Fetcher
    compression: str = "c23"
    sync_batch: int = 10
    min_free_gb: float = 20.0
    celebdf_list: Path | None = None
    expected_celebdf: int | None = mf.CELEBDF_EXPECTED_TEST_VIDEOS
    build_ffpp: Callable[[], dict[str, pd.DataFrame]] | None = None
    delete_archives: Sequence[Path] = ()

    def __post_init__(self) -> None:
        for name in ("work_root", "store_root", "manifests_root", "smoke_manifests_root",
                     "state_dir"):  # fmt: skip
            setattr(self, name, Path(getattr(self, name)))
        self.ledger_file = sync.ledger_path(self.store_root, self.settings_id)

    # ---- markers

    def step_marker(self, step: Step) -> Path:
        return self.store_root / STEPS_DIR / self.settings_id / f"{step.name}.json"

    def _fetched_marker(self, step: Step, mode: str) -> Path:
        return self.state_dir / f"{step.name}.{mode}.fetched"

    # ---- manifests

    def ensure_ffpp_manifests(self) -> None:
        names = {n for s in default_steps(self.compression) for n in s.manifests}
        ffpp_names = [n for n in names if n.startswith(mf.FFPP + "_")]  # incl. FaceShifter
        if all((self.manifests_root / f"{n}.csv").is_file() for n in ffpp_names):
            return
        if self.build_ffpp is None:
            raise SetupError("FF++ manifests missing and no builder configured")
        for name, df in self.build_ffpp().items():
            mf.write_manifest(df, name, self.manifests_root)
            print(f"wrote manifest {name} ({len(df)} videos)")
        mf.check_leakage(mf.load_manifests(self.manifests_root))

    def _build_test_manifest(self, step: Step, mode: str) -> None:
        """DFD and Celeb-DF manifests are built from the fetched data."""
        if step.name == "dfd":
            df, extra = mf.build_dfd_manifest(self.roots["ffpp"], self.compression)
            out = self.smoke_manifests_root if mode == "smoke" else self.manifests_root
        elif step.name == "celebdf_v2":
            df, extra = mf.build_celebdf_manifest(
                self.roots["celebdf_v2"], self.celebdf_list, self.expected_celebdf
            )
            out = self.manifests_root  # always complete: every test video is extracted
            print(
                f"\n*** Celeb-DF v2 list label convention detected: "
                f"{extra['list_label_convention']} ***\n"
            )
        else:
            return
        name = step.manifests[0]
        mf.write_manifest(df, name, out, extra)
        print(mf.format_summary(name, df, extra))
        if out == self.manifests_root:
            mf.check_leakage(mf.load_manifests(self.manifests_root))
            print(f"leakage checks passed across the manifests in {out}")

    def _load_manifest(self, name: str, mode: str) -> pd.DataFrame:
        for root in ([self.smoke_manifests_root] if mode == "smoke" else []) + [
            self.manifests_root
        ]:
            if (root / f"{name}.csv").is_file():
                return mf.read_manifest(root / f"{name}.csv")
        raise SetupError(f"manifest {name} not found in {self.manifests_root}")

    def step_rows(self, step: Step, mode: str) -> pd.DataFrame:
        df = pd.concat([self._load_manifest(n, mode) for n in step.manifests], ignore_index=True)
        if step.methods is not None:
            df = df[df["method"].isin(step.methods)]
        df = df.assign(shard_key=[
            sh.shard_key(self.dataset_root[d], r) for d, r in zip(df["dataset"], df["rel_path"],
                                                                  strict=True)
        ])  # fmt: skip
        return df.drop_duplicates("shard_key").reset_index(drop=True)

    # ---- the step

    def run_step(self, step: Step, mode: str, n: int | None = None) -> pd.DataFrame:
        """Run one step; returns the manifest rows it covered (for QA)."""
        if mode not in ("smoke", "full"):
            raise ValueError(f"mode must be smoke or full, got {mode}")
        if mode == "smoke" and not n:
            raise ValueError("smoke mode needs n > 0")
        print(f"\n===== {step.name} ({mode}) =====", flush=True)
        marker = self.step_marker(step)
        if mode == "full" and marker.is_file():
            print(f"already complete ({marker.name}); skipping")
            return self.step_rows(step, mode)

        fetched = self._fetched_marker(step, mode)
        if not fetched.is_file():
            free = free_gb(self.roots[step.root_key])
            if free < self.min_free_gb:
                raise SetupError(
                    f"only {free:.1f} GB free on the raw disk, need {self.min_free_gb} GB "
                    f"before fetching {step.name}"
                )
            fetch_n = None if (mode == "full" or step.smoke_fetch_all) else n
            self.fetcher.fetch(step, fetch_n)
            self._build_test_manifest(step, mode)
            fetched.parent.mkdir(parents=True, exist_ok=True)
            fetched.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        else:
            print("raw videos already fetched in this VM")

        rows = self.step_rows(step, mode)
        root = Path(self.roots[step.root_key])
        present = pd.Series([(root / p).is_file() for p in rows["rel_path"]], index=rows.index)
        if mode == "smoke":
            rows = rows[present].head(n).reset_index(drop=True)
            if rows.empty:
                raise SetupError(f"{step.name}: none of the manifest videos were fetched")
        elif not present.all():
            fetched.unlink(missing_ok=True)  # fetch again on rerun
            missing = rows.loc[~present, "rel_path"].tolist()
            raise SetupError(
                f"{step.name}: {len(missing)} of {len(rows)} manifest videos missing under "
                f"{root}, e.g. {missing[:3]}. Rerun the cell to fetch again."
            )

        counts = self._crop_and_sync(rows, step.name)
        if mode == "full":
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"videos": len(rows), **counts}, indent=2), "utf-8")
            for rel in step.raw_dirs:
                shutil.rmtree(root / rel if rel else root, ignore_errors=True)
            for archive in self.delete_archives if step.name == "celebdf_v2" else ():
                Path(archive).unlink(missing_ok=True)
            fetched.unlink(missing_ok=True)
            print(f"deleted raw videos of {step.name}")
        print(f"free disk: {free_gb(root):.1f} GB", flush=True)
        return rows

    def _crop_and_sync(self, rows: pd.DataFrame, name: str) -> dict[str, Any]:
        done = sync.read_ledger(self.ledger_file)
        todo = rows[~rows["shard_key"].isin(done.keys())]
        print(f"{len(rows)} videos: {len(rows) - len(todo)} already on Drive, {len(todo)} to do")
        totals: Counter = Counter()
        tracked = fallbacks = 0
        bar = tqdm(total=len(todo), desc=f"crop {name}", mininterval=5)
        for start in range(0, len(todo), self.sync_batch):
            chunk = todo.iloc[start : start + self.sync_batch]
            run_manifest(
                chunk.drop(columns="shard_key"), self.roots, self.dataset_root, self.work_root,
                self.detector, self.settings, self.settings_id, done=done, progress=False,
            )  # fmt: skip
            keys = chunk["shard_key"].tolist()
            for key in keys:
                meta = sh.read_meta(self.work_root / key)
                totals[meta["status"]] += 1
                tracked += meta.get("n_tracked", 0)
                fallbacks += meta.get("n_track_fallback", 0)
            done.update(sync.sync_shards(keys, self.work_root, self.store_root, self.ledger_file))
            bar.update(len(keys))
        bar.close()
        rate = fallbacks / tracked if tracked else 0.0
        print(
            f"{name}: statuses {dict(totals)} | track fallback {fallbacks}/{tracked} "
            f"tracked frames ({100 * rate:.2f}%)"
        )
        return {"statuses": dict(totals), "n_tracked": tracked, "n_track_fallback": fallbacks}


def select_steps(steps: Sequence[Step], names: Sequence[str] | None) -> list[Step]:
    if not names:
        return list(steps)
    by_name = {s.name: s for s in steps}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise SetupError(f"unknown steps {unknown}; choose from {list(by_name)}")
    return [s for s in steps if s.name in set(names)]  # keep protocol order


def build_ffpp_from_splits(splits_dir: str | Path, compression: str, expected: Mapping):
    """Closure-friendly FF++ manifest builder (fetches the official split JSONs if needed)."""

    def _build() -> dict[str, pd.DataFrame]:
        fetch_ffpp_splits(splits_dir)
        return mf.build_ffpp_manifests(load_ffpp_splits(splits_dir), compression, dict(expected))

    return _build
