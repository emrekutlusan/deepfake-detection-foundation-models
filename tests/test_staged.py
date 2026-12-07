"""Staged (Colab) preprocessing on synthetic data: fetch -> crop -> Drive sync -> cleanup.

The fetcher is faked (it copies a synthetic video into the layouts the FF++ script and the
Celeb-DF archive produce), so the real runner, ledger, resumption and QA are exercised
end to end on CPU with no network and no licensed data.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("cv2")

import synthetic_data as syn  # noqa: E402
from dfdet.config import default_configs_root  # noqa: E402
from dfdet.data import manifests as mf  # noqa: E402
from dfdet.preprocess import shards as sh  # noqa: E402
from dfdet.preprocess import staged, sync  # noqa: E402
from synthetic_media import BlobFaceDetector, write_video  # noqa: E402

BIG = (160, 120, 40)
C = "c23"
# FF++ script dataset name -> the files it would fetch (relative to the FF++ root), in order.
FFPP_FILES: dict[str, list[str]] = {}
for _t, _s in [p for pairs in syn.FFPP_SPLITS.values() for p in pairs]:
    FFPP_FILES.setdefault("original", []).extend(mf.ffpp_real_path(v, C) for v in (_t, _s))
    for _m in (*mf.FFPP_CLASSIC_METHODS, mf.FFPP_HELDOUT_METHOD):
        FFPP_FILES.setdefault(_m, []).extend(
            mf.ffpp_fake_path(_m, a, b, C) for a, b in ((_t, _s), (_s, _t))
        )
FFPP_FILES["DeepFakeDetection_original"] = [f"{mf.dfd_real_dir(C)}/{n}" for n in syn.DFD_REAL]
FFPP_FILES["DeepFakeDetection"] = [f"{mf.dfd_fake_dir(C)}/{n}" for n in syn.DFD_FAKE]


class FakeFetcher:
    """Behaves like the FF++ script (all files of a dataset, or the first n) and the
    Celeb-DF zip (whole archive, then only the test videos are extracted)."""

    def __init__(self, video: Path, roots: dict[str, Path], archive: Path) -> None:
        self.video, self.roots, self.archive = video, roots, archive
        self.calls: list[tuple[str, int | None]] = []

    def fetch(self, step, n):
        for source in step.sources:
            self.calls.append((source, n))
            if source == "celebdf":
                if not self.archive.exists():
                    self._make_archive()
                staged.extract_celebdf_test(self.archive, self.roots["celebdf_v2"])
                continue
            for rel in FFPP_FILES[source][: n if n else None]:
                dst = self.roots["ffpp"] / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.video, dst)

    def _make_archive(self):
        self.archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.archive, "w") as z:
            lines = [f"{1 - label} {rel}" for label, rel in syn.CELEBDF_TEST]  # 1 = real
            z.writestr("Celeb-DF-v2/List_of_testing_videos.txt", "\n".join(lines) + "\n")
            for _, rel in syn.CELEBDF_TEST:
                z.write(self.video, f"Celeb-DF-v2/{rel}")
            z.write(self.video, "Celeb-DF-v2/Celeb-real/id9_0009.mp4")  # not a test video


class FailingDetector(BlobFaceDetector):
    """Simulates a disconnect: raises after a fixed number of detector calls."""

    def __init__(self, fail_after: int) -> None:
        super().__init__()
        self.fail_after = fail_after

    def detect(self, image_bgr):
        if self.calls >= self.fail_after:
            raise KeyboardInterrupt("simulated disconnect")
        return super().detect(image_bgr)


@pytest.fixture
def env(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    paths = {
        "DFDET_RAW_ROOT": raw,
        "DFDET_CACHE_ROOT": tmp_path / "drive" / "cache",
        "DFDET_CROPS_STORE": tmp_path / "drive" / "crops",
        "DFDET_CROPS_WORK": tmp_path / "work",
        "DFDET_OUTPUT_ROOT": tmp_path / "drive" / "outputs",
    }
    for k, v in paths.items():
        monkeypatch.setenv(k, str(v))
    syn.write_ffpp_splits(paths["DFDET_CACHE_ROOT"] / "ffpp_splits")
    monkeypatch.syspath_prepend(str(default_configs_root().parent / "scripts"))
    video = write_video(tmp_path / "src" / "face.mp4", 20, lambda i: [BIG])
    roots = {"ffpp": raw / "FaceForensics++", "celebdf_v2": raw / "Celeb-DF-v2"}
    fetcher = FakeFetcher(video, roots, raw / "Celeb-DF-v2.zip")
    return {"paths": paths, "roots": roots, "fetcher": fetcher, "tmp": tmp_path}


OVERRIDES = [
    "--paths", "local",
    "runtime.device=cpu",
    "preprocess.frames_per_video=6",
    "preprocess.min_valid_frames=3",
    "preprocess.min_face_px=10",
    "staged.sync_batch=3",
    "staged.min_free_gb=0",
    "data.ffpp.expected_videos.train=6",
    "data.ffpp.expected_videos.val=2",
    "data.ffpp.expected_videos.test=2",
    f"data.celebdf_v2.expected_test_videos={len(syn.CELEBDF_TEST)}",
]  # fmt: skip


def _cli():
    import preprocess_staged as cli

    return cli


def _ledger(env) -> dict[str, int]:
    files = list((env["paths"]["DFDET_CROPS_STORE"] / sync.LEDGER_DIR).glob("*.tsv"))
    assert len(files) == 1
    return sync.read_ledger(files[0])


def _expected_keys() -> set[str]:
    test_fakes = {f"{a}_{b}" for t, s in syn.FFPP_SPLITS["test"] for a, b in ((t, s), (s, t))}
    keys = set()
    for name, files in FFPP_FILES.items():
        for rel in files:
            if name == mf.FFPP_HELDOUT_METHOD and Path(rel).stem not in test_fakes:
                continue  # FaceShifter train/val videos are never cropped
            keys.add(sh.shard_key("ffpp", rel))
    keys |= {sh.shard_key("celebdf_v2", rel) for _, rel in syn.CELEBDF_TEST}
    return keys


def test_full_run_crops_syncs_cleans_up_and_resumes(env, capsys):
    cli, fetcher = _cli(), env["fetcher"]
    det = BlobFaceDetector()
    assert cli.main(["full", *OVERRIDES], detector=det, fetcher=fetcher) == 0
    out = capsys.readouterr().out
    assert "list label convention detected: 1=real" in out

    store = env["paths"]["DFDET_CROPS_STORE"]
    ledger = _ledger(env)
    assert set(ledger) == _expected_keys()
    for key, size in ledger.items():
        assert (store / key).stat().st_size == size
        assert sh.read_meta(store / key)["status"] == sh.STATUS_OK
    # Every step complete, raw videos and the archive deleted, manifests written.
    steps = staged.default_steps(C)
    assert all((store / staged.STEPS_DIR).rglob(f"{s.name}.json") for s in steps)
    assert not list(env["roots"]["ffpp"].rglob("*.mp4"))
    assert not env["roots"]["celebdf_v2"].exists()
    assert not fetcher.archive.exists()
    manifests = env["paths"]["DFDET_OUTPUT_ROOT"] / "manifests"
    assert {p.stem for p in manifests.glob("*.csv")} >= {"dfd_c23_test", "celebdf_v2_test"}

    # Rerun: nothing fetched, nothing detected.
    calls, n_fetch = det.calls, len(fetcher.calls)
    assert cli.main(["full", *OVERRIDES], detector=det, fetcher=fetcher) == 0
    assert det.calls == calls and len(fetcher.calls) == n_fetch


def test_interrupted_run_costs_at_most_one_batch(env):
    cli, fetcher = _cli(), env["fetcher"]
    args = ["full", "--steps", "ffpp_original", *OVERRIDES]
    frames = 6
    with pytest.raises(KeyboardInterrupt):  # dies during the 3rd video of the 2nd batch
        cli.main(args, detector=FailingDetector(fail_after=5 * frames + 2), fetcher=fetcher)
    assert len(_ledger(env)) == 3  # first batch of 3 synced; the 2nd batch never was

    # Simulate a VM reset: the local work dir and the raw videos are gone.
    shutil.rmtree(env["paths"]["DFDET_CROPS_WORK"])
    shutil.rmtree(env["paths"]["DFDET_RAW_ROOT"])
    det = BlobFaceDetector()
    assert cli.main(args, detector=det, fetcher=fetcher) == 0
    n_original = len(FFPP_FILES["original"])
    assert det.calls == (n_original - 3) * frames  # only the unsynced videos were redone
    assert len(_ledger(env)) == n_original


def test_torn_or_unlisted_copies_are_not_trusted(env):
    cli, fetcher = _cli(), env["fetcher"]
    args = ["full", "--steps", "ffpp_original", *OVERRIDES]
    assert cli.main(args, detector=BlobFaceDetector(), fetcher=fetcher) == 0
    store = env["paths"]["DFDET_CROPS_STORE"]
    ledger_file = next((store / sync.LEDGER_DIR).glob("*.tsv"))
    lines = ledger_file.read_text(encoding="utf-8").splitlines(keepends=True)
    # Drop two entries and leave a torn final write: those two videos must be redone.
    torn = "".join(lines[:-2]) + lines[-2][:10]
    ledger_file.write_bytes(torn.encode("utf-8"))
    assert len(sync.read_ledger(ledger_file)) == len(lines) - 2
    for marker in (store / staged.STEPS_DIR).rglob("*.json"):
        marker.unlink()
    shutil.rmtree(env["paths"]["DFDET_CROPS_WORK"])
    det = BlobFaceDetector()
    assert cli.main(args, detector=det, fetcher=fetcher) == 0
    assert det.calls == 2 * 6
    assert len(sync.read_ledger(ledger_file)) == len(lines)


def test_smoke_run_crops_n_per_step_and_writes_qa(env):
    cli, fetcher = _cli(), env["fetcher"]
    assert cli.main(["smoke", "--n", "2", *OVERRIDES], detector=BlobFaceDetector(),
                    fetcher=fetcher) == 0  # fmt: skip
    ledger = _ledger(env)
    assert len(ledger) == 2 * len(staged.default_steps(C))
    # The FF++ script fetched only n files per source, except FaceShifter (needs test videos).
    assert ("original", 2) in fetcher.calls and ("FaceShifter", None) in fetcher.calls
    # DFD's partial manifest goes to the smoke directory, never to the real one.
    out = env["paths"]["DFDET_OUTPUT_ROOT"]
    assert (out / "smoke" / "manifests" / "dfd_c23_test.csv").is_file()
    assert not (out / "manifests" / "dfd_c23_test.csv").exists()
    qa_dir = out / "qa" / "preprocess_smoke"
    assert (qa_dir / "report.md").is_file()
    assert len(list((qa_dir / "contact_sheets").glob("*.png"))) >= 8
    # No step is marked complete and raw videos are kept for the full run.
    assert not list((env["paths"]["DFDET_CROPS_STORE"] / staged.STEPS_DIR).rglob("*.json"))
    assert list(env["roots"]["ffpp"].rglob("*.mp4"))

    # The full run reuses the smoke shards.
    det = BlobFaceDetector()
    assert cli.main(["full", "--steps", "ffpp_original", *OVERRIDES], detector=det,
                    fetcher=fetcher) == 0  # fmt: skip
    assert det.calls == (len(FFPP_FILES["original"]) - 2) * 6


def test_missing_videos_in_full_mode_fail_clearly(env, capsys):
    cli = _cli()

    class Partial(FakeFetcher):
        def fetch(self, step, n):
            super().fetch(step, n)
            next(self.roots["ffpp"].rglob("*.mp4")).unlink()

    f = env["fetcher"]
    fetcher = Partial(f.video, f.roots, f.archive)
    args = ["full", "--steps", "ffpp_original", *OVERRIDES]
    assert cli.main(args, detector=BlobFaceDetector(), fetcher=fetcher) == 2
    assert "manifest videos missing" in capsys.readouterr().err


def test_store_with_other_settings_is_refused(env):
    cli = _cli()
    args = ["full", "--steps", "ffpp_original", *OVERRIDES]
    assert cli.main(args, detector=BlobFaceDetector(), fetcher=env["fetcher"]) == 0
    with pytest.raises(Exception, match="other settings"):
        cli.main([*args, "preprocess.crop.margin=1.5"], detector=BlobFaceDetector(),
                 fetcher=env["fetcher"])  # fmt: skip


def test_missing_secret_fails_clearly(monkeypatch, tmp_path):
    monkeypatch.delenv(staged.FFPP_SCRIPT_URL_ENV, raising=False)
    fetcher = staged.ColabFetcher({"ffpp": tmp_path}, C, tmp_path / "tools" / "s.py", "EU2",
                                  tmp_path / "c.zip", tos_accepted=True)  # fmt: skip
    with pytest.raises(staged.SetupError, match="Colab Secret"):
        fetcher.fetch(staged.default_steps(C)[0], 1)
    not_agreed = staged.ColabFetcher({"ffpp": tmp_path}, C, tmp_path / "s.py", "EU2",
                                     tmp_path / "c.zip", tos_accepted=False)  # fmt: skip
    with pytest.raises(staged.SetupError, match="terms of use"):
        not_agreed.fetch(staged.default_steps(C)[0], 1)


def test_celebdf_extraction_is_selective_and_safe(tmp_path):
    archive = tmp_path / "c.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("x/List_of_testing_videos.txt", "1 Celeb-real/a.mp4\n0 Celeb-synthesis/b.mp4\n")
        z.writestr("x/Celeb-real/a.mp4", b"aa")
        z.writestr("x/Celeb-synthesis/b.mp4", b"bbb")
        z.writestr("x/Celeb-synthesis/not_test.mp4", b"c")
    dest = tmp_path / "out"
    assert staged.extract_celebdf_test(archive, dest) == 2
    assert (dest / "Celeb-synthesis" / "b.mp4").read_bytes() == b"bbb"
    assert not (dest / "Celeb-synthesis" / "not_test.mp4").exists()

    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("List_of_testing_videos.txt", "1 ../escape.mp4\n")
        z.writestr("../escape.mp4", b"x")
    with pytest.raises(staged.SetupError, match="unsafe"):
        staged.extract_celebdf_test(evil, tmp_path / "out2")
    assert not (tmp_path / "escape.mp4").exists()


def test_staged_config_resolves_on_colab():
    from dfdet.config import load_config

    cfg = load_config(default_configs_root() / "data" / "preprocess_staged.yaml",
                      paths_profile="colab")  # fmt: skip
    assert cfg.staged.ffpp.script_path.startswith("/content/")
    assert cfg.paths.crops_work.startswith("/content/")
    assert cfg.paths.crops_store.startswith("/content/drive/")
    assert [s.name for s in staged.default_steps(C)] == [
        "ffpp_original", "ffpp_Deepfakes", "ffpp_Face2Face", "ffpp_FaceSwap",
        "ffpp_NeuralTextures", "ffpp_FaceShifter", "dfd", "celebdf_v2",
    ]  # fmt: skip
