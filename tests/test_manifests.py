from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import synthetic_data as syn
from dfdet.data import manifests as mf
from dfdet.data.ffpp_splits import fetch_ffpp_splits, load_ffpp_splits

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_ffpp(splits=syn.FFPP_SPLITS):
    pairs = {k: [tuple(p) for p in v] for k, v in splits.items()}
    return mf.build_ffpp_manifests(pairs, "c23", syn.FFPP_EXPECTED)


# --------------------------------------------------------------------------- FF++


def test_ffpp_counts_per_split_and_method():
    built = build_ffpp()
    assert set(built) == {
        "ffpp_c23_train",
        "ffpp_c23_val",
        "ffpp_c23_test",
        "ffpp_faceshifter_c23_test",
    }
    for split, n in syn.FFPP_EXPECTED.items():
        counts = built[f"ffpp_c23_{split}"].groupby(["method", "label"]).size().to_dict()
        assert counts == {
            ("original", 0): n,
            **{(m, 1): n for m in mf.FFPP_CLASSIC_METHODS},
        }


def test_ffpp_rows_and_paths_are_deterministic():
    train = build_ffpp()["ffpp_c23_train"].set_index("video_id")
    real = train.loc["original/000"]
    assert real.rel_path == "original_sequences/youtube/c23/videos/000.mp4"
    assert (real.label, real.identities, real.split) == (0, "000", "train")
    # both directions of a pair are present
    fwd, bwd = train.loc["Deepfakes/000_001"], train.loc["Deepfakes/001_000"]
    assert fwd.rel_path == "manipulated_sequences/Deepfakes/c23/videos/000_001.mp4"
    assert (fwd.identities, bwd.identities) == ("000|001", "001|000")


def test_faceshifter_is_test_only_and_reuses_test_reals():
    built = build_ffpp()
    fsh = built["ffpp_faceshifter_c23_test"]
    assert set(fsh["split"]) == {"test"}
    assert set(fsh["method"]) == {"original", "FaceShifter"}
    assert set(fsh.loc[fsh.label == 0, "rel_path"]) == set(
        built["ffpp_c23_test"].query("label == 0")["rel_path"]
    )
    trainval = pd.concat([built["ffpp_c23_train"], built["ffpp_c23_val"]])
    assert not (trainval["method"] == "FaceShifter").any()


def test_ffpp_wrong_pair_count_fails():
    bad = {**syn.FFPP_SPLITS, "val": syn.FFPP_SPLITS["val"] * 2}
    with pytest.raises(mf.ManifestError, match="val"):
        build_ffpp(bad)


def test_ffpp_identity_leak_across_splits_fails():
    leaky = {**syn.FFPP_SPLITS, "test": [["000", "021"]]}  # 000 is also in train
    with pytest.raises(mf.ManifestError, match="identities appear in more than one split"):
        build_ffpp(leaky)


def test_verify_files_reports_missing(tmp_path):
    root = syn.make_ffpp_tree(tmp_path / "ffpp")
    built = build_ffpp()
    assert all(mf.verify_files(df, root) == [] for df in built.values())
    (root / mf.ffpp_fake_path("NeuralTextures", "020", "021", "c23")).unlink()
    assert mf.verify_files(built["ffpp_c23_test"], root) == [
        "manipulated_sequences/NeuralTextures/c23/videos/020_021.mp4"
    ]


# --------------------------------------------------------------------------- splits io


def test_split_json_validation(tmp_path):
    d = syn.write_ffpp_splits(tmp_path / "splits")
    assert load_ffpp_splits(d)["train"][0] == ("000", "001")
    (d / "val.json").write_text('[["010", "11"]]', encoding="utf-8")
    with pytest.raises(ValueError, match="3-digit"):
        load_ffpp_splits(d)


def test_fetch_splits_uses_cache_and_url_template(tmp_path):
    src = syn.write_ffpp_splits(tmp_path / "upstream")
    template = src.as_uri() + "/{split}.json"
    dst = fetch_ffpp_splits(tmp_path / "cache", url_template=template)
    assert load_ffpp_splits(dst) == load_ffpp_splits(src)
    # cached files are not re-fetched
    fetch_ffpp_splits(dst, url_template="file:///nonexistent/{split}.json")


# --------------------------------------------------------------------------- DFD


def test_dfd_manifest(tmp_path):
    root = syn.make_dfd_tree(tmp_path / "ffpp")
    df, stats = mf.build_dfd_manifest(root)
    assert set(df["split"]) == {"test"} and set(df["dataset"]) == {"dfd"}
    assert df.groupby("label").size().to_dict() == {0: 3, 1: 5}
    ids = df.set_index("video_id")["identities"]
    assert ids["original/01__kitchen_pan"] == "01"
    assert ids["DeepFakeDetection/03_01__podium_speech__IJKL9012"] == "03|01"
    assert ids["DeepFakeDetection/oddly_named_clip"] == ""
    assert stats["unparsed_identities"] == 1
    assert mf.verify_files(df, root) == []


def test_dfd_requires_data_present(tmp_path):
    with pytest.raises(FileNotFoundError):
        mf.build_dfd_manifest(tmp_path / "nothing")


# --------------------------------------------------------------------------- Celeb-DF


@pytest.mark.parametrize(("one_means_real", "convention"), [(True, "1=real"), (False, "1=fake")])
def test_celebdf_labels_from_folders_and_convention_detected(tmp_path, one_means_real, convention):
    root = syn.make_celebdf_tree(tmp_path / "celeb", one_means_real=one_means_real)
    df, stats = mf.build_celebdf_manifest(root, expected_videos=len(syn.CELEBDF_TEST))
    assert stats["list_label_convention"] == convention
    labels = df.set_index("rel_path")["label"].to_dict()
    assert labels == {rel: lbl for lbl, rel in syn.CELEBDF_TEST}  # folder-derived, either way
    ids = df.set_index("video_id")["identities"]
    assert ids["Celeb-synthesis/id0_id1_0001"] == "id0|id1"
    assert ids["Celeb-real/id1_0003"] == "id1"
    assert ids["YouTube-real/00017"] == ""


def test_celebdf_single_label_mismatch_fails_loudly(tmp_path):
    root = syn.make_celebdf_tree(tmp_path / "celeb", one_means_real=True)
    lst = root / "List_of_testing_videos.txt"
    lines = lst.read_text(encoding="utf-8").splitlines()
    lines[3] = "1 Celeb-synthesis/id0_id1_0001.mp4"  # a fake marked as real under "1=real"
    lst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(mf.ManifestError, match="inconsistent.*id0_id1_0001"):
        mf.build_celebdf_manifest(root, expected_videos=len(syn.CELEBDF_TEST))


def test_celebdf_unknown_folder_count_and_missing_file(tmp_path):
    root = syn.make_celebdf_tree(tmp_path / "celeb")
    with pytest.raises(mf.ManifestError, match="expected 518"):
        mf.build_celebdf_manifest(root)  # default expects the official 518

    (root / "Celeb-real" / "id0_0001.mp4").unlink()
    with pytest.raises(FileNotFoundError, match="1 Celeb-DF test videos missing"):
        mf.build_celebdf_manifest(root, expected_videos=len(syn.CELEBDF_TEST))

    bad = syn.make_celebdf_tree(tmp_path / "celeb2", entries=[(0, "Other-real/x.mp4")])
    with pytest.raises(mf.ManifestError, match="unknown folder"):
        mf.build_celebdf_manifest(bad, expected_videos=1)


# --------------------------------------------------------------------------- leakage


def _test_only_frame(dataset: str, split: str) -> pd.DataFrame:
    row = mf._row("x/1", dataset, "x", 1, split, [], "x/1.mp4", "c23")
    return mf._frame([row])


@pytest.mark.parametrize("dataset", sorted(mf.TEST_ONLY_DATASETS))
def test_test_only_datasets_never_in_train_or_val(dataset):
    with pytest.raises(mf.ManifestError, match="Test-only"):
        mf.check_leakage({"bad": _test_only_frame(dataset, "train")})
    mf.check_leakage({"ok": _test_only_frame(dataset, "test")})


def test_faceshifter_under_ffpp_label_in_train_fails():
    row = mf._row("FaceShifter/000_001", "ffpp", "FaceShifter", 1, "train", ["000", "001"],
                  "manipulated_sequences/FaceShifter/c23/videos/000_001.mp4", "c23")  # fmt: skip
    with pytest.raises(mf.ManifestError, match="Held-out FaceShifter"):
        mf.check_leakage({"bad": mf._frame([row])})


# --------------------------------------------------------------------------- io + report


def test_roundtrip_keeps_leading_zeros_and_empty_identities(tmp_path):
    built = build_ffpp()
    celeb, _ = mf.build_celebdf_manifest(
        syn.make_celebdf_tree(tmp_path / "celeb"), expected_videos=len(syn.CELEBDF_TEST)
    )
    built["celebdf_v2_test"] = celeb
    for name, df in built.items():
        mf.write_manifest(df, name, tmp_path / "out")
    loaded = mf.load_manifests(tmp_path / "out")
    for name, df in built.items():
        pd.testing.assert_frame_equal(loaded[name], df)
    summary = (tmp_path / "out" / "ffpp_c23_train.summary.txt").read_text(encoding="utf-8")
    assert "total: 30 videos | real 6 | fake 24" in summary


def test_rel_path_must_be_relative():
    row = mf._row("a/1", "ffpp", "original", 0, "train", ["000"], "/abs/x.mp4", "c23")
    with pytest.raises(mf.ManifestError, match="relative"):
        mf.validate_schema(mf._frame([row]))


# --------------------------------------------------------------------------- CLI end to end


def test_cli_builds_everything_and_checks_leakage_jointly(tmp_path):
    raw = tmp_path / "raw"
    syn.make_ffpp_tree(raw / "FaceForensics++")
    syn.make_dfd_tree(raw / "FaceForensics++")
    syn.make_celebdf_tree(raw / "Celeb-DF-v2")
    syn.write_ffpp_splits(tmp_path / "cache" / "ffpp_splits")
    env = {
        **os.environ,
        "DFDET_RAW_ROOT": str(raw),
        "DFDET_CACHE_ROOT": str(tmp_path / "cache"),
        "DFDET_OUTPUT_ROOT": str(tmp_path / "out"),
    }
    overrides = [
        "data.ffpp.fetch_splits=false",
        "data.ffpp.expected_videos.train=6",
        "data.ffpp.expected_videos.val=2",
        "data.ffpp.expected_videos.test=2",
        f"data.celebdf_v2.expected_test_videos={len(syn.CELEBDF_TEST)}",
    ]
    script = str(REPO_ROOT / "scripts" / "build_manifests.py")
    for args in (["ffpp", "--verify"], ["dfd"], ["celebdf"]):
        res = subprocess.run(
            [sys.executable, script, *args, *overrides], env=env, capture_output=True, text=True
        )
        assert res.returncode == 0, res.stderr
        assert "Leakage checks passed" in res.stdout
    names = {p.stem for p in (tmp_path / "out" / "manifests").glob("*.csv")}
    assert names == {
        "ffpp_c23_train",
        "ffpp_c23_val",
        "ffpp_c23_test",
        "ffpp_faceshifter_c23_test",
        "dfd_c23_test",
        "celebdf_v2_test",
    }
