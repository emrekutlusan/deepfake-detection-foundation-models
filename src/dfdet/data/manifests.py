"""Video manifests: one CSV per dataset/split, built from the official split definitions.

Schema (one row per video)::

    video_id     unique within a dataset, "<method>/<file stem>", e.g. "Deepfakes/071_054"
    dataset      ffpp | ffpp_faceshifter | dfd | celebdf_v2
    method       manipulation method, or the source folder for real videos
    label        0 = real, 1 = fake
    split        train | val | test
    identities   pipe-separated identity IDs ("" if unknown)
    rel_path     path relative to the dataset root (POSIX); roots come from config
    compression  c23 / c40 for FF++ and DFD, "na" for Celeb-DF

Manifest names are ``<dataset>_<compression>_<split>`` (Celeb-DF has no compression level:
``celebdf_v2_test``).

Identity note: FF++ IDs are YouTube *video* IDs, and the official splits are disjoint at
that level. The same real person may still appear in more than one source video. We inherit
this from the official protocol and cannot check it without face recognition.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

import pandas as pd

from dfdet.data.ffpp_splits import SPLITS, Pair

COLUMNS = [
    "video_id",
    "dataset",
    "method",
    "label",
    "split",
    "identities",
    "rel_path",
    "compression",
]
REAL, FAKE = 0, 1

FFPP = "ffpp"
FFPP_FACESHIFTER = "ffpp_faceshifter"
DFD = "dfd"
CELEBDF = "celebdf_v2"

FFPP_CLASSIC_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
FFPP_HELDOUT_METHOD = "FaceShifter"
# Official FF++ splits: 360 / 70 / 70 pairs -> videos per class (and per method) per split.
FFPP_EXPECTED_VIDEOS = {"train": 720, "val": 140, "test": 140}

TEST_ONLY_DATASETS = frozenset({FFPP_FACESHIFTER, DFD, CELEBDF})
# Datasets that share the FF++ YouTube identity namespace.
FFPP_IDENTITY_DATASETS = frozenset({FFPP, FFPP_FACESHIFTER})

CELEBDF_FOLDER_LABELS = {"Celeb-real": REAL, "YouTube-real": REAL, "Celeb-synthesis": FAKE}
CELEBDF_EXPECTED_TEST_VIDEOS = 518

_DFD_REAL = re.compile(r"^(?P<actor>\d{2})__(?P<scene>.+)$")
_DFD_FAKE = re.compile(
    r"^(?P<target>\d{2})_(?P<source>\d{2})__(?P<scene>.+?)__(?P<tag>[A-Za-z0-9]+)$"
)
_CELEB_REAL = re.compile(r"^(?P<id>id\d+)_\d+$")
_CELEB_FAKE = re.compile(r"^(?P<a>id\d+)_(?P<b>id\d+)_\d+$")


class ManifestError(ValueError):
    """Raised when a manifest violates the protocol (counts, labels, leakage, schema)."""


# --------------------------------------------------------------------------- helpers


def _row(video_id, dataset, method, label, split, identities, rel_path, compression) -> dict:
    return dict(
        video_id=video_id,
        dataset=dataset,
        method=method,
        label=int(label),
        split=split,
        identities="|".join(identities),
        rel_path=str(rel_path),
        compression=compression,
    )


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.astype({"label": "int64"}).astype({c: "string" for c in COLUMNS if c != "label"})


def manifest_name(dataset: str, split: str, compression: str | None = None) -> str:
    parts = [dataset] + ([compression] if compression and compression != "na" else []) + [split]
    return "_".join(parts)


def validate_schema(df: pd.DataFrame, name: str = "manifest") -> None:
    if list(df.columns) != COLUMNS:
        raise ManifestError(f"{name}: columns {list(df.columns)} != {COLUMNS}")
    if df.empty:
        raise ManifestError(f"{name}: empty")
    if not df["label"].isin([REAL, FAKE]).all():
        raise ManifestError(f"{name}: labels must be 0/1")
    if not df["split"].isin(SPLITS).all():
        raise ManifestError(f"{name}: unknown split values {set(df['split']) - set(SPLITS)}")
    dup = df["video_id"][df.duplicated(["dataset", "video_id"])]
    if len(dup):
        raise ManifestError(f"{name}: duplicate video_ids, e.g. {list(dup[:5])}")
    for p in df["rel_path"]:
        pp = PurePosixPath(p)
        if pp.is_absolute() or "\\" in p or ".." in pp.parts or re.match(r"^[A-Za-z]:", p):
            raise ManifestError(f"{name}: rel_path must be relative POSIX, got {p!r}")


# --------------------------------------------------------------------------- FF++


def ffpp_real_path(video: str, compression: str) -> str:
    return f"original_sequences/youtube/{compression}/videos/{video}.mp4"


def ffpp_fake_path(method: str, target: str, source: str, compression: str) -> str:
    return f"manipulated_sequences/{method}/{compression}/videos/{target}_{source}.mp4"


def _ffpp_rows(
    pairs: Iterable[Pair], split: str, methods: Iterable[str], dataset: str, compression: str
) -> list[dict]:
    methods = tuple(methods)
    rows = []
    for target, source in pairs:
        for vid in (target, source):
            rows.append(
                _row(f"original/{vid}", dataset, "original", REAL, split, [vid],
                     ffpp_real_path(vid, compression), compression)
            )  # fmt: skip
        for method in methods:
            # Each pair yields two fakes per method, one in each direction.
            for a, b in ((target, source), (source, target)):
                rows.append(
                    _row(f"{method}/{a}_{b}", dataset, method, FAKE, split, [a, b],
                         ffpp_fake_path(method, a, b, compression), compression)
                )  # fmt: skip
    return rows


def _assert_counts(df: pd.DataFrame, name: str, expected: int, methods: Iterable[str]) -> None:
    got = df.groupby("method").size().to_dict()
    want = {"original": expected, **dict.fromkeys(methods, expected)}
    if got != want:
        raise ManifestError(f"{name}: videos per method {got} != expected {want}")


def build_ffpp_manifests(
    splits: Mapping[str, list[Pair]],
    compression: str = "c23",
    expected_videos: Mapping[str, int] = FFPP_EXPECTED_VIDEOS,
) -> dict[str, pd.DataFrame]:
    """Build FF++ manifests from the split pairs alone (file names are deterministic).

    Returns ``ffpp_<c>_{train,val,test}`` with real + the 4 classic methods, and
    ``ffpp_faceshifter_<c>_test`` with the test-split reals + FaceShifter test fakes.
    FaceShifter train/val videos are never listed anywhere.
    """
    if set(splits) != set(SPLITS):
        raise ManifestError(f"FF++ splits must be exactly {SPLITS}, got {sorted(splits)}")

    out: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        n_videos = 2 * len(splits[split])
        if n_videos != expected_videos[split]:
            raise ManifestError(
                f"FF++ {split}: {len(splits[split])} pairs = {n_videos} videos per class, "
                f"expected {expected_videos[split]}"
            )
        name = manifest_name(FFPP, split, compression)
        df = _frame(_ffpp_rows(splits[split], split, FFPP_CLASSIC_METHODS, FFPP, compression))
        _assert_counts(df, name, expected_videos[split], FFPP_CLASSIC_METHODS)
        out[name] = df

    name = manifest_name(FFPP_FACESHIFTER, "test", compression)
    df = _frame(
        _ffpp_rows(splits["test"], "test", [FFPP_HELDOUT_METHOD], FFPP_FACESHIFTER, compression)
    )
    _assert_counts(df, name, expected_videos["test"], [FFPP_HELDOUT_METHOD])
    out[name] = df

    for n, d in out.items():
        validate_schema(d, n)
    check_leakage(out)
    return out


# --------------------------------------------------------------------------- DFD


def dfd_real_dir(compression: str) -> str:
    return f"original_sequences/actors/{compression}/videos"


def dfd_fake_dir(compression: str) -> str:
    return f"manipulated_sequences/DeepFakeDetection/{compression}/videos"


def _list_videos(root: Path, rel_dir: str) -> list[Path]:
    d = root / rel_dir
    if not d.is_dir():
        raise FileNotFoundError(f"Expected directory {d} (is the raw data present?)")
    files = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    if not files:
        raise ManifestError(f"No .mp4 files in {d}")
    return files


def build_dfd_manifest(root: str | Path, compression: str = "c23") -> tuple[pd.DataFrame, dict]:
    """Build the DFD test manifest from a directory listing (needs the raw data present).

    Actor IDs are parsed from file names (``01__scene.mp4``, ``01_02__scene__TAG.mp4``);
    files that don't match keep an empty identity and are counted in the returned stats.
    """
    root = Path(root)
    rows, unparsed = [], []
    for label, method, rel_dir in (
        (REAL, "original", dfd_real_dir(compression)),
        (FAKE, "DeepFakeDetection", dfd_fake_dir(compression)),
    ):
        pattern = _DFD_REAL if label == REAL else _DFD_FAKE
        for f in _list_videos(root, rel_dir):
            m = pattern.match(f.stem)
            if m is None:
                ids: list[str] = []
                unparsed.append(f.name)
            else:
                ids = [m["actor"]] if label == REAL else [m["target"], m["source"]]
            rows.append(
                _row(f"{method}/{f.stem}", DFD, method, label, "test", ids,
                     f"{rel_dir}/{f.name}", compression)
            )  # fmt: skip
    df = _frame(rows)
    validate_schema(df, manifest_name(DFD, "test", compression))
    stats = {"unparsed_identities": len(unparsed), "unparsed_examples": unparsed[:5]}
    return df, stats


# --------------------------------------------------------------------------- Celeb-DF v2


def parse_celebdf_list(list_file: str | Path) -> list[tuple[int, str]]:
    entries = []
    for i, line in enumerate(Path(list_file).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or parts[0] not in {"0", "1"}:
            raise ManifestError(f"{list_file}:{i}: expected '<0|1> <relative path>', got {line!r}")
        entries.append((int(parts[0]), parts[1].strip().replace("\\", "/")))
    return entries


def _celebdf_identities(folder: str, stem: str) -> list[str]:
    if folder == "Celeb-synthesis" and (m := _CELEB_FAKE.match(stem)):
        return [m["a"], m["b"]]
    if folder == "Celeb-real" and (m := _CELEB_REAL.match(stem)):
        return [m["id"]]
    return []  # YouTube-real (identity unknown) or unparseable name


def build_celebdf_manifest(
    root: str | Path,
    list_file: str | Path | None = None,
    expected_videos: int | None = CELEBDF_EXPECTED_TEST_VIDEOS,
    check_files: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Build the Celeb-DF v2 test manifest from the official test list.

    Labels come from the folder name (Celeb-real / YouTube-real = real, Celeb-synthesis =
    fake), not from the list file. The list's own label column is cross-checked. The
    builder infers its convention (``1 = fake`` or ``1 = real``) and fails if any single
    entry disagrees with it.
    """
    root = Path(root)
    list_file = Path(list_file) if list_file else root / "List_of_testing_videos.txt"
    if not list_file.is_file():
        raise FileNotFoundError(f"Celeb-DF test list not found: {list_file}")

    entries = parse_celebdf_list(list_file)
    if expected_videos is not None and len(entries) != expected_videos:
        raise ManifestError(f"Celeb-DF list has {len(entries)} entries, expected {expected_videos}")

    rows, list_labels, folder_labels = [], [], []
    for list_label, rel in entries:
        p = PurePosixPath(rel)
        folder = p.parts[0] if len(p.parts) > 1 else ""
        if folder not in CELEBDF_FOLDER_LABELS:
            raise ManifestError(f"Celeb-DF entry {rel!r}: unknown folder {folder!r}")
        label = CELEBDF_FOLDER_LABELS[folder]
        list_labels.append(list_label)
        folder_labels.append(label)
        rows.append(
            _row(f"{folder}/{p.stem}", CELEBDF, folder, label, "test",
                 _celebdf_identities(folder, p.stem), rel, "na")
        )  # fmt: skip

    agree = [a == b for a, b in zip(list_labels, folder_labels, strict=True)]
    if all(agree):
        convention = "1=fake"
    elif not any(agree):
        convention = "1=real"
    else:
        # The list's convention is whichever direction the majority follows; report the rest.
        majority_agree = sum(agree) >= len(agree) / 2
        bad = [
            f"{lbl} {r['rel_path']} (folder says {'fake' if r['label'] else 'real'})"
            for lbl, r, ok in zip(list_labels, rows, agree, strict=True)
            if ok != majority_agree
        ]
        raise ManifestError(
            f"Celeb-DF list labels are inconsistent with folder names for {len(bad)} of "
            f"{len(rows)} entries (no single label convention fits). First: {bad[:5]}"
        )

    df = _frame(rows)
    validate_schema(df, manifest_name(CELEBDF, "test"))
    if check_files and (missing := verify_files(df, root)):
        raise FileNotFoundError(f"{len(missing)} Celeb-DF test videos missing, e.g. {missing[:5]}")
    return df, {"list_label_convention": convention, "list_file": list_file.name}


# --------------------------------------------------------------------------- checks


def check_leakage(manifests: Mapping[str, pd.DataFrame]) -> None:
    """Fail if any protocol boundary is crossed across the given manifests.

    1. Test-only datasets (FaceShifter, DFD, Celeb-DF) appear only in the test split.
    2. FaceShifter videos never appear in train/val, under any dataset label.
    3. No FF++ identity (YouTube video ID) appears in more than one split.
    4. No (dataset, video_id) appears in more than one split.
    """
    if not manifests:
        return
    df = pd.concat(manifests.values(), ignore_index=True)
    trainval = df["split"] != "test"

    bad = df[trainval & df["dataset"].isin(TEST_ONLY_DATASETS)]
    if len(bad):
        raise ManifestError(
            f"Test-only datasets in train/val: {sorted(set(bad['dataset']))} ({len(bad)} rows)"
        )

    bad = df[trainval & (df["method"] == FFPP_HELDOUT_METHOD)]
    if len(bad):
        raise ManifestError(f"Held-out {FFPP_HELDOUT_METHOD} videos in train/val: {len(bad)} rows")

    ff = df[df["dataset"].isin(FFPP_IDENTITY_DATASETS)][["identities", "split"]]
    ids = ff.assign(identity=ff["identities"].str.split("|")).explode("identity")
    ids = ids[ids["identity"].fillna("") != ""]
    spread = ids.groupby("identity")["split"].nunique()
    leaked = spread[spread > 1]
    if len(leaked):
        raise ManifestError(
            f"{len(leaked)} FF++ identities appear in more than one split, "
            f"e.g. {list(leaked.index[:5])}"
        )

    spread = df.groupby(["dataset", "video_id"])["split"].nunique()
    leaked = spread[spread > 1]
    if len(leaked):
        raise ManifestError(f"{len(leaked)} videos appear in more than one split")


def verify_files(df: pd.DataFrame, root: str | Path) -> list[str]:
    """Return the rel_paths that do not exist under ``root``."""
    root = Path(root)
    return [p for p in df["rel_path"] if not (root / p).is_file()]


# --------------------------------------------------------------------------- reporting / io


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Video counts by split x label x method."""
    return (
        df.groupby(["split", "label", "method"], observed=True)
        .size()
        .rename("videos")
        .reset_index()
    )


def format_summary(name: str, df: pd.DataFrame, extra: Mapping | None = None) -> str:
    table = summarize(df)
    table["label"] = table["label"].map({REAL: "real", FAKE: "fake"})
    n_real, n_fake = int((df["label"] == REAL).sum()), int((df["label"] == FAKE).sum())
    lines = [
        f"== {name} ==",
        table.to_string(index=False),
        f"total: {len(df)} videos | real {n_real} | fake {n_fake} | "
        f"fake:real = {n_fake / max(n_real, 1):.2f}",
    ]
    lines += [f"{k}: {v}" for k, v in (extra or {}).items()]
    return "\n".join(lines)


def write_manifest(df: pd.DataFrame, name: str, out_dir: str | Path, extra=None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_schema(df, name)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False, lineterminator="\n")
    (out_dir / f"{name}.summary.txt").write_text(
        format_summary(name, df, extra) + "\n", encoding="utf-8"
    )
    return path


def read_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, dtype={c: "string" for c in COLUMNS if c != "label"}, keep_default_na=False
    )
    df = df.astype({"label": "int64"})
    validate_schema(df, Path(path).stem)
    return df


def load_manifests(out_dir: str | Path) -> dict[str, pd.DataFrame]:
    return {p.stem: read_manifest(p) for p in sorted(Path(out_dir).glob("*.csv"))}
