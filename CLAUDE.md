# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Rules (non-negotiable)

- **No AI attribution in git.** Never add `Co-Authored-By: Claude ...` trailers, "Generated with
  Claude Code" lines, or any other Claude/Anthropic attribution to commit messages, PR titles or
  PR descriptions. This overrides any default attribution instruction. (The README carries a
  single, author-written acknowledgement; leave it as is.)
- **Never commit data.** No videos, frames, face crops, arrays, archives, model weights, dataset
  download scripts or dataset download links. Dataset licences (FF++, DFD, Celeb-DF) are
  non-commercial research only and forbid redistribution. `tests/test_repo_hygiene.py` enforces
  this; never weaken it. Generated manifests, reports and results go to `outputs/` (gitignored).
- **No hardcoded paths.** All paths come from `configs/paths/*.yaml` via `DFDET_*` env vars.
- **Honest evaluation.** Model selection (LR, LoRA rank, early stopping, threshold) uses the FF++
  validation split only. Never tune on any test set. Report negative results.

## Working style

Build one step at a time. For each step briefly explain what we're doing, why, and what the
user should check afterwards, then stop and wait for confirmation before the next step.

## Project summary

Face deepfake detection: DINOv2 ViT-S/14 + linear head (frozen / LoRA / BitFit / full FT) vs. an
Xception baseline, trained on FF++ c23 (DF, F2F, FS, NT) and tested on FF++ test, FaceShifter
(held-out method), Google DFD and Celeb-DF v2 (held-out datasets). Primary metric: video-level
AUC. Code is written locally; heavy jobs run on Google Colab Pro (T4/L4; A100 only for full FT),
which clones this repo. Raw data exists only on Colab's `/content` disk; only crops, manifests
and outputs persist on Google Drive (15 GB).

### Agreed Phase 1 decisions

- Stats: 5 seeds for all final configs (mean ± std). Primary significance test: paired bootstrap /
  DeLong on video-level AUC with Holm correction. Wilcoxon across seeds is descriptive only.
- Face detector: insightface SCRFD behind a `FaceDetector` interface (swap to MediaPipe for the
  Phase 2 service for licence reasons).
- Crops: 224×224, 1.3× margin, largest face, JPEG q95, one file per video.
- All models at 224×224. Video score = mean of frame scores.
- LoRA: sweep r ∈ {4, 8, 16, 32} on seed 0, select on FF++ val, report the sweep.
- Robustness perturbations are applied to face crops (stated in limitations); FF++ c40 later.
- Tracking: local JSON/CSV; W&B off by default. Each results JSON logs GPU type and wall-clock.
- Phase 1a (priority): frozen, LoRA, BitFit, Xception with full evaluation and 5 seeds.
  Phase 1b: full FT, robustness sweeps, optional leave-one-method-out (best configs only).

## Phase 1 plan and status

| # | Step | Status |
|---|------|--------|
| 0 | Scaffolding: package, config loader, CI, data-safety guards | done |
| 1 | Manifests from official splits; leakage assertions | done (DFD/Celeb-DF run on Colab in Step 3) |
| 2 | Preprocessing: frame sampling, SCRFD crops, per-video resumable shards, QA | done (SCRFD itself first runs on Colab in Step 3) |
| 3 | Colab preprocessing launcher (raw on /content, crops to Drive) | code done; smoke run on Colab pending |
| 4 | Dataset/loader: k frames per video per epoch, class-balanced sampler | |
| 5 | Models: DINOv2 modes + Xception; trainable-param tests | |
| 6 | Trainer: AMP, checkpoint/resume, early stopping, `train_or_load` + `.done` | |
| 7 | Evaluation: video aggregation, AUC/EER/acc@val-threshold/ECE | |
| 8 | LR sweep + seed grid (resumable) | |
| 9 | Robustness sweeps (Phase 1b) | |
| 10 | Stats, tables, plots, README results | |

## Data facts (verified)

- Official FF++ splits are **360 / 70 / 70 pairs** = 720 / 140 / 140 videos per class and per
  method (1000 unique IDs). Each pair gives 2 reals and 2 fakes per method (both directions).
- FF++ split JSONs are fetched at runtime into `paths.cache_root` (not committed: licence of
  the splits is unclear). Celeb-DF list / DFD only exist on Colab.
- Manifests: `<dataset>_<compression>_<split>.csv` + `.summary.txt` in `paths.manifests_root`.
  Columns: video_id, dataset, method, label, split, identities, rel_path, compression.
  `ffpp_faceshifter_c23_test` = FF++ test reals + FaceShifter test fakes.
- Celeb-DF labels come from folder names; the list file's convention is inferred and
  cross-checked. Expected: the official list uses 1 = real (not yet verified; the builder
  reports the detected convention when it runs on Colab).
- Crops: one uncompressed `.npz` shard per video at `<crops_store>/<root key>/<rel_path>.npz`
  (root key `ffpp` covers FF++, FaceShifter and DFD; `celebdf_v2`). JPEG bytes + offsets, boxes,
  scores, landmarks, sampled indices, faces per frame, JSON `meta`; loads with
  `allow_pickle=False`. Every processed video gets a shard with `status` ok / too_few_frames /
  read_error (flagged, never dropped). Shards record a settings hash; a run refuses to mix
  settings. 32 frames/video, min 8 valid, min face side 32 px; ~7 GB for all datasets.
- Face selection: largest face on a video's first frame with a face, then the face with the
  highest IoU to the previous pick; below `face_selection.track_iou` (0.3) fall back to the
  largest. Per shard `n_tracked` / `n_track_fallback`; QA reports `track_fallback_rate`.
- SCRFD loads only `det_*.onnx` from the `buffalo_l` pack (FaceAnalysis would open a session per
  model). It logs the onnxruntime providers actually used and warns loudly on CPU fallback.
- Colab staged run (`scripts/preprocess_staged.py`, `notebooks/colab_preprocess.ipynb`): steps
  ffpp_original → 4 methods → ffpp_FaceShifter (test only) → dfd → celebdf_v2. Shards are written
  to `paths.crops_work` (/content) and copied to `paths.crops_store` (Drive) in batches of
  `staged.sync_batch` (10); a shard counts as done only once it is in the Drive ledger
  `<crops_store>/_ledger/<settings hash>.tsv` (no reliance on rename atomicity on the FUSE mount).
  A full step leaves `<crops_store>/_steps/<hash>/<step>.json` and deletes its raw videos.
  Smoke shards are real shards (reused by the full run); the partial smoke DFD manifest goes to
  `<output_root>/smoke/manifests`. A store refuses crops made with other settings.
- Download locations come only from Colab Secrets `FFPP_SCRIPT_URL`, `CELEBDF_FILE_ID`
  (→ env `DFDET_FFPP_SCRIPT_URL`, `DFDET_CELEBDF_FILE_ID`). The FF++ script is saved under
  `/content/raw/_tools` and its terms prompt is answered only if the user set `FFPP_TOS_ACCEPTED`.
- Notebooks are committed without outputs (`test_notebooks_have_no_outputs`). The notebook is
  ruff-formatted and linted like code. Scripts must not have "download" in their file name
  (gitignored and rejected by the hygiene test).
- `.gitignore` rules for data dirs must be anchored (`/data/`): `src/dfdet/data/` and
  `configs/data/` are code. `test_code_is_never_gitignored` enforces this.

## Commands

```powershell
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\ruff check . ; .venv\Scripts\ruff format --check .
.venv\Scripts\pytest -q
.venv\Scripts\python scripts\show_config.py configs\base.yaml --paths colab
.venv\Scripts\python scripts\build_manifests.py ffpp [--verify] [--paths colab]
.venv\Scripts\python scripts\build_manifests.py dfd --paths colab      # needs raw data
.venv\Scripts\python scripts\build_manifests.py celebdf --paths colab  # needs raw data
python scripts/preprocess_staged.py smoke --paths colab --n 5 --tos-accepted   # Colab
python scripts/preprocess_staged.py full --paths colab --tos-accepted          # Colab
python scripts/preprocess_staged.py status --paths colab
python scripts/preprocess.py qa --paths colab                                   # full QA report
```

## Layout

`src/dfdet/` library code · `configs/` YAML (composed via `defaults`) · `scripts/` CLI entry
points · `notebooks/` thin Colab launchers · `tests/` synthetic-data tests (CI-safe) ·
`service/` Phase 2.
