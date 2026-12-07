# Generalisable Face Deepfake Detection with Foundation Models

[![CI](https://github.com/emrekutlusan/deepfake-detection-foundation-models/actions/workflows/ci.yml/badge.svg)](https://github.com/emrekutlusan/deepfake-detection-foundation-models/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **Status:** work in progress, Phase 1 (research pipeline). No results yet. Every number in
> this README will come from the scripts in this repository, with seeds and configs.

## Research question

Does adapting a self-supervised foundation model (**DINOv2**) with parameter-efficient
fine-tuning generalise better to **unseen datasets and unseen manipulation methods** than a
standard CNN deepfake detector? And which adaptation strategy (frozen backbone, **LoRA**,
**BitFit**, full fine-tuning) is the most robust?

This applies the method from my MSc thesis to face deepfake detection. The thesis compared
DINOv2 adaptation strategies for cross-dataset generalisation in medical image segmentation.

## Protocol

| | |
|---|---|
| **Train** | FaceForensics++ c23 (official train split): Deepfakes, Face2Face, FaceSwap, NeuralTextures |
| **Model selection** | FF++ c23 official validation split only (LR, LoRA rank, early stopping, decision threshold) |
| **Test, in-domain** | FF++ c23 official test split |
| **Test, unseen method** | FaceShifter (FF++ test identities, never seen in training) |
| **Test, unseen datasets** | Google DeepFakeDetection (DFD), Celeb-DF v2 (official test list) |
| **Models** | DINOv2 ViT-S/14 + linear head: frozen / LoRA (r ∈ {4, 8, 16, 32}) / BitFit / full FT; Xception baseline (ImageNet-pretrained, full FT) |
| **Input** | Face crops at 224×224 for all models; video score = mean of frame scores |
| **Metrics** | Video-level AUC (primary), EER, accuracy at the val-chosen threshold, ECE |
| **Statistics** | 5 seeds (mean ± std); paired bootstrap / DeLong on video-level AUC with Holm correction; Wilcoxon across seeds reported as descriptive only |
| **Robustness** (Phase 1b) | JPEG quality, downscaling, blur applied to face crops; FF++ c40 |

Splits follow the official FF++ identity-disjoint splits. The pipeline checks
programmatically that no identity appears in more than one split.

## Roadmap

- **Phase 1a:** DINOv2 frozen / LoRA / BitFit vs. Xception, full cross-dataset evaluation, 5 seeds.
- **Phase 1b:** full fine-tuning, robustness sweeps, optional leave-one-method-out.
- **Phase 2:** FastAPI inference service, Docker, CI, Prometheus metrics, ONNX + INT8 CPU
  benchmarks (incl. ARM), deployment on Oracle Cloud (OCI) Always Free.
- **Phase 3:** a tool-using agent (detector API, metadata/EXIF, C2PA provenance, frequency
  analysis) that writes justified reports. The detector decides; the agent orchestrates and
  explains. It is evaluated against the detector alone.

## Repository layout

```
configs/      YAML configs (composed via `defaults`, paths from env vars)
src/dfdet/    library code (data, models, training, evaluation)
scripts/      command-line entry points for every pipeline stage
notebooks/    thin Google Colab launchers (clone → install → call scripts)
tests/        unit tests on synthetic data; no dataset needed
service/      Phase 2 inference service
```

## Setup

```bash
git clone https://github.com/emrekutlusan/deepfake-detection-foundation-models.git
cd deepfake-detection-foundation-models
pip install -e ".[dev]"                    # config tooling + tests
pip install -e ".[train,preprocess,dev]"   # full pipeline
pytest
```

All paths come from `configs/paths/{local,colab}.yaml` and can be overridden with
environment variables (`DFDET_RAW_ROOT`, `DFDET_CROPS_STORE`, `DFDET_CROPS_WORK`,
`DFDET_MANIFESTS_ROOT`, `DFDET_OUTPUT_ROOT`). To inspect a resolved config:

```bash
python scripts/show_config.py configs/base.yaml seed=3
```

## Data

**This repository contains no data, derived frames or face crops, download scripts, or
download links.** The datasets are licensed for non-commercial research only. Obtain them via
the official access forms:

- **FaceForensics++** (includes FaceShifter and Google's DeepFakeDetection): request access
  through the [FaceForensics++ repository](https://github.com/ondyari/FaceForensics).
- **Celeb-DF v2**: request access through the
  [Celeb-DF repository](https://github.com/yuezunli/celeb-deepfakeforensics).

Once access is granted, place the raw videos under `DFDET_RAW_ROOT`. Preprocessing extracts
face crops into `DFDET_CROPS_STORE`. Both locations are outside version control.

On Google Colab, [`notebooks/colab_preprocess.ipynb`](notebooks/colab_preprocess.ipynb) runs
the whole preprocessing one dataset/method at a time (fetch to the VM disk, crop, copy crops to
Drive, delete the raw videos). It reads the location of the FF++ download script and the
Celeb-DF archive's Drive file ID from your **Colab Secrets** (`FFPP_SCRIPT_URL`,
`CELEBDF_FILE_ID`), so no link ever enters the repository.

## Citations

If you use this code, please also cite the datasets and methods it builds on:

- **FaceForensics++:** A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, M. Nießner.
  *FaceForensics++: Learning to Detect Manipulated Facial Images.* ICCV 2019.
- **DeepFakeDetection (DFD):** N. Dufour, A. Gully. *Contributing Data to Deepfake Detection
  Research.* Google AI Blog, 2019.
- **FaceShifter:** L. Li, J. Bao, H. Yang, D. Chen, F. Wen. *FaceShifter: Towards High
  Fidelity and Occlusion Aware Face Swapping.* arXiv:1912.13457, 2019.
- **Celeb-DF:** Y. Li, X. Yang, P. Sun, H. Qi, S. Lyu. *Celeb-DF: A Large-scale Challenging
  Dataset for DeepFake Forensics.* CVPR 2020.
- **DINOv2:** M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.*
  TMLR 2024.
- **LoRA:** E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- **BitFit:** E. Ben Zaken, S. Ravfogel, Y. Goldberg. *BitFit: Simple Parameter-efficient
  Fine-tuning for Transformer-based Masked Language-models.* ACL 2022.
- **Xception:** F. Chollet. *Xception: Deep Learning with Depthwise Separable Convolutions.*
  CVPR 2017.
- **SCRFD (face detector):** J. Guo, J. Deng, A. Lattas, S. Zafeiriou. *Sample and Computation
  Redistribution for Efficient Face Detection.* ICLR 2022.
- **DeLong test:** E. R. DeLong, D. M. DeLong, D. L. Clarke-Pearson. *Comparing the Areas
  under Two or More Correlated Receiver Operating Characteristic Curves.* Biometrics, 1988.

## Licence

Code: [MIT](LICENSE). The MIT licence covers this code only. The datasets and pretrained
weights (DINOv2, insightface detector models) keep their own licences.

---

Developed with Claude Code as a coding assistant. Research design, experimental protocol and analysis are my own.
