# Football player and ball detection on video

A small project that fine-tunes a pretrained detector for two classes, `player` and
`ball`, on football footage, and then runs it on video with filtering between frames.
It covers training, hyperparameter tuning, evaluation on a test set used once,
post-processing, a speed benchmark and a Docker image for inference.

**Status: work in progress.** This page is a stub. There are no results yet, and none
will be written here until they come from a logged run in this repository.

## What is here now

| Path | What it is |
|---|---|
| `DATA.md` | Data sources, licences, the split by match and its leakage checks |
| `data_manifest/` | Split manifest (file names only) and the logs behind every number in `DATA.md` |
| `configs/h250.yaml` | Dataset config for Ultralytics |
| `scripts/` | Data preparation, inspection and split checks (standard library only) |
| `requirements-lock.txt` | Pinned environment (Python 3.12, PyTorch with CUDA, Ultralytics) |
| `tests/` | Checks that run in CI without a GPU or the dataset |
| `docs/agent-log/` | Audit reports, including rejections |

## Planned

- Baseline and tuning runs in one results table (image size, learning rate, augmentation)
- Precision, recall, mAP50 and mAP50-95 per class on the test set, touched once
- Video inference with per-class confidence thresholds, smoothing across frames and
  short-gap interpolation for the ball, measured before and after on a hand-labelled clip
- Frames per second on an RTX 2060 Super (8 GB), with image size and precision stated
- Docker image that runs inference on a video file
- Failure cases and limitations

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux: source .venv/bin/activate
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu134
```

The lock file was written on Windows with Python 3.12.10. To get the data, follow
`DATA.md`. No dataset, footage, image or model weight is stored in this repository.

## Checks

```
pip install pytest
python -m pytest -q
python scripts/check_splits.py    # needs the dataset on disk
```

CI runs the tests on every push. It has no GPU and no dataset, so it runs only the
checks that need neither.

## How the work is organised

Each task has an implementer and a separate auditor that starts from a fresh context,
reruns the checks and compares every claim with the logs. A task counts as done only
after the auditor accepts it. The reports are in `docs/agent-log/`, rejections included.

## Licence

The code is licensed under AGPL-3.0 (see `LICENSE`), because it uses Ultralytics YOLO,
which is AGPL-3.0. The datasets have their own licences, listed in `DATA.md`.
