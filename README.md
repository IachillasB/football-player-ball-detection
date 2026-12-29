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
| `scripts/` | Data preparation, inspection and split checks (standard library only), and a generator for a synthetic test clip |
| `infer.py` | Video inference: detector, player tracker, raw and filtered detections as JSON lines |
| `postprocess.py` | Class thresholds, player track length, ball track filter and gap interpolation (standard library only) |
| `configs/infer_*.json` | Inference settings: class mapping, thresholds, filter settings |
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

## Video inference

```
python infer.py match.mp4 --weights best.pt --config configs/infer_finetuned.json --out out/match
python infer.py --from-raw out/match --config other.json --out out/match_other
```

The detector runs once at a low confidence and every detection is saved to `raw.jsonl`.
Class thresholds and the filters between frames are then applied to that file and the
result is written to `detections.jsonl`, one JSON line per frame. `--from-raw` repeats
only the filtering with other settings, on identical detections and without a GPU.
`--draw` also writes an annotated video.

- The class mapping is part of the configuration. `infer_finetuned.json` is for the
  model trained here (0 ball, 1 player). `infer_pretrained_coco.json` maps the COCO
  classes person and sports ball, for trying the pipeline with pretrained weights.
- "Player" includes referees and goalkeepers, as in the training labels.
- Players are tracked with ByteTrack, and tracks shorter than a set number of frames are
  dropped. The ball is linked by distance between frames instead, one ball per frame;
  tracks with too few detections are dropped and short gaps are filled with boxes marked
  `"interpolated": true`.
- Gap filling is part of the ball track filter: `ball.interpolate` needs
  `ball.track_filter`, and a configuration that asks for it alone is rejected.
- The filtering is offline: it reads the whole clip before it decides. It is not a
  real-time filter. A live version would have to delay its output to confirm a track
  and to fill a gap.
- The thresholds and filter settings in `configs/` are starting values. They have not
  been tuned or measured yet.

So far the pipeline has been run only on synthetic clips with pretrained weights on a
CPU, to check that the code works. It has not been run on match footage or with the
fine-tuned model, and there is no accuracy or speed figure yet.

## Checks

```
pip install pytest
python -m pytest -q
python scripts/check_splits.py    # needs the dataset on disk
```

CI runs the tests on every push, over the whole commit history. It has no GPU and no
dataset, so it runs only the checks that need neither.

## How the work is organised

Each task has an implementer and a separate auditor that starts from a fresh context,
reruns the checks and compares every claim with the logs. A task counts as done only
after the auditor accepts it. The reports are in `docs/agent-log/`, rejections included.

## Licence

The code is licensed under AGPL-3.0 (see `LICENSE`), because it uses Ultralytics YOLO,
which is AGPL-3.0. The datasets have their own licences, listed in `DATA.md`.
