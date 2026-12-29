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
| `evaluate.py`, `metrics.py` | Evaluation: thresholds chosen on validation, the test set used once, counts for each filter step on the labelled clip (no results yet) |
| `configs/eval.json`, `configs/clip_117093.json` | Evaluation settings (which models, at which image size) and the settings for the labelled clip |
| `scripts/run_limited.py`, `scripts/blank_pass_memory.py` | Run a GPU step with a time limit; measure the detector's GPU memory at one image size before the clip run |
| `tools/label_clip.html`, `docs/labelling.md` | Browser tool and method for labelling the ball and referees by hand |
| `requirements-lock.txt` | Pinned environment (Python 3.12, PyTorch with CUDA, Ultralytics) |
| `benchmark.py` | Speed benchmark: model-only and end-to-end frames per second, with device, image size and precision |
| `Dockerfile`, `requirements-docker.txt` | Image that runs `infer.py` or `benchmark.py` on a mounted video with mounted weights; every package pinned |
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

- The non-maximum suppression settings (`detect.iou`, `detect.agnostic_nms`,
  `detect.max_det`) still apply to YOLO26 models. YOLO26 has a head that needs no
  non-maximum suppression, but Ultralytics 8.4.265 uses it only when asked (`nms=False`),
  which `infer.py` does not do. Checked with the pretrained `yolo26n.pt`: changing
  `detect.iou` changed the number of boxes.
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

## Evaluation

No evaluation has been run yet; this section describes the method only.

```
python evaluate.py val  --config configs/eval.json     # validation: thresholds, AP
python evaluate.py test --config configs/eval.json     # test set: once
python evaluate.py clip --raw RUN --config configs/clip_117093.json --labels LABELS --players PLAYERS --out docs/clip-run
```

- `val` predicts the validation images once and chooses one confidence threshold per
  class (best F1). It writes them to `configs/eval_thresholds.json` with the hash of the
  weights and the detection settings.
- `test` starts only if no earlier test run is on record anywhere in the repository or
  its history, nothing tracked is uncommitted, the config, thresholds and data files
  are committed, and the weights and settings are those the thresholds were chosen
  with. Models and data files are loaded and checked first. It then records itself
  before it opens a test image, so a crashed run still counts. A second run needs a
  written reason and keeps the first.
- Every model is evaluated in a process of its own that a supervisor watches. A process
  that crashes, falls silent or does not exit is stopped and started again and keeps
  what it had saved; each such interruption is written into the result. A test run that
  was cut off can be finished with `--continue-reason`, at the same commit with the
  same settings and only for the models not yet finished.
- `test --check-only` rehearses all of these checks without claiming the test set;
  `docs/test-procedure.md` is the order of the whole session.
- AP50 and AP50-95 come from Ultralytics validation. Precision and recall are counted
  at the validation thresholds, not at the confidence that is best on the test set,
  which is what Ultralytics prints.
- `conf`, `iou`, `max_det` and `imgsz` are set explicitly everywhere, because the
  Ultralytics defaults differ between validation and prediction. Which head the model
  uses (ordinary with NMS, or NMS-free) is recorded with every result.
- `clip` adds one filter step at a time to the same raw detections of the hand-labelled
  frames and counts ball true positives, false positives and missed balls for each
  (`docs/labelling.md`). It stops unless the clip config carries the validation
  thresholds of the model whose weights, by hash, made the detections. `infer.py --start-frame` and `detect.roi` let the detector run
  on a stretch and a region of a video; boxes stay in pixels of the whole frame.

## Speed benchmark

```
python benchmark.py clip.mp4 --weights best.pt --config configs/infer_finetuned.json --imgsz 640 --precision 16 --out results/benchmark/640_fp16.json
```

`benchmark.py` runs the same code as `infer.py` and times every stage of every frame.
It reports two figures that must not be mixed up:

- **Model only**: the forward pass of the network alone.
- **End to end**: decoding, resizing, the forward pass, non-maximum suppression, the
  player tracker and the filters between frames. This is the figure to quote. It leaves
  out loading the model, the warm-up frames, writing the JSON files, and drawing and
  encoding an annotated video.

Each output file names the device, image size, precision (FP16 or FP32), batch size
(always 1) and source resolution, and holds every setting of the run. The precision is
read back from the loaded model, so a request for FP16 that the model did not follow
shows up as a warning and not as an FP16 figure. A run is 500 timed frames after 20 warm-up frames,
repeated 3 times; the median of the repeats is the headline and every repeat is kept.
Because the filters are offline, the end-to-end figure is a throughput and not a
latency.

**There is no speed figure yet.** The script has only been tried on a CPU with a
synthetic clip, to check that it works. Figures for the RTX 2060 Super will be added
from committed output files once they have been measured on that card.

## Docker

```
docker build -t football-detect .
docker run --rm --gpus all --network none -v "${PWD}/weights:/weights:ro" -v "${PWD}/video:/data:ro" -v "${PWD}/out:/out" football-detect infer.py /data/clip.mp4 --weights /weights/best.pt --config configs/infer_finetuned.json --out /out/clip
```

Each command is one line, and `${PWD}` is understood by PowerShell and by Linux shells.

The image holds the code and its pinned packages only. Weights and video are mounted
when the container starts, so no trained model and no footage is ever in an image
layer. `.dockerignore` is an allow list of the seven files the image needs, so nothing
else in the folder is even sent to Docker for a build, whatever subfolder it is in. `--network none` shows that nothing is downloaded at run time. Replace
`infer.py ...` by `benchmark.py ...` to run the benchmark in the container.

- The image is about 10 GB on disk, most of it PyTorch with its CUDA libraries.
- `--gpus all` needs an NVIDIA driver and the NVIDIA Container Toolkit on the host (on
  Windows: Docker Desktop with WSL 2). Without it the run uses the CPU; the first lines
  of the output name the device.
- The container runs as an ordinary user (id 1000). On Linux the mounted output folder
  must be writable for that user, or give the container your own user id with `--user`.
- The image has been built and run on a CPU only. It has not yet been run with a GPU.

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
