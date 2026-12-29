# T5 handoff: Docker image and speed benchmark

_Edited after delivery, see `REDACTIONS.md`._

Role: implementer. No `T5-task.md` exists; the task came from the coordinator as a
message and from plan section 5 (T5). Its content, as received: a Dockerfile that runs
inference on a video file and a speed benchmark script; build on `33dd536`; the image
takes a weights path at run time, because the fine-tuned weights do not exist yet and
stay out of git and out of the image; the benchmark reports image size and precision
and separates the model's time from the full pipeline's; build and run the image in a
cloud workspace on a synthetic clip; do not use the training machine, whose GPU is busy;
any timing measured in the cloud is a check of the script and not a result; commit
locally and do not push.

Commit: the commit that adds this file, on top of `33dd536`.

## What was built

| File | What it is |
|---|---|
| `benchmark.py` | Runs `infer.detect_video` and `postprocess.postprocess`, and reports model-only and end-to-end figures with device, image size, precision, batch and source resolution. `summarise` and `combine` hold the arithmetic and use the standard library only |
| `infer.py` | One change: `detect_video` takes an optional `timings` list and appends the stage times of each frame to it. Without it the behaviour is as before |
| `Dockerfile` | `python:3.12-slim`, pinned packages, the three Python files, the two inference configs and the synthetic clip script. Entry point `python`, so the same image runs `infer.py` and `benchmark.py`. Runs as user `app` (id 1000) |
| `requirements-docker.txt` | 48 packages, every one pinned, from `pip freeze` inside `python:3.12-slim` |
| `.dockerignore` | Keeps data, runs, weights, video, images and `.git` out of the build context |
| `tests/test_benchmark.py` | 9 tests of the benchmark arithmetic |
| `tests/test_docker_files.py` | 6 tests of the Docker files that need no Docker |
| `README.md` | New sections "Speed benchmark" and "Docker", two new table rows |

Design decisions that a reviewer may question:

- The benchmark does not have its own detection loop. It calls the loop of `infer.py`,
  so that what is timed is what runs. The price is the small change to `detect_video`.
- "Model only" is the forward pass as timed by Ultralytics (`result.speed["inference"]`).
  "End to end" is the wall clock from before `cap.read()` to after the tracker, plus an
  equal share per frame of the time `postprocess.postprocess` took for the whole run.
- Frames per second is frames divided by total time, not the mean of per-frame rates.
- The headline is the median of the repeats. The model is loaded again for each repeat.
- Fewer than 100 timed frames is refused. `--smoke` allows it and marks the output
  `"is_a_result": false`.
- The output contains file names only, no folders, like `run.json`.
- The image is installed with `--no-deps` from a full pin list. `pip check` inside the
  image therefore reports that Ultralytics asks for `opencv-python`; the headless
  package provides the same module.
- The Dockerfile copies named files, never the folder, so a weights file lying in the
  working folder cannot get into the image even without `.dockerignore`.
- `YOLO_CONFIG_DIR` points into `/tmp`, so the container needs no writable home folder.

## How to check it

From a clean checkout of the commit:

```
python -m pip install pytest==8.3.4
python -m pytest -q                      # as CI: 64 passed, 1 skipped (numpy missing)
```

Docker, with pretrained weights (the Ultralytics release asset `yolo11n.pt`, put in
`weights/`; `video/` and `out/` must be writable for user id 1000):

```
docker build --no-cache -t football-detect .
docker run --rm --network none football-detect            # prints the help of infer.py
docker run --rm --network none -v "$PWD/video:/data" football-detect \
    scripts/make_synthetic_clip.py /data/synth.mp4
docker run --rm --network none -v "$PWD/weights:/weights:ro" -v "$PWD/video:/data:ro" \
    -v "$PWD/out:/out" football-detect infer.py /data/synth.mp4 \
    --weights /weights/yolo11n.pt --config configs/infer_pretrained_coco.json \
    --out /out/synth --draw
docker run --rm --network none -v "$PWD/weights:/weights:ro" -v "$PWD/video:/data:ro" \
    -v "$PWD/out:/out" football-detect benchmark.py /data/synth.mp4 \
    --weights /weights/yolo11n.pt --config configs/infer_pretrained_coco.json \
    --frames 100 --repeats 2 --out /out/bench_smoke.json
```

Expect `raw.jsonl` and `detections.jsonl` with 150 lines each, `run.json`,
`annotated.mp4`, and a benchmark JSON with `"device"`, `"imgsz": 640`,
`"precision": "fp32"` on a CPU, `"median_of_repeats"` and two entries in `"each_repeat"`.

## Claims

| Claim | Evidence |
|---|---|
| A build with `--no-cache` from a fresh clone of this commit succeeds | Done in the cloud workspace, Docker 29.10.2, see the note on the proxy below |
| The image runs inference on a video file with weights given at run time, with no network | The commands above, run with `--network none` on a CPU |
| The player tracker works in the image without downloading anything | A 40-frame clip made by sliding the Ultralytics sample image (people at a bus) over a grey background gave 191 raw player boxes with track ids in the container. Clip and image are not in the repository |
| The container gives the same detections as a run outside it | `raw.jsonl` and `detections.jsonl` of both clips were byte-identical between the container (Python 3.12) and a virtual environment with the same pinned packages on the host (Python 3.13), both on a CPU |
| No weights, video or image file is in the image | `find / -name "*.pt" -o -name "*.mp4"` in the container finds nothing; `/app` holds 3 Python files, 2 configs, 1 script and the requirements file |
| The container runs as a non-root user and also with `--user` set to another id | `id` in the container; a run with `--user 12345:12345` wrote its output |
| Model time and pipeline time are reported separately, with image size and precision | Output of `benchmark.py`; `tests/test_benchmark.py` |
| FP16 asked on a CPU is reported as fp32 | A run with `--precision 16` on a CPU gave `"precision": "fp32", "precision_asked": "fp16"` |
| Breaking the code makes tests fail | Done by hand, each alone, file restored after: warm-up frames no longer dropped (3 tests fail); filter time left out of the end-to-end figure (1); model time replaced by detect time (5); Dockerfile changed to `COPY . ./` (1) |

**No speed figure is claimed.** The benchmark ran on a cloud CPU with pretrained
weights and a 150-frame synthetic clip. Its numbers are not in the repository and must
not be quoted. The README says that there is no speed figure yet.

## Not done or uncertain

- **Never run on a GPU.** Not the image (`--gpus all`), not the benchmark, not FP16,
  not `peak_gpu_memory_mb`. All of this waits for the RTX 2060 Super to be free.
- **The CUDA build differs from the training environment.** The PyPI wheel of torch
  2.16.0 for Linux is built for CUDA 13.2; `requirements-lock.txt` (Windows) pins the
  CUDA 13.4 build of the same release. Whether the image runs on the GPU of the
  training machine is untested.
- **Speed in the container may differ from speed on Windows directly.** The plan asks
  for frames per second on the card; which of the two is the headline is open. The
  output records `in_container` and `system` so that the two cannot be confused.
- The build here ran behind a proxy that replaces TLS certificates. The Dockerfile was
  used unchanged, but the base image was swapped at build time for a local copy of
  `python:3.12-slim` with the proxy's certificate added
  (`--build-context python:3.12-slim=docker-image://...`, `--network host`, proxy
  build arguments). A build on an ordinary connection uses the stock base image; that
  exact build has not been done.
- `python:3.12-slim` is a moving tag and is not pinned by digest. The packages are
  pinned; the base image and its Python patch release (3.12.16 at build time) are not.
- The image is 9.7 GB on disk (3.35 GB compressed), nearly all of it torch with its
  CUDA libraries. A CPU-only image would be far smaller but could not measure the GPU.
- Not run with the fine-tuned weights (they do not exist yet) and not on the match clip.
- On the 150-frame synthetic clip the pretrained model finds no player, so the tracker
  has almost nothing to do there; a benchmark on it would flatter the end-to-end figure.
  The real measurement needs match footage with players in every frame.
- `detect_ms` includes resizing, the forward pass, non-maximum suppression and the copy
  to the CPU together; only the forward pass is split out (`model_ms`). `track_ms`
  includes class mapping and bookkeeping.
- The time of the offline filter is shared out evenly over the frames. This says
  nothing about the delay of a live filter. The output states this.
- Each repeat reads the same frames again, so the operating system's file cache is
  warm from the second repeat on. Decoding is CPU work and still counted.
- If the clip is shorter than `--frames` plus `--warmup`, the run uses what there is
  and records `timed_frames` beside `timed_frames_asked`; it is refused only below 100.
- The change to `infer.detect_video` has no test of its own: it needs torch, which CI
  does not install. It was exercised by the runs above.
- CI does not build the image (about 10 GB and several minutes per run) and `ci.yml`
  was not changed, so CI does not byte-compile `benchmark.py` separately; the tests
  import it.
- `results/` is in `.dockerignore` but no benchmark output folder exists yet. The
  README example writes to `results/benchmark/`, which is not ignored by git.
