# T3 handoff: video inference and post-processing

Role: implementer. No `T3-task.md` exists; the task came from the coordinator as a
message and from plan sections 5 (T3) and 7. Its content, as received: build `infer.py`,
the filter module and its tests; work in a cloud checkout, not on the training machine;
class mapping and thresholds configurable; test on a synthetic or clearly licensed clip;
close the test gaps named in the pre-push audit (hygiene test, `check_splits.py`); commit
locally and do not push.

Commit: the commit that adds this file, on top of `ddf5a58`.

## What was built

| File | What it is |
|---|---|
| `postprocess.py` | Class mapping, class thresholds, player track-length filter, ball track filter, gap interpolation, scene-cut segments. Standard library only |
| `infer.py` | Decode, detect, track players, write `raw.jsonl`, filter, write `detections.jsonl` and `run.json`, optional drawing. `--from-raw` repeats the filtering without a model |
| `configs/infer_finetuned.json` | Class map 0 ball, 1 player |
| `configs/infer_pretrained_coco.json` | Class map COCO 0 person to player, 32 sports ball to ball. Otherwise identical |
| `scripts/make_synthetic_clip.py` | Draws a clip with no real footage |
| `tests/test_postprocess.py` | 22 tests of the filters |
| `tests/test_infer.py` | 6 tests: configuration checks, `--from-raw` end to end, scene-cut test (skipped without numpy) |
| `tests/test_check_splits.py` | 6 tests: runs `scripts/check_splits.py` on a made-up dataset, then breaks it one way at a time |
| `tests/test_repo_hygiene.py` | Extended, see below |
| `conftest.py` | Puts the repository root on the import path for the tests |
| `README.md` | New section "Video inference", three new table rows |

Design decisions that a reviewer may question:

- Players go through ByteTrack, called directly (`BYTETracker.update`) and not through
  `model.track`. Reason: `model.track` returns only boxes that the tracker confirmed, so
  low-confidence ball detections would be lost before the ball filter sees them.
- The ball is not tracked by ByteTrack. It is linked by centre distance, nearest pair
  first; where tracks overlap in time, the one with the highest total confidence wins.
- `max_speed` (frame widths per second) and `max_gap_s` (seconds) are converted with the
  frame rate of the video, so settings keep their meaning at another frame rate.
- `detect.conf` above the lowest class threshold is rejected, because detections between
  the two would be lost without notice.
- Scene-cut detection is off by default (`cut_threshold: null`). The labelled clip comes
  from a fixed camera. When it is on, the tracker and the ball filter restart at each cut.
- Non-maximum suppression settings (`iou`, `agnostic_nms`, `max_det`) are passed to the
  detector from the configuration. They act before `raw.jsonl`, so changing them needs a
  new detection run.
- Configuration is JSON so that the tests need nothing beyond the standard library.

Hygiene test changes: a tracked `.env` or `.env.*` file is caught by name; drive paths
with forward slashes; generic key or password assignments; YOLO label lines in tracked
`.txt` files; more banned suffixes and the folders `datasets/` and `weights/`; commit
messages are scanned with the same patterns; commit authors must use a no-reply address;
the e-mail pattern is bounded (the old one was slow on one very long line). Each check
has a test that proves it fires and a test with ordinary text that must pass.

## How to check it

From a clean checkout of the commit:

```
python -m pip install pytest==8.3.4
python -m compileall -q scripts tests infer.py postprocess.py conftest.py
python -m pytest -q                      # as CI: 46 passed, 1 skipped (numpy missing)
```

With the pinned environment (`requirements-lock.txt`) the skipped test runs too: 47 passed.

Trial run with pretrained weights (downloads nothing from this repository; the weights
file is the Ultralytics release asset `yolo11n.pt`):

```
python scripts/make_synthetic_clip.py synth.mp4
python infer.py synth.mp4 --weights yolo11n.pt --config configs/infer_pretrained_coco.json --out out_synth --draw
python infer.py --from-raw out_synth --config configs/infer_pretrained_coco.json --out out_synth2
```

Expect `raw.jsonl` and `detections.jsonl` with 150 lines each, `run.json`, and
`annotated.mp4`. `out_synth2/detections.jsonl` must equal `out_synth/detections.jsonl`.

## Claims

| Claim | Evidence |
|---|---|
| Tests pass without GPU, weights, video, numpy or torch | Run the commands above in an environment with only pytest |
| The pipeline runs end to end on a clip | The trial run above. Done here on a CPU with torch 2.16.0 and ultralytics 8.4.265, Python 3.12 |
| A one-frame false ball is dropped even when more confident; a short gap is filled and marked; a long gap is not; an impossible jump does not join tracks; empty input works | `tests/test_postprocess.py` |
| The class mapping is configurable | `tests/test_postprocess.py`, `tests/test_infer.py`, and the two configs |
| Breaking the filter makes tests fail | Done once by hand: with the `min_hits` check removed from `filter_ball`, 5 tests in `tests/test_postprocess.py` and `tests/test_infer.py` failed; restored afterwards |

No accuracy, recall or speed figure is claimed. The outputs of the trial runs are not
committed, because they are not results.

## Not done or uncertain

- **Not run on the match clip** (SoccerTrack v2, 4096x1080, 25 fps) and **not run on a
  GPU**. The clip and the GPU are on the training machine, which was busy. FP16
  (`detect.precision: 16`) has therefore never been executed; on a CPU the code falls
  back to FP32.
- **Not run with the fine-tuned model.** `infer_finetuned.json` was only loaded and
  checked, never used for detection.
- The CPU test environment had torch `2.16.0+cu132` from PyPI; the lock file pins
  `2.16.0+cu134`. Same release, other CUDA build.
- The synthetic clip is drawn shapes. The pretrained model finds no player in it and
  only weak ball candidates, all of which the filter removes. To exercise the tracker
  with real detections, a second clip was made by moving cut-outs from the Ultralytics
  sample image over a plain background, with one hard cut. That clip and image are not
  in the repository. On it the tracker gave stable ids, the cut was found once
  `cut_threshold` was set, ids did not continue across it, and gaps in the ball track
  were filled and marked. This was judged by reading the output and three drawn frames,
  not measured.
- All thresholds and filter settings are untuned starting values. Choosing them on
  validation data and the before/after measurement on the labelled clip belong to T4.
- At 4096 px width, `max_speed` 0.75 allows about 123 px per frame at 25 fps. Whether
  that suits the wide fixed camera is unknown.
- ByteTrack's own thresholds (0.25 for a new track) interact with `thresholds.player`:
  a player threshold below 0.25 has little effect while short or untracked boxes are
  dropped. Not explored.
- `track_buffer` counts frames, not seconds, and is not converted with the frame rate.
- The annotated video is written with the `mp4v` codec; not every player shows it.
- CI checks out only the newest commit, so the commit-message and author tests cover
  one commit there. Locally they cover the whole history. `ci.yml` was not changed
  (a `fetch-depth: 0` line would fix this).
- The generic key pattern can raise false alarms on ordinary code that assigns a value
  to a variable whose name contains the word password or secret. None occur now.
- `tests/test_check_splits.py` covers the script's logic on made-up files. It does not
  check the real dataset; that still needs `python scripts/check_splits.py` where the
  data is.
