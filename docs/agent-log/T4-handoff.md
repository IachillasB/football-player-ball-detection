# T4 hand-off 1: evaluation code and labelling tool (preparation)

_Edited after delivery, see `REDACTIONS.md`._

Role: implementer. Task T4 of the plan, preparation only: training was still running
when this was written. **No evaluation has been run. The test split was not opened.
No model output on clip 117093 exists.** Everything here was checked on synthetic data
and on a stand-in set of two public sample images.

Commit: the commit that adds this file, on top of `1dbcace`.

## What was built

| File | What it does |
|---|---|
| `metrics.py` | Counting, standard library only: IoU, greedy matching, counts at a threshold, threshold choice, counts per match, ball and player counts per filter step on the clip |
| `evaluate.py` | `val` (thresholds on validation, AP), `test` (once, guarded), `clip` (filter steps on the labelled frames) |
| `configs/eval.json` | Evaluation settings. The two models in it are PLACEHOLDERS |
| `configs/clip_117093.json` | Region of interest, image size and filter settings for the clip. Thresholds are PLACEHOLDERS |
| `infer.py` | New: `detect.roi` and `--start-frame`. Behaviour without them is unchanged |
| `scripts/extract_clip_frames.py` | Writes the frames to label as PNG, with the supplied player boxes |
| `tools/label_clip.html` | Labelling tool, one file, no network |
| `docs/labelling.md` | Labelling method, frame choice, counting rules |
| `tests/test_metrics.py`, `test_evaluate.py`, `test_infer_roi.py` | 45 new tests |

## How to check it

```
python -m pip install pytest==8.3.4
python -m pytest -q          # 117 passed, 1 skipped without numpy
```

With the pinned packages of `requirements-docker.txt` (CPU): 117 passed, 1 skipped.

## Claims

| Claim | Evidence |
|---|---|
| The test split is reachable only through `evaluate.py test` | `run_val` and the clip code never name the split (`test_only_the_test_command_can_reach_the_test_folder`); `test_val_reads_only_validation_...` records every folder read |
| A test run records itself before reading and cannot be repeated without a reason | `test_the_test_run_records_itself_before_reading_and_cannot_be_repeated`, `test_a_crashed_test_run_still_counts_as_the_one_run`, `test_a_second_test_run_is_refused_...` |
| It does not start with uncommitted changes, uncommitted or missing thresholds, or other weights | `test_the_test_run_does_not_start_unless_everything_is_fixed` (4 cases) |
| Matching once and reading every threshold off it equals matching again per threshold | `test_one_matching_gives_the_same_counts_as_matching_again_at_every_threshold` (5 random cases against the plain version from the skill) |
| Each filter step changes the clip counts as designed | `test_each_filter_step_changes_the_counts_as_designed`, with the expected counts worked out by hand |
| `val` and `test` run with the real Ultralytics 8.4.265 | Run by hand on CPU with pretrained `yolo26n.pt` on 3 + 3 copies of two Ultralytics sample images with made-up labels: thresholds and results written, `test` refused before the thresholds were committed, ran once, refused the second time. Not in CI (needs torch) and no log is committed: repeat it to believe it |
| `infer.py` with a 3232x640 region at `imgsz` 3232 runs and writes whole-frame coordinates | Run by hand on a synthetic 4096x1080 video on CPU. Same remark |
| The labelling tool saves what was clicked | Driven in headless Chromium on 8 synthetic frames: clicks, hidden, out, two referee keyframes with the frames between filled in, one ignore region, save, reload. The saved file passed `evaluate.load_clip_labels`. Same remark |
| The yolo26n head | The `end2end` flag of pretrained `yolo26n.pt` reads False in 8.4.265, so NMS runs and `iou` matters. The flag of each evaluated model is recorded in every result and `test` stops if it differs from the validation run |

## Decisions made here that change numbers

Each was fixed before any result existed. The coordinator or the owner may overrule
them, but only before the runs.

1. **Thresholds**: best F1 at IoU 0.5 on validation, per class, on a grid from 0.05 to
   0.95 in steps of 0.01, lowest value on a tie. The grid starts at 0.05 because
   `infer.py` saves raw detections at 0.05.
2. **Two paths**: AP from `model.val` (as in the T2 results table), precision and
   recall from `model.predict` plus `metrics.py` (as on video). Both get the same
   `imgsz`, `iou`, `max_det`; `conf` is 0.001 for AP and 0.01 for the counts.
3. **The clip cannot be run as the plan implies.** The frame is 4096 px wide and the
   supplied player boxes have a median height of 46 px, so the ball is about 6 px
   (estimated from the players, not measured). At `imgsz` 640 on the whole frame it
   would be under 1 px. `configs/clip_117093.json` therefore gives the detector the
   3232x640 rectangle that holds every supplied player box, at the scale of the video
   (`imgsz` 3232, one forward pass, no tiles). At that scale the ball is close to the
   training data at 640 (median 7.3 px, 10th percentile 4.8 px). Speed on this clip is
   then for about five times the pixels of a 640x640 input. If the chosen model was
   trained at 960, the ball in its training data was larger (median 11 px) and a scale
   of 1.5 would match better; that choice must be made before the clip is run.
4. **Ball matching on the clip**: headline rule "centre within one ball size", with
   IoU 0.5 and 0.3 beside it (`docs/labelling.md`).
5. **Frames 3000 to 3149**, fixed blind.

## The filter settings cannot be tuned on video as the plan asks

The plan wants `max_speed`, `max_gap_s` and `min_hits` set on validation video, and the
before/after numbers on a clip not used for tuning. H250 validation is still images.
There is no labelled validation video. Options:

| | Option | Cost | Weakness |
|---|---|---|---|
| A | No tuning. Fix the values from reasoning before the run (done in `configs/clip_117093.json`: `max_speed` from the speed of a hard shot and the pitch scale, the other two as T3 left them) and say so. `evaluate.py clip` adds a sensitivity table, marked as not used for any choice | none | The values may be far from the best; the table will show it |
| B | Tune on a second SoccerTrack v2 match, labelled for the ball only (about 100 frames) | another gated download by the owner, about 10 more minutes of labelling | Same camera type and competition as the report clip, but another match: within the plan |
| C | Tune on another stretch of clip 117093 | about 10 minutes of labelling | Same match as the report clip: against the wording of the plan |

This commit implements A. B is the one that meets the plan in full.

## Not done or uncertain

- Nothing was run on H250, on the clip, on a GPU or at FP16.
- `configs/eval.json` and the thresholds in `configs/clip_117093.json` are placeholders.
  The R0 model (COCO classes) needs its own entry with `class_map` 0 to player and
  32 to ball, and for AP the label set with COCO ids that T2 made (`ap_data`,
  `ap_classes`). Without `ap_data` a model gets counts but no AP.
- `model.val` writes a `labels.cache` file next to the labels of the split it reads.
- Raw test predictions are committed as JSON lines of at most 700 images per file. Their
  size on the real test set (2,692 images at conf 0.01) is not known; the hygiene test
  refuses files over 5 MB.
- The time for hand-labelling (25 to 30 minutes for 150 frames) is an estimate.
- The labelling tool was only driven by a script on synthetic frames, never by a person
  on the real clip. The tool needs a Chromium-based browser
  ([removed: a detail of the training machine]).
- The region of interest cuts off a ball that flies above y 96 or below y 736; such
  frames count as "out".
- Precision and recall per match are written for IoU 0.5 only.
- `benchmark.py` passes no start frame or region; it was not changed.
