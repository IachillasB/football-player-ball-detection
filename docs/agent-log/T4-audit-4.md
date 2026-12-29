# T4 audit, round 4 (models in the evaluation config, clip scale)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **rejected, on one sentence** (Problem 1). The values in both configs are
right for the code and the choice of scale 1.5 is sound; no value needs to change.
The commit is safe to publish.

Commit audited: `3f32df5` on top of `8cf7fa0`, fetched from the bundle into a clean
clone. It changes two config files and adds two documents; no code. Role: auditor;
nothing was fixed here. `docs/agent-log/T4-audit-3.md` in the commit is byte-identical
to the report delivered in round 3.

Limits kept: cloud only, the training machine was not used, no real data, the test
split was not opened, nothing was pushed. The training commit is not in the cloud, so
paths, the R2 hash and the out-of-memory events on the training machine could not be checked.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Tests | pass | 146 passed, 1 skipped, system Python and pinned packages |
| `configs/eval.json` is what the code expects | pass | `load_eval_config` accepts it: R2 at 960 through its own `detect` entry, R0 at 640, class maps cover player and ball, batch 8, `test_out` `docs/test-run` passes the output-folder check |
| `configs/clip_117093.json` is what the code expects | pass | `infer.check_config` accepts it; only `imgsz` and the description changed |
| The missing `configs/coco_ids.yaml` is refused, not skipped | pass | `not_committed` names it, so `test` cannot start until it is committed. Known and stated in the config and the hand-off |
| R0 hash named in the config | pass | The `yolo26n.pt` of the official release, downloaded here in round 1, has SHA-256 `9b09cc8b...8ad4fef`, the value in the config |
| Ball sizes quoted | pass | `data_manifest/h250_inspection.txt` line 92: at 960, 10th percentile 7.16, median 10.99. Line 91 for 640: 4.78 and 7.33 |
| Arithmetic of the scale | pass | 3232 x 1.5 = 4848, next multiple of 32 is 4864, factor 1.505. The Ultralytics letterbox turns the 3232x640 region into 4864x992 (run here) = 4.8 megapixels. Twice the size is 6464x1280 = 8.3 megapixels. A 6 px ball becomes 9 px, above the 10th percentile and below the median |
| Boxes still in pixels of the whole frame at 4864 | pass | infer.py with the committed clip config on the synthetic 4096x1080 video of round 1: the detected person sits at the known, moving paste position in every frame; `analysed_width` stays 3232, so the speed limit of the ball filter is unchanged, as the config says |
| No choice made on the clip | pass | No model output on the clip exists; the scale follows from training-data statistics and the supplied player boxes. The fallback (4064, then 3232) is decided by an out-of-memory error, which ends infer.py before it writes anything |
| The memory argument | **fail** as written | Problem 1 |
| Safe to publish | pass | Diff and message scanned for drive and home paths, names, e-mail addresses, keys and links: only the noreply author lines and the session link the owner chose to keep. Four text files. Weights paths are relative; the two hashes are shortened |

## Problems (required fix)

**1. The memory comparison quotes a batch that the library does not use. Low, wording only.**
The config description and the hand-off say R2 ran out of memory in validation at
"at most 8 images of 960x960, 7.4 megapixels". During training, Ultralytics 8.4.265
validates at twice the training batch (`engine/trainer.py`, `batch_size * 2` for
detection), so with batch 8 the validation batches held 16 images. H250 frames are
16:9, and rectangular validation makes them about 960x544, so a batch was about 8.4
megapixels, and that with the training state still on the card. The sentence is in a
public config and the owner has to be able to explain it. Check the R2 log (2,726
validation images give 171 batches at 16, 341 at 8) and correct the figure in
`configs/clip_117093.json` and note the correction in the next hand-off.

The conclusion survives the correction and gets stronger: twice the size (8.3
megapixels) is at the level that failed, 1.5 times (4.8) is well below it. A rough
indication from here: the whole infer.py process on CPU at 4864x992 peaked at 1.3 GB
of memory, against 0.8 GB at 3232x640. That is not a measurement on the card.

## Suggestions (not required)

- R1 is no longer in the test session. R0 (640, pretrained) against R2 (960, batch 8,
  fine-tuned) differs in three things at once; R1 is the run that isolates what
  fine-tuning adds. Nothing is chosen from it, so adding it costs nothing, but it has
  to be decided before the one test run: afterwards it needs a rerun reason.
- Option A for `coco_ids.yaml` means the training work copies or links the test images
  and rewrites the test label files before the test run. That is mechanical and reads
  no model output, but it is a touch of the test folder before the "once". Say so in
  that hand-off, run no model on it, and have `evaluate.py val` checked afterwards.
  The new image folder must hold the same file names as the test folder of
  `configs/h250.yaml`, or `test` refuses.
- Measure memory before the clip run without looking at detections: one pass of a
  blank 4864x992 image through R2 on the card and the peak memory, recorded in the
  hand-off. The two failures so far are unexplained.
- `evaluate.py clip` takes the image size from the raw run, not from the config, and
  does not compare them. With three sizes now foreseen, print the size used in the
  header of `clip_table.md`.
- The hand-off allows the scale to be reconsidered from the measured label size. Fix
  the rule now (for example: which measured size leads to which scale), so that it is
  not a free choice later.

## Not checked, and why

- The path and hash of the R2 weights, and that R2 is the run the rule selects: the
  training commit is on the training machine only. The hash is checked by the code
  from `val` to `test`, not against the training record.
- Memory and speed at 4864x992 on the 8 GB card.
- Whether 6 px is the real ball size in the clip: no labels exist yet.
- Everything listed as not checked in rounds 1 to 3.
