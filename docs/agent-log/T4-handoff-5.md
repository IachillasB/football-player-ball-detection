# T4 hand-off 5: fixes after audit round 4

_Edited after delivery, see `REDACTIONS.md`._

Role: implementer. `T4-audit-4.md` (added unchanged in this commit) rejected `3f32df5`
on one sentence. This commit corrects it, adds R1 to the test session as the
coordinator asked, and takes two of the suggestions. Earlier hand-offs are left as
written; where they differ, this file is newer.

Still true: **no evaluation has been run, the test split was not opened, no model
output on clip 117093 exists.**

Commit: the commit that adds this file, on top of `3f32df5`.

## Correction: the memory argument (problem 1)

`T4-handoff-4.md` and the config said that R2 ran out of memory twice in validation at
"at most 8 images of 960x960, 7.4 megapixels". That was wrong in three ways.

| What was written | What the training thread reports |
|---|---|
| Validation batch of 8 | 16: during training Ultralytics validates at twice the training batch. Images are about 960x544 in rectangular validation, so a batch is about 8.4 megapixels |
| R2 ran out of memory twice | Once in R2 itself, in the validation pass after epoch 11, at batch 128 of 171, logged in `docs/runs/r2_960/train_log.txt` of the training commit. The other error was in a stop-and-resume test at 640 px (validation batch 32); its log no longer exists, so it is known from the session record only and cannot be checked |
| Implied: the size was too much for the card | Not supported. The same pass had completed 10 times before in that run, PyTorch's peak was about 3.1 GB of 8 GB, and the error text carries no memory figures. The cause is unknown |

These facts come from the training thread's reading of its logs on the training machine. They were
not checked from here: the training commit is not in the cloud.

The reason for 1.5 times in `configs/clip_117093.json` is rewritten accordingly. The
main reason is now cost: twice the size is 8.3 megapixels a frame against 4.8, for a
ball that is already inside the trained size range at 1.5 times. Memory is given as a
second, weaker reason and said to be unmeasured. The value itself (`imgsz` 4864) and
the fallback (4064, then 3232, by an out-of-memory error alone) are unchanged.

## R1 added to the test session

`configs/eval.json` now lists `R2_960`, `R1_baseline`
(`runs/r1_baseline/weights/best.pt`, 640 px) and `R0_pretrained`. R1 and R0 are for
comparison only. The description says in capitals that nothing is chosen from the test
result and that the chosen model stays R2 whatever the test shows.

## Suggestions taken

- The rule for reconsidering the scale from the hand labels is fixed now, in the clip
  config: the largest of 1.5, 1.25 and 1 at which the measured ball size (median side
  of the labelled box) times the scale is at most 11.0 px. It uses the labels only.
- `evaluate.py clip` writes the image size the detector really ran at (from the raw
  run) into `clip_result.json` and the header of `clip_table.md`, next to the size in
  the clip config. Test: `test_clip_command_end_to_end_and_refuses_a_second_run`.

## Suggestions for the run itself, not done here

- Before the clip run: one pass of a blank 4864x992 image through R2 on the card and
  the peak memory, recorded in the hand-off, without looking at any detection.
- `configs/coco_ids.yaml` (option A) comes from the training work in its own commit.
  Until it is on `main`, `val` and `test` do not start for R0.

## How to check it

```
python -m pytest -q          # 146 passed, 1 skipped without numpy
```

## Not done or uncertain

- Everything still open in the earlier hand-offs.
- Paths and hashes of the R1 and R2 weights are as reported by the training thread.
- The labelled ball size is the side of a square that the labeller sets by eye "so
  that it just holds the ball". The scale rule depends on that judgement.
