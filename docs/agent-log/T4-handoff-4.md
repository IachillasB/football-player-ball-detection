# T4 hand-off 4: models in the evaluation config and the clip scale

_Edited after delivery, see `REDACTIONS.md`._

Role: implementer. Audit round 3 (`T4-audit-3.md`, added unchanged in this commit)
accepted `96b6702`, `332d568` and `8cf7fa0`; they are on `main`. Training has finished
and the run chosen by the rule fixed beforehand is R2 (960 px, batch 8). This commit
fills in the configs for it. It changes configuration and documents only, no code.

Still true: **no evaluation has been run, the test split was not opened, no model
output on clip 117093 exists.**

Commit: the commit that adds this file, on top of `8cf7fa0`.

## What changed

| File | Change |
|---|---|
| `configs/eval.json` | The placeholders are replaced by `R2_960` (`runs/r2_960/weights/best.pt`, 960 px) and `R0_pretrained` (`weights/yolo26n.pt`, 640 px, COCO ids 0 and 32). Batch 8 for both |
| `configs/clip_117093.json` | `imgsz` 3232 becomes 4864: the region is enlarged 1.5 times. Reason below and in the file |
| `docs/agent-log/T4-audit-3.md` | Added unchanged |

Paths, image sizes and hashes of the weights were reported by the training thread from
the training machine; they were not checked from here, because the training commit is not in the
cloud yet. `evaluate.py val` records the real hashes, and they should be compared with
the two named in `configs/eval.json`.

## Clip scale for a model trained at 960 px

Fixed now, before any model output on the clip exists.

- In the training data at 960 px the ball has a median width of 11.0 px and a 10th
  percentile of 7.2 px (`data_manifest/h250_inspection.txt`).
- In the clip the ball is about 6 px at the scale of the video. This is an estimate
  from the supplied player boxes (median height 46 px), not a measurement.
- At scale 1 the ball would be smaller than nine tenths of the balls the model saw.
  At 1.5 it is about 8 to 9 px, inside the trained range. At 2 it would match the
  median, but the input would be 6464x1280, 8.3 megapixels in one pass: more than the
  validation batches (at most 8 images of 960x960, 7.4 megapixels) at which R2 ran out
  of memory twice.
  1.5 gives 4864x992, 4.8 megapixels.
- Fallback, by memory alone and before any detection is looked at: 4064 (1.25), then
  3232 (1). The size used must be written into the hand-off of the clip run.

Checked on CPU with pretrained weights on a synthetic 4096x1080 video: with `imgsz`
4864 the 3232x640 region is enlarged to 4864x992 (factor 1.505) and the boxes come
back in pixels of the whole frame. Not checked: memory and speed on the 8 GB card.

The speed limit of the ball filter is in pixels of the video and does not change.
The hand labels, once made, give a measured ball size (the box side the labeller
set). If it is far from 6 px, the scale should be reconsidered BEFORE the clip is run,
from the labels alone.

## Open: AP for the pretrained model on the test set

The label set with COCO ids that the training work made (`data/coco_ids/`) covers the
validation split only, its yaml lies in the ignored data folder and has no test entry,
and its script is fixed to validation. `evaluate.py test` refuses such a file twice
over (not committed, no test folder), so the config as committed does not start a test
run. Options:

| | Option | Consequence |
|---|---|---|
| A | The training work adds a split argument to its script, writes the test labels with COCO ids (a mechanical change of class ids, no result is looked at) and commits `configs/coco_ids.yaml` with `val` and `test` entries | R0 gets AP on the test set; the README can show what fine-tuning adds on test |
| B | Remove `ap_data` and `ap_classes` from `R0_pretrained` | R0 gets precision and recall on test, AP on validation only (from `results.csv`) |
| C | Drop R0 from the test session | The comparison with the pretrained model rests on validation alone |

`configs/eval.json` is written for A. Until `configs/coco_ids.yaml` exists, `val` fails
for R0 as well, at the AP step.

## How to check it

```
python -m pytest -q          # 146 passed, 1 skipped without numpy
```

## Not done or uncertain

- Everything still open in the earlier hand-offs.
- Batch 8 for AP, where `results.csv` used the Ultralytics validation defaults of the
  training runs: AP on validation may differ from `results.csv` in the last digits.
- The filter values are unchanged; the owner has not answered the question about them.
- The labels have not been made yet.
