# Run configs

One file per run. Training is started from the file:

```
python scripts/train_run.py configs/runs/r1_baseline.yaml
python scripts/run_queue.py          # all runs in queue.yaml, in order, one at a time
```

Everything under `train:` in a config is passed to Ultralytics `model.train()`. Only
`model` (looked up in `weights/`) and `data` (made absolute) are resolved at run time,
and the output folder is set to `runs/<run_id>/`.

## Runs

All runs start from the same COCO-pretrained weights, `yolo26n.pt` (Ultralytics assets
release v8.4.0, SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`),
with the same seed (0), optimizer (AdamW, explicit `lr0`, never `auto`), number of epochs
and patience. Patience equals epochs, so no run stops early.

`yolo26n.pt` was chosen because it is the current nano detector of the pinned
Ultralytics version (8.4.265) and it loads and trains there; `yolo11n.pt` was the
fallback and was not needed. The file comes from the official release,
`https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt`, and is kept
in `weights/` (not in git). The SHA-256 above is of that file.

| Run | File | Difference from R1 | Keys that differ |
|---|---|---|---|
| R0 | none (`scripts/eval_r0.py`) | Pretrained weights, no training | not a training run |
| R1 | `r1_baseline.yaml` | Baseline: 640 px, batch 16, lr0 0.001 | none |
| R2 | `r2_960.yaml` | 960 px with batch 8 | `imgsz`, `batch` |
| R3 | `r3_lr.yaml` | lr0 0.0003 | `lr0` |
| R4 | `r4_aug.yaml` | Augmentation bundle: scale 0.9 and mixup 0.1 together | `scale`, `mixup` |

`tests/test_run_configs.py` checks that R2, R3 and R4 differ from R1 in exactly the keys
listed in their `changed_keys`.

Notes on the differences:

- **R2** changes two keys because 960 px at batch 16 does not fit in the memory
  available on the 8 GB card. It is "960 px with batch 8", not "960 px". Ultralytics
  accumulates gradients to a nominal batch of 64 in both cases (`nbs: 64`), but
  batch-norm statistics still come from 8 images instead of 16. If memory runs out, the
  batch is halved (by Ultralytics during the first epoch, or by the queue restarting the
  run with batch 4); the batch really used is written to `results.csv`.
- **R4** is an augmentation bundle: two settings changed together. Its result says
  what the bundle does; the effect cannot be split between `scale` and `mixup`, because
  neither was run alone. The keys: `scale` 0.5 to 0.9 (random resize between 0.1x and
  1.9x instead of 0.5x and 1.5x, so the ball is seen both larger and smaller than in
  the source) and `mixup` 0.0 to 0.1 (one image in ten blended with another).
  `copy_paste` was not used because it needs segmentation masks, which this dataset
  does not have.
- **R5** (1280 px) is not run.

## Winner rule

Fixed before any run started:

> The winner is the run with the highest ball AP50 on the validation split, among the
> runs whose player AP50 on the validation split is no more than one point (0.01) below
> R1's.

The numbers are those of the row that `scripts/train_run.py` appends to `results.csv`:
`best.pt` of the run, validated with `split="val"` at the run's own image size. The test
split is not read by any script here and plays no part in the choice.

Each setting was run once, with seed 0. Two runs that differ only in seed can differ by
a point of AP or more, so small differences between runs may be chance. No repeat with
another seed was run.

## Timing and the number of epochs

Measured on 29 December 2026 on the RTX 2060 Super (8 GB), before the runs, with
`scripts/train_run.py <config> --smoke`: 1 epoch on 10% of train, validation on the
whole validation split. The figures are in `runs/smoke/*/run_state.json` and
`runs/smoke/results_smoke.csv` on the training machine (not in git), so they are
planning figures, not results.

| Setting | Seconds per iteration (median) | Iterations per full epoch | Estimated seconds per epoch with validation | PyTorch peak memory |
|---|---|---|---|---|
| 640 px, batch 16 (R1, R3, R4) | 0.134 to 0.148 | 898 | 160 to 180 | 2,556 MB |
| 960 px, batch 8 (R2) | 0.148 to 0.169 | 1,796 | 345 to 370 | 3,110 MB |

The full-epoch times are extrapolated from 90 and 180 iterations; no full epoch was
timed. From these, 26 epochs were chosen for all four runs (patience 26), estimated at
76 minutes for each 640 px run and 157 minutes for R2, so that the queue fits the
time available with a margin. R2 keeps batch 8 because that leaves memory free on the card.

In the smoke tests ball AP50 was 0.000 to 0.052 and player AP50 0.86 to 0.90 after one
epoch on a tenth of the data.

## R0, the pretrained model without training

A COCO model has 80 classes (person 0, sports ball 32), so it cannot be validated
against `configs/h250.yaml` (0 ball, 1 player). `scripts/make_coco_id_labels.py` writes
a copy of the validation labels with player as 0 and ball as 32, under `data/coco_ids/`
(outside git), and `scripts/eval_r0.py` validates the same `yolo26n.pt` on it with
`classes=[0, 32]`, 640 px, `split="val"`.

COCO "person" also finds people in the crowd, staff, ball boys and substitutes, who are
not labelled as players here. Those detections count as false positives, so the R0
player precision and AP are lower partly because of this difference in definition, not
only because of detection quality.

## Results and logs

- `results.csv` (repository root): one row per run, appended by the scripts, never by
  hand. Failed and interrupted runs get a row with their status. The `optimizer` column
  holds the optimizer line that the training log printed. A run that was interrupted
  and resumed from `last.pt` says so in `status`, with the time of each resume; the
  failed attempt before it has its own row.
- `logs/<run_id>.log`, `logs/queue_status.json`: outputs of the queue (not in git; the
  logs contain absolute paths of the training machine).
- `docs/runs/<run_id>/`: the evidence that is in git, copied by
  `scripts/export_run_evidence.py` after a run: `args.yaml`, the per-epoch `epochs.csv`,
  `final_validation.json` (per-class metrics, optimizer line, batch really used,
  resumes), the run's rows of `results.csv` and its log without progress bars. Absolute
  paths are replaced by repository-relative ones, and the export fails if one remains.
- `docs/agent-log/gpu-queue.md`: queue table, rewritten by `scripts/run_queue.py`.
- `runs/`: weights and Ultralytics outputs, not in git. `plots: false`, so no training
  mosaics or curve images are written; images are git-ignored in any case.
