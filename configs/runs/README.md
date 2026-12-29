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
| R5 | `r5_1280.yaml` | 1280 px with batch 4 (added later, see below) | `imgsz`, `batch` |
| R1 seed 1 | `r1_seed1.yaml` | Seed 1; noise check, not a candidate for winner (added later) | `seed` |

`tests/test_run_configs.py` checks that every run differs from R1 in exactly the keys
listed in its `changed_keys`.

### Runs added after R1 to R4 had been seen

R5 and the seed repeat were added on 29 December 2026 after the results of R1 to R4 were
known and the first audit (`docs/agent-log/T2-audit-1.md`) had accepted them. They are
not part of the plan that was fixed before the first runs. Why they were added:

- **R5** (1280 px with batch 4): the project plan asks for a baseline and four tuning
  runs, and R2 to R4 are three. R5 is the plan's own optional fifth run. Like R2 it
  changes image size and batch together, so it is "1280 px with batch 4", not "1280 px".
  Batch 4 is the largest of the planned 2 to 4; a trial with a full validation pass
  ran within the card's memory.
- **R1 seed 1**: a repeat of the baseline with only `seed` changed, to estimate how much
  two runs of the same setting differ. It is a noise check. It is **not a candidate
  for winner**, whatever its numbers.

Because R5 was chosen after R2's result (larger images helped the ball) was known, a
win of R5 is a result of looking at validation one more time; the test split is what
checks it.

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
- **R5** changes two keys for the same reason as R2. At 1280 px the batch is 4.

## Winner rule

Fixed before any run started:

> The winner is the run with the highest ball AP50 on the validation split, among the
> runs whose player AP50 on the validation split is no more than one point (0.01) below
> R1's.

The rule is unchanged. Candidates are R1 to R5. The seed repeat of R1 is excluded: it
exists to measure noise, and choosing the better of two seeds would be selection on
chance.

The numbers are those of the row that `scripts/train_run.py` appends to `results.csv`:
`best.pt` of the run, validated with `split="val"` at the run's own image size. The test
split is not read by any script here and plays no part in the choice.

Each setting was run once, with seed 0. Two runs that differ only in seed can differ by
a point of AP or more, so small differences between runs may be chance. The only repeat
with another seed is the one of R1 (seed 1).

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

R5, measured the same way on 29 December 2026 after R1 to R4: 0.153 s per iteration at
1280 px with batch 4, 3,592 iterations per full epoch, an estimated 600 s per epoch with
validation and about 4.3 hours for 26 epochs. PyTorch peak memory 3,012 MB. The trial included a full validation pass at
the in-training validation batch (8, twice the training batch).

In the smoke tests of R1 to R4 ball AP50 was 0.000 to 0.052 and player AP50 0.86 to 0.90 after one
epoch on a tenth of the data.

## R0, the pretrained model without training

A COCO model has 80 classes (person 0, sports ball 32), so it cannot be validated
against `configs/h250.yaml` (0 ball, 1 player). `scripts/make_coco_id_labels.py` writes
a copy of the validation labels with player as 0 and ball as 32, under `data/coco_ids/`
(outside git), and `scripts/eval_r0.py` validates the same `yolo26n.pt` on it with
`classes=[0, 32]`, 640 px, `split="val"`.

`configs/coco_ids.yaml` (in git, written by that script) also has a `test` entry. It is
valid only after `python scripts/make_coco_id_labels.py --split test`, which belongs to
the final evaluation and has not been run. Until `data/coco_ids/test/images` exists,
Ultralytics resolves the entry to a wrong folder instead of failing, so code that uses
it must call `require_split("test")` from that script first.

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
- `git_commit` column: for R0 to R4 it is HEAD when the row was written (R1 started
  under `d060450` and shows `581380e`; no file that training loads differs between the
  two). For runs after R4 it is the commit the run started under.
- `logs/gpu_history.csv` (not in git): GPU memory of the training process, appended
  every 20 seconds while the queue runs. Added after two unexplained out-of-memory errors.
- Pause: creating the file `logs/PAUSE` stops the running training after the epoch it
  is in and frees the GPU; deleting the file resumes it from `last.pt`. Pauses and
  resumes are noted with their times in `docs/agent-log/gpu-queue.md` and in the
  `status` column.
- `docs/runs/<run_id>/`: the evidence that is in git, copied by
  `scripts/export_run_evidence.py` after a run: `args.yaml`, the per-epoch `epochs.csv`,
  `final_validation.json` (per-class metrics, optimizer line, batch really used,
  resumes), the run's rows of `results.csv` and its log without progress bars. Absolute
  paths are replaced by repository-relative ones, and the export fails if one remains.
- `docs/agent-log/gpu-queue.md`: queue table, rewritten by `scripts/run_queue.py`.
- `runs/`: weights and Ultralytics outputs, not in git. `plots: false`, so no training
  mosaics or curve images are written; images are git-ignored in any case.
