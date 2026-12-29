# T2 handoff, second part: R5 (1280 px) and a seed repeat of R1

_Edited after delivery, see `REDACTIONS.md`._

- **Date:** 29 December 2026. Times are UTC.
- **Role:** implementer. Not audited yet. The first part (`T2-handoff.md`, commit
  `7ba59d2`) was audited in `T2-audit-1.md`; nothing in this second part is accepted
  until an auditor, starting from a fresh context, has checked it.
- **Commits (local, not pushed):** `ecac40a` (R5 and seed-repeat configs, pause file, GPU
  memory history), `8586d3d` (COCO-id labels for a chosen split, committed
  `configs/coco_ids.yaml`, R0 check mode), `14f92ad` (guard and warning for the test
  entry), and the commit that contains this file (results, evidence, handoff).
- **Not touched:** the test split. No test image, label or model output on test was read.
  `make_coco_id_labels.py --split test` was not run.

## Result in one table

Validation split, 2,726 images, 36,834 player boxes and 2,205 ball boxes, as in the first
part. Every number is from `results.csv`; "Line" is the line in that file.

| Run | Line | Image size | Batch used | Seed | Player AP50 | Player AP50-95 | Ball AP50 | Ball AP50-95 | Best epoch | Training minutes | PyTorch peak MB | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 pretrained, no training | 2 | 640 | 16 | none | 0.8680 | 0.5790 | 0.1869 | 0.0842 | none | 0.0 | 376 | done |
| R1 baseline | 3 | 640 | 16 | 0 | 0.9695 | 0.7176 | 0.4512 | 0.2047 | 26 of 26 | 60.9 | 2,644 | done |
| R2 960 px with batch 8, first attempt | 4 | 960 | 8 | 0 | none | none | none | none | 10 of 10 | 51.7 | 3,126 | failed: CUDA out of memory |
| R2 960 px with batch 8 | 5 | 960 | 8 | 0 | 0.9775 | 0.7410 | 0.5675 | 0.2740 | 25 of 26 | 133.1 | 3,160 | done; resumed once |
| R3 lr0 0.0003 | 6 | 640 | 16 | 0 | 0.9673 | 0.7118 | 0.4077 | 0.1787 | 24 of 26 | 64.1 | 2,644 | done |
| R4 augmentation bundle (scale 0.9 and mixup 0.1) | 7 | 640 | 16 | 0 | 0.9680 | 0.7139 | 0.4277 | 0.1920 | 26 of 26 | 64.7 | 2,944 | done |
| R5 1280 px with batch 4, first attempt | 8 | 1280 | 4 | 0 | none | none | none | none | 10 of 10 | 105.6 | 2,992 | failed: CUDA out of memory |
| R5 1280 px with batch 4, second attempt | 9 | 1280 | 4 | 0 | none | none | none | none | 13 of 13 | 138.1 | 3,114 | failed: CUDA out of memory |
| R5 1280 px with batch 4 | 10 | 1280 | 4 | 0 | 0.9797 | 0.7488 | 0.6332 | 0.3152 | 26 of 26 | 262.7 | 3,114 | done; resumed 2 times (11:13:16 after epoch 10, 11:58:53 after epoch 13) |
| R1 seed 1 (noise check, not a candidate) | 11 | 640 | 16 | 1 | 0.9687 | 0.7182 | 0.4539 | 0.2021 | 26 of 26 | 63.9 | 2,654 | done |

Training minutes of a resumed run add up the time inside training over all attempts
(line 10 includes lines 8 and 9; line 5 includes line 4). They are not wall-clock time:
by `docs/agent-log/gpu-queue.md` R2 took 142 minutes from start to end (04:02:14 to
06:24:26) and R5 took 291 minutes (09:13:28 to 14:04:28), which also covers validation,
the hangs and the waits before each resume.

## Seed-to-seed difference of the baseline

R1 (seed 0, line 3) against R1 seed 1 (line 11), same config except `seed`; full
precision in `docs/runs/r1_baseline/final_validation.json` and
`docs/runs/r1_seed1/final_validation.json`:

| Class | Metric | Seed 0 | Seed 1 | Seed 1 minus seed 0 |
|---|---|---|---|---|
| Player | AP50 | 0.9695 | 0.9687 | -0.0009 |
| Player | AP50-95 | 0.7176 | 0.7182 | +0.0006 |
| Ball | AP50 | 0.4512 | 0.4539 | +0.0027 |
| Ball | AP50-95 | 0.2047 | 0.2021 | -0.0026 |

This is one pair of seeds, so it shows the size of one seed-to-seed difference, not a
spread. Against it:

- R2 and R5 are above R1 on ball AP50 by 0.116 and 0.182, far more than 0.003.
- R3 and R4 are below R1 on ball AP50 by 0.044 and 0.024, also clearly more than this
  one difference. The first part said these "may be chance"; with this pair that is less
  likely, but one pair cannot rule it out.
- On player AP50 all differences between the 640 px runs (R1, R3, R4: at most 0.002) are
  of the same order as the seed difference (0.001).

## Winner by the rule fixed beforehand

The rule is unchanged from commit `d060450`: the highest validation ball AP50 among the
runs whose validation player AP50 is no more than one point (0.01) below R1's.
Candidates are R1 to R5; the seed repeat is excluded (`configs/runs/README.md`, written
in `ecac40a` before R5 started).

- Floor for player AP50: 0.9695 - 0.01 = 0.9595. R5 has 0.9797.
- Ball AP50: R5 0.6332, R2 0.5675, R1 0.4512, R4 0.4277, R3 0.4077.
- **Winner: R5, 1280 px with batch 4** (`configs/runs/r5_1280.yaml`,
  `runs/r5_1280/weights/best.pt`, SHA-256
  `b01c25596c713e3cfa994f87acc9d56fdf147d22c8a1f2757d142ebe75a3776f`; not in git).
  It replaces R2, the winner of the first part.

What to keep in mind about this winner:

- **R5 was added after R1 to R4 had been seen.** It was chosen because R2 had shown that
  larger images help the ball. Its win is a result of looking at validation one more
  time; only the test split measures it on unseen data.
- R5 differs from R1 in image size and in batch (4 instead of 16). The gain cannot be
  assigned to image size alone.
- R5 was interrupted twice and resumed from `last.pt`. A resumed run is not bit-identical
  to an uninterrupted one. The seed repeat was not interrupted.
- R5's best epoch is the last one (26 of 26); it was still improving when it ended.
- Cost: at 1280 px one epoch took about 10 minutes of training against 2.3 at 640 px, and
  inference at 1280 px is slower. Whether the video pipeline can afford 1280 px was not
  measured in this task.
- Nothing looked too good. Ball AP50 rises 0.451, 0.568, 0.633 for 640, 960 and 1280 px,
  each step smaller than the one before, and stays far below player AP50 (0.980). No
  extra leakage check was run. What was checked: every row has the same
  `data_manifest_sha256`, and the final validation tables of R5 and the seed repeat show
  the same 2,726 images, 36,834 player and 2,205 ball boxes as R1 to R4.

SHA-256 of the seed repeat's `runs/r1_seed1/weights/best.pt`:
`da5434f6acd1afd80436905e1dc783ed495cc155cde6f78ce2a57e00a7dc658d`.

## R0 reproduced from the committed yaml

`python scripts/eval_r0.py --check` was run at 15:10 with the GPU free, using
`configs/coco_ids.yaml`. It printed player AP50 0.8680403991838619, AP50-95
0.5789704531589692, ball AP50 0.18685778050135202, AP50-95 0.08423951837219121 and
"check against results.csv: identical". The check compares with the four-decimal values
of line 2 and appends nothing. The original R0 row was produced with the yaml that the
script used to write into the untracked data folder; the class names in both files are
the same 80 COCO names.

## What was added in this part

| Path | What it is |
|---|---|
| `configs/runs/r5_1280.yaml`, `configs/runs/r1_seed1.yaml` | The two new runs; `tests/test_run_configs.py` checks that each differs from R1 only in the declared keys |
| `configs/runs/queue.yaml` | The two runs appended; R5 with a restart at batch 2 if memory runs out before the first checkpoint (not used) |
| `configs/coco_ids.yaml` | Committed data yaml for R0, paths relative to the file, written by `make_coco_id_labels.py` |
| `scripts/make_coco_id_labels.py` | `--split valid` or `--split test`; `require_split()` refuses to continue when the split's folder is missing |
| `scripts/eval_r0.py` | Reads the committed yaml; `--check` compares a fresh validation with the R0 row |
| `scripts/gpu_history.py` | Appends GPU memory per process and the total to `logs/gpu_history.csv` every 20 seconds (not in git) |
| `scripts/run_queue.py`, `scripts/train_run.py` | Pause file `logs/PAUSE`; GPU history thread; `git_commit` of a row is now HEAD at the start of the run; resume notes say "failure" or "pause" |
| `tests/test_make_coco_id_labels.py` | Label conversion, yaml content, the guard |
| `docs/runs/r5_1280/`, `docs/runs/r1_seed1/` | Evidence for the new runs, same five files as before |
| `docs/agent-log/T2-audit-1.md` | The audit report of the first part, copied unchanged |

All 31 tests passed on the training machine before the commit that contains this file.

## Claims and where to check them

| Claim | File and place |
|---|---|
| Per-class AP of R5 and the seed repeat | `results.csv` lines 10 and 11; `per_class` in `docs/runs/r5_1280/final_validation.json` and `docs/runs/r1_seed1/final_validation.json` |
| R5's numbers come from the standalone validation of `best.pt` at batch 4 | Last table of `docs/runs/r5_1280/train_log.txt`; `batch_used: 4` in its `final_validation.json`; `scripts/train_run.py` |
| R5 failed twice and was resumed twice | `results.csv` lines 8 to 10; `docs/runs/r5_1280/train_log.txt` lines 156 to 162 and 225 to 228; `resume_times` in its `final_validation.json`; notes in `docs/agent-log/gpu-queue.md` |
| The seed repeat ran without interruption | `resumed: 0` in `docs/runs/r1_seed1/final_validation.json`; status `done` in line 11 |
| Optimizer and learning rate | `optimizer` column, lines 10 and 11: `AdamW(lr=0.001, ...)`. The failed rows 8 and 9 hold only the configured name `AdamW`; the line that Ultralytics printed in each of the three attempts is at lines 37, 196 and 262 of `docs/runs/r5_1280/train_log.txt` |
| Commit each run started from | `git_commit` column: `ecac40a` for R5, `14f92ad` for the seed repeat. Between the two only `make_coco_id_labels.py`, `eval_r0.py`, `configs/coco_ids.yaml`, their test and README text changed; nothing that `train_run.py` loads |
| Queue times | `docs/agent-log/gpu-queue.md`: 09:13:28 to 15:09:12 |
| Rule and candidates fixed before R5 ran | `configs/runs/README.md` in commit `ecac40a`; R5 start 09:13:28 |

## The four out-of-memory errors

All four have the text `torch.AcceleratorError: CUDA error: out of memory`. None was the
ordinary PyTorch message that names an allocation size.

| # | When | Run | Phase | Position | Image size, batch | PyTorch peak MB |
|---|---|---|---|---|---|---|
| 1 | about 02:45 | stop-and-resume test before the queue | final validation | not recorded | 640, 16 | about 2,600 |
| 2 | about 04:58 | R2 | validation after epoch 11 | batch 128 of 171 | 960, validation batch 16 | 3,126 |
| 3 | about 11:10 | R5 | validation after epoch 11 | batch 145 of 341 | 1280, validation batch 8 | 2,992 |
| 4 | about 11:55 | R5 | training, epoch 14 | iteration 3,540 of 3,592 | 1280, batch 4 | 3,114 |

- The log of error 1 was overwritten by the repeat of that test and is not on disk.
- Errors 1 to 3 were inside a validation pass (`engine/validator.py` lines 337 to 338).
  Error 4 was inside training (`engine/trainer.py` line 575), so validation alone does
  not explain them.
- For errors 3 and 4 `logs/gpu_history.csv` has a sample every 20 seconds. In the five
  minutes around each, memory use on the card was flat, the training
  process stayed at 3,121 MB and 3,243 MB, and the 8 GB card was far from full
  (a column of the table was removed: [removed: a detail of the training machine]). GPU load fell from 44% to 0% between 11:09:42 and 11:10:02, and from 76% to 1%
  between 11:55:22 and 11:55:42. A spike shorter than 20 seconds would not be seen.
- **The cause is unknown.** Not examined: the GPU driver,
  the system's event log, system memory and the shared GPU memory at those moments.
- Every time the process stayed alive after writing its failed row, in spite of the hard
  exit. The queue stopped it about two minutes later (`EXIT_GRACE_SECONDS`) and resumed
  from `last.pt`. For R5: stopped 11:12:10 and 11:57:48, resumed 11:13:16 and 11:58:53.
- After each of R5's two errors the interrupted epoch was trained again from the last
  checkpoint (epochs 11 and 14).
- Standalone validation at 1280 px and batch 4 completed twice without error (smoke
  trial, final validation of R5). The seed repeat at 640 px ran through without any
  error.
- The value recorded for the training process is consistent with the card's total.

## Not done or uncertain

- **Test entry of `configs/coco_ids.yaml`.** The file lists `test:
  ../data/coco_ids/test/images`. That folder does not exist, because `--split test` was
  not run. While it is missing, Ultralytics does not report an error for the entry but
  resolves it to a different, wrong folder. Anyone who evaluates R0 on test must first
  run `python scripts/make_coco_id_labels.py --split test` and call
  `require_split("test")`, which stops when the folder is missing. `eval_r0.py` itself
  only ever uses `split="val"`. The warning is also in the yaml and in
  `configs/runs/README.md`.
- **`--split test` is untested on real data.** The conversion is tested on made-up files
  in a temporary folder (`tests/test_make_coco_id_labels.py`), and `--split valid` on
  the real validation labels. The evaluation task runs `--split test` as the first step
  of its single test session.
- **Pause mechanism.** Creating `logs/PAUSE` makes the running training stop after the
  current epoch (exit code 75) and the queue wait without a process on the GPU; removing
  the file resumes. It was tested through the queue on a small trial run before R5
  started and was not used during R5 or the seed repeat. Its outputs are in `runs/smoke/`
  and `logs/`, not in git.
- **One seed pair only**, and only for the 640 px baseline. No seed repeat of R2 or R5.
  The size of seed noise at 1280 px with batch 4 is not known.
- **The old yaml** `data/coco_ids/coco_ids.yaml` from the first part is still in the
  untracked data folder. No script reads it any more.
- **`logs/gpu_history.csv` is not in git.** The figures in the table above cannot be
  checked from the repository alone.
- **Still not done:** thresholds per class, IoU 0.3 ball matching, any test-split
  evaluation, speed of the 1280 px model on video.
- Everything under "Not done or uncertain" in the first part that is not corrected here
  still applies.
