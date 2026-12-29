# T2 handoff: training and tuning

_Edited after delivery, see `REDACTIONS.md`._

- **Date:** 29 December 2026. Times are UTC.
- **Role:** implementer. Not audited yet. Nothing here is accepted until an auditor,
  starting from a fresh context, has checked it.
- **Commits (local, not pushed):** `d060450` (configs, scripts), `3d75914` (evidence
  export, R4 label), `581380e` (head and NMS settings in the evidence), and the commit
  that contains this file (results, evidence, handoff).
- **Not touched:** the test split. No script of this task reads it, and R5 (1280 px) was
  not run.

## Result in one table

Validation split of SoccerNet_v3_H250: 55 matches, 2,726 images (`DATA.md`), 36,834
player boxes and 2,205 ball boxes (the `Instances` column of the final validation table in
each `docs/runs/<run_id>/train_log.txt`). Every number is from `results.csv`; the row
number is the line in that file (line 1 is the header).

| Run | Line | Image size | Batch used | Player AP50 | Player AP50-95 | Ball AP50 | Ball AP50-95 | Best epoch | Training minutes | PyTorch peak MB | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 pretrained, no training | 2 | 640 | 16 | 0.8680 | 0.5790 | 0.1869 | 0.0842 | none | 0.0 | 376 | done |
| R1 baseline | 3 | 640 | 16 | 0.9695 | 0.7176 | 0.4512 | 0.2047 | 26 of 26 | 60.9 | 2,644 | done |
| R2 960 px with batch 8, first attempt | 4 | 960 | 8 | none | none | none | none | 10 of 10 | 51.7 | 3,126 | failed: CUDA out of memory |
| R2 960 px with batch 8 | 5 | 960 | 8 | 0.9775 | 0.7410 | 0.5675 | 0.2740 | 25 of 26 | 133.1 | 3,160 | done; resumed once at 05:02:19 after epoch 10 |
| R3 lr0 0.0003 | 6 | 640 | 16 | 0.9673 | 0.7118 | 0.4077 | 0.1787 | 24 of 26 | 64.1 | 2,644 | done |
| R4 augmentation bundle (scale 0.9 and mixup 0.1) | 7 | 640 | 16 | 0.9680 | 0.7139 | 0.4277 | 0.1920 | 26 of 26 | 64.7 | 2,944 | done |

The 133.1 minutes of line 5 include the 51.7 minutes of the failed attempt in line 4.

## Winner by the rule fixed beforehand

The rule (`configs/runs/README.md`, committed in `d060450` before any run started): the
highest validation ball AP50 among the runs whose validation player AP50 is no more than
one point (0.01) below R1's.

- R1 player AP50 is 0.9695, so the floor is 0.9595. R2 (0.9775), R3 (0.9673) and R4
  (0.9680) are all above it.
- Ball AP50: R2 0.5675, R1 0.4512, R4 0.4277, R3 0.4077.
- **Winner: R2, 960 px with batch 8** (`configs/runs/r2_960.yaml`,
  `runs/r2_960/weights/best.pt`, SHA-256
  `3801a8147016ef9aacc7b8cc13e5a34fe5d801c12d10064e46b4f7564bbe8e41`; the weights are
  not in git).

What the comparison does and does not show:

- R2 differs from R1 in image size and in batch (8 instead of 16). The gain cannot be
  assigned to image size alone.
- R3 and R4 are below R1 on ball AP50 by 0.044 and 0.024. Each setting was run once with
  seed 0, so differences of this size may be chance. No repeat with another seed was run.
- R4 changed two settings together; its result cannot be split between scale and mixup.
- R0 scores COCO "person" as player. COCO person also finds crowd and staff, so the R0
  player figures are partly a difference in definition.
- Nothing looked too good: ball AP50 stays far below player AP50 in every run, so no
  extra leakage check was run for this task. The split checks of T1 were not rerun here.

## What was built

| Path | What it is |
|---|---|
| `configs/runs/r1_baseline.yaml`, `r2_960.yaml`, `r3_lr.yaml`, `r4_aug.yaml` | One full set of training arguments per run; training starts from the file |
| `configs/runs/queue.yaml` | Order of the queue |
| `configs/runs/README.md` | Differences per run, winner rule, timing, R0 method, weights source and hash |
| `scripts/train_run.py` | Trains from a config, resumes from `last.pt`, validates `best.pt` with `split="val"`, appends the row |
| `scripts/run_queue.py` | Runs the queue one job at a time, with lock file, GPU check, watchdog, resume and keep-awake |
| `scripts/queue_status.py` | Prints the queue state |
| `scripts/make_coco_id_labels.py`, `scripts/eval_r0.py` | COCO-id copy of the validation labels and the R0 row |
| `scripts/export_run_evidence.py` | Copies a run's text evidence to `docs/runs/<run_id>/` with paths cleaned |
| `scripts/common_t2.py` | Shared helpers (row writing, commit, manifest hash) |
| `tests/test_run_configs.py`, `tests/test_export_run_evidence.py` | Config differences and path cleaning |
| `results.csv` | One row per run or failed attempt, written only by the scripts |
| `docs/agent-log/gpu-queue.md` | Queue table and interruption notes, written by `run_queue.py` |
| `docs/runs/<run_id>/` | `args.yaml`, `epochs.csv`, `final_validation.json`, `results_rows.csv`, `train_log.txt` for R0 to R4 |

## Claims and where to check them

| Claim | File and place |
|---|---|
| Per-class AP of each run | `results.csv` lines 2 to 7; same values with full precision in `docs/runs/<run_id>/final_validation.json`, key `per_class` |
| The validation table each row came from | Last table in `docs/runs/<run_id>/train_log.txt` |
| R1 to R4 differ only in the declared keys | `tests/test_run_configs.py`; trained arguments in `docs/runs/<run_id>/args.yaml` |
| The optimizer honoured `lr0` | `optimizer` column of `results.csv`: `AdamW(lr=0.001, ...)` for R1, R2, R4 and `AdamW(lr=0.0003, ...)` for R3; same line in each `train_log.txt` |
| Same epochs for all, no early stop | `epochs: 26`, `patience: 26` in each config; 26 rows in each `docs/runs/<run_id>/epochs.csv` |
| Batch really used | `batch` column of `results.csv`; `batch_used` in `final_validation.json` (16, 8, 16, 16) |
| Best epoch | `best_epoch` column; highest `metrics/mAP50-95(B)` in `epochs.csv` is at epoch 26, 25, 24, 26 for R1 to R4 |
| R2 was interrupted and resumed once | `results.csv` lines 4 and 5; `docs/agent-log/gpu-queue.md` notes; `docs/runs/r2_960/train_log.txt` lines 169 to 210; `resume_times` in its `final_validation.json` |
| Queue times | `docs/agent-log/gpu-queue.md`: 03:00:33 to 08:34:44 |
| Data version | `data_manifest_sha256` column equals the SHA-256 of `data_manifest/manifest.csv`, `4bac97c2...e5e9ec` |
| Winner rule fixed before the runs | `configs/runs/README.md` in commit `d060450`; queue start 03:00:33 in `gpu-queue.md` |
| Starting weights | `configs/runs/README.md`: `yolo26n.pt`, SHA-256 `9b09cc8b...a8ad4fef` |

SHA-256 of `runs/<run_id>/weights/best.pt` on the training machine (not in git):

| Run | SHA-256 |
|---|---|
| R1 | `205cff32fd2fae7a6123959879134aba483d22b2ef612537b400af30e1b0bf39` |
| R2 | `3801a8147016ef9aacc7b8cc13e5a34fe5d801c12d10064e46b4f7564bbe8e41` |
| R3 | `51054af3fc0caed6745e221a684894b21de079d4a4b11f7cf283c3489c81e062` |
| R4 | `cd636cbc93358c8603f0342283612c47e0feebf9438593a435175d9a4a28dbbd` |

## Validation settings and detection head

All numbers above come from the **ordinary (one-to-many) head with external NMS**, not
from the NMS-free head of YOLO26.

- In Ultralytics 8.4.265 as installed, the NMS-free head is selected only when
  `nms=False` is passed: `engine/validator.py` line 254
  (`model.end2end = self.args.nms is False`, validation during training) and line 279
  (`end2end=self.args.nms is False`, standalone validation); `engine/predictor.py` line
  661 has the same expression for prediction.
- `scripts/train_run.py` and `scripts/eval_r0.py` pass no `nms`, `conf`, `iou` or
  `max_det`. Each `docs/runs/<run_id>/args.yaml` has `nms: null`, `conf: null`,
  `iou: null`. `max_det` is `null` for R1, R3 and R4 and `300` for R2: the resume rewrote
  R2's `args.yaml` from the checkpoint, where the validator had already filled in its
  default.
- Validation therefore used the defaults: confidence 0.001, NMS IoU 0.7, at most 300
  detections per image (`engine/validator.py` lines 155 to 158,
  `models/yolo/detect/val.py` lines 70 to 71). These values are read from the source,
  not read back from the validator object. No log contains the message with which
  Ultralytics raises `max_det`.
- Prediction defaults differ (confidence 0.25, IoU 0.5 according to `cfg/default.yaml`,
  1,000 detections). Thresholds for video must be chosen on validation with the same
  head; nothing of that was done in this task.
- The same block is in every `final_validation.json` under `validation_settings`, and
  `export_run_evidence.py` refuses a run whose `args.yaml` sets other values.

## How to check from a clean checkout

Without GPU or data:

```
python -m pip install pytest==8.3.4
python -m pytest -q
```

`tests/test_run_configs.py` is skipped where Ultralytics is not installed (as in CI); it
runs in the pinned environment. On the training machine all 22 tests passed before the
commit that contains this file.

With the data (`DATA.md`), the pinned environment and a GPU, from the project root:

```
python scripts/make_coco_id_labels.py
python scripts/eval_r0.py
python scripts/train_run.py configs/runs/r1_baseline.yaml --smoke
python scripts/run_queue.py --dry-run
python scripts/export_run_evidence.py --all
```

`eval_r0.py` and a full `run_queue.py` append rows to `results.csv`; rows are never
edited by hand. `yolo26n.pt` must be in `weights/` (source and hash in
`configs/runs/README.md`).

## Not done or uncertain

- **Two CUDA out-of-memory errors, cause unknown.** One in a stop-and-resume test before
  the queue (02:45, a 640 px test run, PyTorch at 2.6 GB) and one in R2 (about 04:58,
  PyTorch peak 3,126 MB). Both happened inside a validation pass, at the same source
  line (`engine/validator.py` lines 337 to 338), with the 8 GB card far from full at the
  nearest measurement. What caused them cannot be told from the logs. Both times the process did not exit after writing its failed row, also with
  the hard exit added after the first case; the queue's watchdog stopped it.
- **R2 was resumed once**, at 05:02:19 from `last.pt` after epoch 10. Epoch 11 had been
  trained but not validated when the error came, and was trained again after the resume.
  A resumed run is not bit-identical to an uninterrupted one.
- **One run per setting, seed 0.** No repeat. Small differences may be chance.
- **`git_commit` column.** It holds HEAD at the time the row was written. R0 shows
  `d060450`. R1 to R4 show `581380e`, although R1 started under `d060450` and R2 to R4
  under `581380e`. Between the two commits only the evidence export script, its test,
  the R4 label text, README text and `.gitignore` changed; no training argument and no
  file that `train_run.py` loads.
- **Best epoch equals the last epoch for R1 and R4** (26 of 26), and is 25 and 24 of 26
  for R2 and R3. The runs were still improving, or had only just stopped improving,
  when they ended. Longer training would probably raise all figures; the comparison is
  at 26 epochs.
- **Model selection uses validation twice.** Ultralytics picks `best.pt` by validation
  fitness, and the winner is chosen on the same split. The reported validation figures
  are therefore optimistic for unseen data; the test split is what measures that.
- **Logs are git-ignored** (`logs/`), because they contain absolute paths of the
  training machine. What is in git is the cleaned copy in `docs/runs/`.
  `logs/queue_status.json` and the smoke-test outputs (`runs/smoke/`) are not in git,
  so the timing and memory figures in `configs/runs/README.md` cannot be checked from
  the repository alone.
- **PyYAML and pytest are not in the pinned environment.** The scripts read YAML with
  the parser inside Ultralytics. pytest was run from a temporary folder outside the
  environment.
- **Weights download.** `yolo26n.pt` was fetched from the official release.
- [removed: a detail of the training machine]
- **Peak memory** is `torch.cuda.max_memory_reserved` of the training process, not the
  GPU total. After a resume it covers both attempts.
- **Precision and recall** printed in the logs are at the confidence that Ultralytics
  picks on the validation split; they are not reported here. Per-class thresholds are
  not chosen yet.
- **Box counts of val** (36,834 and 2,205) come from the validation table printed by
  Ultralytics, not from a counting script in `data_manifest/`.
- **Not run:** R5, any test-split evaluation, a second seed, IoU 0.3 ball matching.
