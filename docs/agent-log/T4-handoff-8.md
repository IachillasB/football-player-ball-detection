# T4 hand-off 8: the validation run on the GPU, and a test fixed for Windows

_Edited after delivery, see `REDACTIONS.md`._

Implementer: T4 thread, on the machine with the GPU (NVIDIA GeForce RTX 2060 SUPER,
8,192 MiB, Windows). Parent commit: 805142c (public main). Not pushed.
The test split was not opened: no `make_coco_id_labels.py --split test`, no
`evaluate.py test` without `--check-only`, no clip run, no `infer.py`.
`evaluate.py`, `configs/eval.json` and `configs/clip_117093.json` are unchanged.

## What was run, in this order

All with the pinned environment (torch 2.16.0+cu134, ultralytics 8.4.265,
Python 3.12.10) and `YOLO_CONFIG_DIR` set to `.ultralytics` in the repository.

| Step | What | Result |
|---|---|---|
| 0 | State before | HEAD 805142c924d8925fd6c2e4752e922af674ce1917; GPU at 0 % load ([removed: a detail of the training machine]) |
| 1 | Test fix, whole suite | 197 passed, 0 failed, 0 skipped |
| 2 | A frozen model process on Windows | stopped 60.4 s after the freeze, restarted by itself, run finished |
| 3 | Memory at imgsz 6464 | exit 0, within the budget: peak reserved 1,592 MB of 5,632 |
| 4 | `evaluate.py val --config configs/eval.json` | finished at the first try, no interruption, no out of memory |
| 5 | Comparison with the training records | hashes equal; AP equal to the 4 decimals except one figure of R1 (0.0001) |
| 7 | Test guard (`--check-only`) | run after this commit, on a clean tree; its result is in the report that goes with this hand-off, not in this file |

## Step 1: the test

`test_a_model_is_tried_again_after_a_hang_and_the_attempts_are_recorded` replaced
`subprocess.Popen` for everything. On Windows `kill_tree` calls `taskkill` through the
same `Popen`, so the stand-in received the `taskkill` command. The stand-in now replaces
only the command that carries `--heartbeat`; everything else goes to the real `Popen`.

- That test alone on Windows: 1 passed (3.0 s). Python process ids before and after
  were the same list: no process
  started by the test was left.
- Whole suite: `python -m pytest -q`: **197 passed** in 33 s. After `git add` of the
  files of this commit: 197 passed again (see step 6).
- pytest is not in the pinned environment. pytest 8.3.4 was installed into a temporary
  folder outside the repository and put on `PYTHONPATH`; the environment is unchanged.

## Step 2: a really hung process is stopped and restarted (freeze, not the fallback)

Done by freezing, as asked first (variant c/d, not the sleeping-child fallback e).
Config: a copy of `configs/eval.json` under `runs/eval_rehearsal/` with only
`R1_baseline`, `hang_timeout_s` 60, `max_attempts` 3, its own thresholds file and
output folder under `runs/eval_rehearsal/`. Nothing of it is committed.

| Item | Observed |
|---|---|
| Processes of the run | `evaluate.py val`: launcher of the environment and, as its child, the real interpreter. `evaluate.py _model`: again a launcher (child of the real interpreter of `val`) and the real interpreter as its child. Four processes, two per command |
| Heartbeat before the freeze | rewritten every 2 s, three different values seen at 15:30:01.8, 15:30:02.9, 15:30:04.9 |
| Freeze | `NtSuspendProcess` on the real interpreter of the model process only, returned 0, at 15:30:05.86 (UTC) |
| Supervisor | printed `R1_baseline: attempt 1 hung` |
| Frozen process and its launcher | both gone at 15:31:06.24, **60.4 s after the freeze** (checked by process id every 0.5 s) |
| Restart | a new model process (launcher and interpreter, new ids) started at 15:31:05 by itself |
| End | `R1_baseline: thresholds player 0.39, ball 0.30`, then `wrote runs/eval_rehearsal/thresholds.json and runs/eval_rehearsal/val-run/val_result.json. Commit both before the test run.` at about 15:32:40 |
| `interruptions` in that result | `[{"model": "R1_baseline", "attempt": 1, "what": "hung", "exit_code": null, "out_of_memory_in_log": false, "seconds_without_progress": 60}]` |
| Processes of the run left at the end | none |

The thresholds of the restarted run (player 0.39, ball 0.30) are the same as those of
the undisturbed run in step 4.

## Step 3: memory for the clip image size

`python scripts/run_limited.py --limit-s 600 -- python scripts/blank_pass_memory.py
--weights runs/r5_1280/weights/best.pt --width 3232 --height 640 --imgsz 6464
--budget-mb 5632 --out docs/clip-memory/imgsz_6464.json`

One attempt, exit code **0** (within the budget), about 5 s. No smaller size was
measured, because the first one is within the budget. No out-of-memory error.

| Field | Value |
|---|---|
| weights_sha256 | b01c25596c713e3cfa994f87acc9d56fdf147d22c8a1f2757d142ebe75a3776f |
| frame, imgsz, precision | 3232 x 640, 6464, 32 |
| peak_reserved_mb | 1592 |
| peak_allocated_mb | 1283 |
| budget_mb | 5632 |
| verdict | within the budget |

The clip config was not edited.

## Step 4: validation for the four models

Started detached with output to `runs/eval/val_log.txt`; GPU memory, load and time
were appended to `runs/eval/gpu_history_val.csv` every 20 s (21 samples).

| Item | Value |
|---|---|
| Start, end (UTC) | 15:33:26, 15:40:15 |
| Total duration | 409 s (6 min 49 s) |
| R5_1280 | 112 s (ended 15:35:18) |
| R2_960 | 100 s (ended 15:36:58) |
| R1_baseline | 99 s (ended 15:38:37) |
| R0_pretrained | 97 s (ended 15:40:14) |
| `interruptions` in `docs/val-run/val_result.json` | `[]` (empty) |
| "out of memory" in `runs/eval/log_val_*.txt` | not found in any of the four |
| Attempts | one per model; one run of the command, not repeated |

The durations per model are from the time of the last write of each model's part file;
the log of the command does not print times.

The command's output, complete:

    R5_1280: thresholds player 0.34, ball 0.26
    R2_960: thresholds player 0.35, ball 0.25
    R1_baseline: thresholds player 0.39, ball 0.30
    R0_pretrained: thresholds player 0.22, ball 0.20
    wrote configs/eval_thresholds.json and docs/val-run/val_result.json. Commit both before the test run.

**To know about the record:** the run was made at commit 805142c with the test fix of
step 1 not yet committed, so `val_result.json` says `"git_commit": "805142c..."` and
`"uncommitted_tracked_files": ["tests/test_evaluate.py"]`, and every entry of
`configs/eval_thresholds.json` carries `"git_commit": "805142c..."`, the parent of the
commit that holds them. `evaluate.py` and the configs were as in 805142c.

## Step 5: comparison

### Weights

| Model | weights_sha256 in `configs/eval_thresholds.json` | Training record | Equal |
|---|---|---|---|
| R5_1280 | b01c25596c713e3cfa994f87acc9d56fdf147d22c8a1f2757d142ebe75a3776f | `docs/agent-log/T2-handoff-2.md`, same hash | yes |
| R2_960 | 3801a8147016ef9aacc7b8cc13e5a34fe5d801c12d10064e46b4f7564bbe8e41 | `docs/agent-log/T2-handoff.md`, same hash | yes |
| R1_baseline | 205cff32fd2fae7a6123959879134aba483d22b2ef612537b400af30e1b0bf39 | `docs/agent-log/T2-handoff.md`, same hash | yes |
| R0_pretrained | 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef | `configs/runs/README.md`, same hash | yes |

All four also begin and end as named in the description of `configs/eval.json`.

### AP on validation (2,726 images, 55 matches, batch 4, conf 0.001)

`val_result.json` holds AP with 4 decimals; those are all its digits.

| Model | Figure | This run | results.csv | final_validation.json | Difference to results.csv |
|---|---|---|---|---|---|
| R5_1280 | player AP50 | 0.9797 | 0.9797 | 0.9796984228825237 | 0 |
| R5_1280 | player AP50-95 | 0.7488 | 0.7488 | 0.748849896080978 | 0 |
| R5_1280 | ball AP50 | 0.6332 | 0.6332 | 0.6331675354031222 | 0 |
| R5_1280 | ball AP50-95 | 0.3152 | 0.3152 | 0.31520141013540615 | 0 |
| R2_960 | player AP50 | 0.9775 | 0.9775 | 0.9774978024981442 | 0 |
| R2_960 | player AP50-95 | 0.741 | 0.7410 | 0.741018408155007 | 0 |
| R2_960 | ball AP50 | 0.5675 | 0.5675 | 0.5675260488812721 | 0 |
| R2_960 | ball AP50-95 | 0.274 | 0.2740 | 0.27401777461375304 | 0 |
| R1_baseline | player AP50 | 0.9695 | 0.9695 | 0.9695322811522356 | 0 |
| R1_baseline | player AP50-95 | 0.7176 | 0.7176 | 0.7176429640602631 | 0 |
| R1_baseline | ball AP50 | 0.4512 | 0.4512 | 0.45120168725371596 | 0 |
| R1_baseline | ball AP50-95 | **0.2046** | 0.2047 | 0.20465008152672387 | **-0.0001** |
| R0_pretrained | player AP50 | 0.868 | 0.8680 | 0.868 | 0 |
| R0_pretrained | player AP50-95 | 0.579 | 0.5790 | 0.579 | 0 |
| R0_pretrained | ball AP50 | 0.1869 | 0.1869 | 0.1869 | 0 |
| R0_pretrained | ball AP50-95 | 0.0842 | 0.0842 | 0.0842 | 0 |

- **R5 agrees with results.csv in all four figures** (same split, image size and
  batch 4). The check of the procedure, step 1, is met.
- One difference: R1 ball AP50-95, 0.2046 here against 0.2047 in results.csv. The
  training value is 0.20465008..., eight millionths above the rounding edge, and R1
  was validated at batch 16 in training and at batch 4 here. Nothing was changed to
  make it agree.
- R0's `final_validation.json` holds only the 4 decimals of its results.csv row.

### Thresholds chosen, and the counts at them (IoU 0.5, validation)

Labels: 36,834 players and 2,205 balls. Images 2,726 and matches 55 for every model.
All four models: `end2end` false, "ordinary head followed by NMS".

| Model | Class | Threshold | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| R5_1280 | player | 0.34 | 0.9693 | 0.955 | 35178 | 1115 | 1656 |
| R5_1280 | ball | 0.26 | 0.7157 | 0.6132 | 1352 | 537 | 853 |
| R2_960 | player | 0.35 | 0.967 | 0.9523 | 35078 | 1198 | 1756 |
| R2_960 | ball | 0.25 | 0.6894 | 0.5546 | 1223 | 551 | 982 |
| R1_baseline | player | 0.39 | 0.9671 | 0.9399 | 34622 | 1176 | 2212 |
| R1_baseline | ball | 0.30 | 0.6745 | 0.4426 | 976 | 471 | 1229 |
| R0_pretrained | player | 0.22 | 0.8823 | 0.797 | 29358 | 3918 | 7476 |
| R0_pretrained | ball | 0.20 | 0.4149 | 0.2068 | 456 | 643 | 1749 |

## Step 6: this commit

Holds `tests/test_evaluate.py`, `configs/eval_thresholds.json`, `docs/val-run/`,
`docs/clip-memory/` and this file. With these staged, `python -m pytest -q`:
197 passed.

## What failed or was not done

- Nothing failed. No CUDA out-of-memory error and no hang occurred by itself in any
  step; the only hang was the one made on purpose in step 2.
- So the supervisor was shown to stop a frozen process on Windows, and the four-model
  run was shown to pass undisturbed. A real out-of-memory error followed by a process
  that stays alive was not met, so that path ("ended failed", then stopped after the
  grace time) is still covered by the tests only.
- Step 7 (test guard) and step 8 (bundle) come after this commit and are not in it.
- The step 2 of the procedure (copy R5's thresholds into `configs/clip_117093.json`)
  was not part of this task and was not done.
- pytest ran from outside the pinned environment (see step 1).
- Per-process GPU memory was not recorded, only the total of the card.

## Files

Committed: `tests/test_evaluate.py` (changed), `configs/eval_thresholds.json`,
`docs/val-run/val_result.json`, `docs/clip-memory/imgsz_6464.json`,
`docs/agent-log/T4-handoff-8.md` (new).

Not committed, all under the git-ignored `runs/`: `runs/eval_rehearsal/` (rehearsal
config, its log, work folder and result, two small helper scripts) and `runs/eval/`
(work folder of `val`: logs, heartbeat and part files per model, `val_log.txt`,
`gpu_history_val.csv`, the log of the memory pass and two small command files).
