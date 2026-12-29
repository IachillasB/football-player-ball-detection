# T2 audit, round 1

_Edited after delivery, see `REDACTIONS.md`._

**Verdict: accepted.** No required fixes.

- **Commit audited:** `7ba59d2` on `main` (with `d060450`, `3d75914`, `581380e` before it).
  Bundle `handoff/T2-training.bundle`, SHA-256
  `31f75dd13441959b9b89f171d0ef71265d85f0d8fef6730f50875bafbd2ba005` (recomputed, matches);
  `git bundle verify` reports a complete history with `main` at `7ba59d2`.
- **Date:** 29 December 2026, 08:38 to 09:15 UTC.
- **Role:** auditor, fresh context. I did not build any part of T2 and did not read the
  implementer's conversation. Nothing in the audited files was changed, committed, pushed
  or switched. `<scratch>` below is the auditor's temporary folder outside the repository.
- **Test split:** not opened. Only file names of label caches were listed (check 12).
- **GPU:** used for one validation of R2 `best.pt`, finished at 08:55. No process of the
  auditor is left on the GPU. It is free for the speed benchmark.

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Plan acceptance for T2: every run repeatable from its config | pass, without retraining | Each run has one config under `configs/runs/`; `scripts/train_run.py` passes `train:` to Ultralytics unchanged. `args.yaml` saved with R1, R3 and R4 differs from R1's only in the declared keys (`lr0`; `scale` and `mixup`); R2's differs in `imgsz`, `batch` and the three keys a resume rewrites (`model`, `resume`, `max_det: 300`). No run was retrained by the auditor (see "Not checked"). |
| 2 | `results.csv` matches the raw run files | pass | For R1 to R4, `runs/<run>/val_best.json` rounds to the row's four AP values; `run_state.json` gives the same epochs, best epoch, batch, minutes (seconds / 60) and peak memory. |
| 3 | `results.csv` matches the raw logs | pass | Final validation table of `logs/<run>.log` for R0 to R4 agrees with each row to the 3 digits the log prints (R2: ball 0.568 / 0.274, player 0.977 / 0.741). The optimizer line in each log is the one in the row (`lr=0.0003` for R3, `lr=0.001` for the rest). |
| 4 | Committed evidence equals the raw files | pass | `python scripts/export_run_evidence.py <run> --out <scratch>/evidence/<run>` for all five runs, then `diff -r` against `docs/runs/<run>`: identical. `epochs.csv` equals the Ultralytics `results.csv` of each run; `args.yaml` differs only in the cleaned paths. |
| 5 | Weights hashes | pass | SHA-256 of the four `best.pt` files, of `weights/yolo26n.pt` and of `data_manifest/manifest.csv` recomputed; all equal the handoff, `configs/runs/README.md` and the `data_manifest_sha256` column. |
| 6 | R2 validation reproduced from `best.pt` | pass, exact | One standalone validation on the GPU: `split="val"`, 960 px, batch 8, 8 workers, no `nms`, `conf`, `iou` or `max_det` passed, `YOLO_CONFIG_DIR` set to the project's `.ultralytics`, output to `<scratch>`. Result: ball AP50 0.5675260488812721, AP50-95 0.27401777461375304; player AP50 0.9774978024981442, AP50-95 0.741018408155007. These are the values in `docs/runs/r2_960/final_validation.json` to the last digit. |
| 7 | Winner rule fixed beforehand | pass | The rule text is in `configs/runs/README.md` at commit `d060450`, committed 02:59:21. `logs/queue.log` shows the queue started at 03:00:33 at that commit. Later edits to that README changed the wording on seeds and the R4 description, not the rule. |
| 8 | Winner follows from the rule | pass | Floor 0.9695 - 0.01 = 0.9595; R2, R3, R4 pass it. Ball AP50: R2 0.5675, R1 0.4512, R4 0.4277, R3 0.4077. R2 wins. |
| 9 | Selection used validation only | pass | `train_run.py` validates with `split="val"`; no script names the test split in a call; `configs/h250.yaml` points `val` at the `valid` folder; logs say "2726 val images" (DATA.md: val 2,726). |
| 10 | Test split unread | pass, as far as it can be shown | Label caches exist only under `train`, `valid` and `data/coco_ids/valid`; Ultralytics writes one for every split it loads, and none exists for `test`. No raw log mentions the test folder. |
| 11 | R2 interruption disclosed | pass | Failed attempt has its own row (`results.csv` line 4); the final row says "resumed 1 time(s): 2026-12-29 05:02:19 after epoch 10"; `gpu-queue.md` has both notes; `docs/runs/r2_960/train_log.txt` lines 142 to 210 hold the traceback and the restart; the handoff describes it. |
| 12 | Resumed R2 run is sound | pass | Error raised inside validation after epoch 11's training (`trainer.py` 674, `validator.py` 337). `last.pt` was from epoch 10; the log says "Resuming training ... from epoch 11 to 26". `epochs.csv` has 26 rows, epochs 1 to 26 once each; the learning rate continues in equal steps across the resume (0.000657 at epoch 10, 0.000619 at 11); mosaic closes once, 10 epochs before the end; optimizer line is the same in both attempts; batch stayed 8. The resume policy (up to 3 resumes from `last.pt`) was in `run_queue.py` at `d060450`, before any run, and that file did not change afterwards. |
| 13 | Best epoch | pass | Highest `metrics/mAP50-95(B)` in each `epochs.csv` is at epoch 26, 25, 24, 26 for R1 to R4. |
| 14 | Compared runs differ in the declared keys only | pass | `tests/test_run_configs.py` passes; `diff` of the saved `args.yaml` files (check 1). Scripts and configs that training loads did not change between `d060450` and `7ba59d2` except the label text of `r4_aug.yaml`. |
| 15 | Failed runs are in the table | pass | Line 4 of `results.csv`. The earlier stop-and-resume test and the smoke runs are disclosed as tests and write to `runs/smoke/`. |
| 16 | Validation head and NMS settings as stated | pass | Lines cited in the handoff exist in the installed Ultralytics 8.4.265 (`validator.py` 155 to 158, 254, 279, 337 to 338; `detect/val.py` 70 to 71; `predictor.py` 661). The exact reproduction in check 6 used the same defaults. |
| 17 | Tests | pass | Clone of the bundle in `<scratch>`, `python -m pytest -q` with the project environment and pytest 8.3.4 from outside it: 22 passed. |
| 18 | Tests can fail | pass | In the clone, `mosaic: 0.9` put into `r3_lr.yaml`: `test_only_declared_keys_differ[r3_lr]` failed. Undone. |
| 19 | Conclusions are honest | pass | The handoff and `configs/runs/README.md` call R2 "960 px with batch 8" and say the gain cannot be assigned to image size alone; say each setting ran once with seed 0 and that the R3 and R4 gaps may be chance; say R4 changed two settings; say validation was used twice and the figures are optimistic. The root `README.md` still says there are no results. No claim was found that is stronger than its evidence. |
| 20 | Safe for a public repository | pass | Every commit in the bundle searched: no user-folder name, personal name, e-mail address other than the GitHub no-reply address of the author, drive-letter or home-folder path, key or token pattern, IP address, host name, or private names. Tracked files are text only (csv, json, md, py, txt, yaml, yml); no weights, images, video or archives. `docs/runs/*/train_log.txt` shows paths as `./...`. The four T2 commit messages contain no such detail. One older commit message has a session link (suggestion 4). |

## Problems

None that blocks acceptance.

## Required fixes

None.

## Suggestions

1. **Count of tuning runs against the plan.** The plan's "Done means" asks for a baseline
   and at least four tuning runs. The table has a baseline and three (R2, R3, R4); R0 is
   not trained and R5 was not run. The plan's own experiment list makes R5 optional, so
   this is for the coordinator and the owner to settle, not a T2 defect. A second-seed
   repeat of R1 would be the most useful fourth run, because it would also measure the
   noise that the R3 and R4 conclusions depend on.
2. **`git_commit` column.** R1's row shows `581380e`, but the queue started R1 at
   `d060450` (`logs/queue.log`, not in git). The handoff says so and no training file
   differs between the two commits, so nothing is wrong with the result. A reader of
   `results.csv` alone cannot see this; a line in `configs/runs/README.md`, or recording
   the commit at the start of a run in future, would close it.
3. **R2 minutes.** The 133.1 minutes count the 10 logged epochs of the first attempt plus
   the resumed part. The training of epoch 11 that was lost (about 5 minutes) is not in
   it; the queue's wall-clock time for R2 was 142 minutes. Worth one sentence where
   training time is reported.
4. **Session link in an older commit message.** Commit `ddf5a58` (before T2) ends with a
   `Claude-Session:` link. It is not a key and opens only for the owner, but it will be
   visible in a public history. Removing it means rewriting history, so decide before the
   first push.
5. [removed: a detail of the training machine]
6. **R4 against "change one thing per run".** R4 changes two settings. It is labelled as a
   bundle everywhere, which is honest; the README should keep that label.

## Not checked, and why

- **Retraining from a config.** No run was trained again; 1 to 2.4 hours each. What was
  done instead: validation rerun from the saved R2 weights, and the saved arguments, logs
  and per-epoch files compared with the configs.
- **R0, R1, R3 and R4 were not re-validated on the GPU.** Only R2 was, as asked. Their
  rows were checked against `val_best.json` and the raw logs.
- **Smoke-run timings and memory figures** in `configs/runs/README.md` (planning figures,
  not results).
- **The cause of the two out-of-memory errors.** The handoff says it is unknown; the logs
  do not settle it. The auditor's validation of R2 peaked at 464 MB reserved by PyTorch.
- **Leakage between splits.** Not rerun here; it was the subject of the T1 audits. The
  manifest hash in every row equals the audited manifest.
- **The test split**, by instruction.
- **`data/clip_117093`**, left alone by instruction.

## Note on the auditor's own run

The first start of the auditor's validation script hung because the script lacked the
`if __name__ == "__main__"` guard that Windows needs for data-loader workers. It was the
auditor's script, not project code; the auditor stopped its own two processes, fixed the
script and ran it once more. Nothing was written inside the repository.
