# T2 audit, round 2 (R5, the seed repeat and the COCO-id label script)

_Edited after delivery, see `REDACTIONS.md`._

**Verdict: accepted.** No required fixes.

- **Commits audited:** `ecac40a`, `8586d3d`, `14f92ad` and `a83f321` on `main`, on top of
  the accepted `7ba59d2`. Bundle `handoff/T2-training-2.bundle`, SHA-256
  `48130ca7dff711a4e2b2c357c9e22c7c3eb1af7d4bebd9db8f69af65fdd8a4eb` (recomputed,
  matches), `main` at `a83f321`.
- **Date:** 29 December 2026, 15:12 to 15:50 UTC.
- **Role:** auditor. I did not build any part of this work and did not read the
  implementer's conversation. No tracked file was changed; nothing was committed, pushed
  or switched. `<scratch>` is the auditor's temporary folder outside the repository.
- **Test split:** not opened. `--split test` was not run. No test image or label was read.
- **GPU:** two short jobs, one at a time, each under a time limit: the validation of R5
  `best.pt` and `eval_r0.py --check`. Both ended normally. No process of the auditor is
  left. **The GPU is free.**

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | R5 and seed-repeat rows match the raw run files | pass | `runs/<run>/val_best.json` rounds to the four AP values of `results.csv` lines 10 and 11; `run_state.json` gives the same epochs, best epoch (26, 26), batch (4, 16), minutes (15,759.9 s and 3,832.2 s) and peak memory. |
| 2 | Rows match the raw logs | pass | Final table of `logs/r5_1280.log`: ball 0.633 / 0.315, player 0.98 / 0.749; of `logs/r1_seed1.log`: ball 0.454 / 0.202, player 0.969 / 0.718. Same 2,726 images, 36,834 and 2,205 boxes. Optimizer line `AdamW(lr=0.001, ...)` in every attempt. |
| 3 | Committed evidence equals the raw files | pass | `export_run_evidence.py <run> --out <scratch>/...` for both runs, `diff -r` against `docs/runs/<run>`: identical. |
| 4 | Weights and manifest hashes | pass | SHA-256 of both `best.pt` files and of the manifest recomputed; equal to the handoff and the `data_manifest_sha256` column. |
| 5 | R5 validation reproduced from `best.pt` | pass, exact | Standalone validation, `split="val"`, 1280 px, batch 4, 8 workers, no `nms`, `conf`, `iou` or `max_det` passed, output to `<scratch>`: ball AP50 0.6331675354031222, AP50-95 0.31520141013540615; player AP50 0.9796984228825237, AP50-95 0.748849896080978. Equal to `docs/runs/r5_1280/final_validation.json` to the last digit. |
| 6 | Winner rule unchanged and fixed before R5 | pass | The quoted rule in `configs/runs/README.md` is the same text as in `d060450`. The sentence that names R1 to R5 as candidates and excludes the seed repeat is in `ecac40a`, committed 09:13:24; `logs/queue.log` shows the queue started at that commit at 09:13:28. |
| 7 | Winner follows from the rule | pass | Floor 0.9595; R5 player AP50 0.9797. Ball AP50: R5 0.6332, R2 0.5675, R1 0.4512, R4 0.4277, R3 0.4077. The seed repeat (0.4539) would not have won in any case. |
| 8 | R5 added after results were seen: disclosed | pass | Stated in the config header, `configs/runs/README.md`, the commit message of `ecac40a` and the handoff, with the consequence (validation looked at once more; only the test split checks it). |
| 9 | R5's two failures and resumes reported | pass | `results.csv` lines 8 and 9 are the failed attempts, line 10 says "resumed 2 time(s)" with both times; `gpu-queue.md` has four notes; `docs/runs/r5_1280/train_log.txt` holds both tracebacks (the first in validation, `validator.py` 337; the second in training, `trainer.py` 575) and both restarts. |
| 10 | Resumed R5 run is sound | pass | Log: "Resuming ... from epoch 11" and "from epoch 14". `epochs.csv` has epochs 1 to 26 once each; the learning rate falls in equal steps across both resumes; mosaic closes once; batch stayed 4 (the batch-2 restart was not used); arguments saved with the run differ from R1's in `imgsz`, `batch` and the three keys a resume rewrites. |
| 11 | Seed repeat differs from R1 in the seed only, uninterrupted | pass | Saved `args.yaml` differs from R1's in `seed`, `name` and `save_dir` only; `resumed: 0`; one attempt in the log. |
| 12 | Seed table arithmetic | pass | Recomputed from full precision: -0.0009, +0.0006, +0.0027, -0.0026. |
| 13 | Text claims no more than one seed pair supports | pass | The handoff calls it "one pair of seeds ... not a spread", says the R3 and R4 gaps are "less likely" chance "but one pair cannot rule it out", and says the noise at 1280 px with batch 4 is not known. `configs/runs/README.md` keeps "small differences between runs may be chance". No statement of a standard deviation, an interval or significance was found. |
| 14 | Out-of-memory account | pass | Times and phases agree with the logs. `logs/gpu_history.csv` (not in git) around both R5 errors: memory use flat and far below the card's size while training ran, training process 3,121 and 3,243 MB, as stated (figures removed: [removed: a detail of the training machine]). The handoff says the cause is unknown; the logs do not say more. |
| 15 | Label script changes only the class id | pass | `convert()` run by the auditor on the real validation split into a temporary folder: 2,726 images, 2,726 label files, 36,834 person and 2,205 sports ball boxes; no label line differs from its source in anything but the first field (1 to 0, 0 to 32). The existing `data/coco_ids/valid` gives the same result. |
| 16 | Label script keeps the image names | pass | Sorted file names of source and copy are equal, for the fresh copy and the existing one. |
| 17 | Images are linked safely on Windows | pass | All 2,726 images in the copy are hard links to the source files (`os.path.samefile`), none was copied. Source folders had the same names, sizes and modification times after the run. After the temporary copy was deleted, all 2,726 source images were still there. Labels are written as new files, never through a link. A copy is the fallback when a link fails. |
| 18 | Where the script writes | pass, with a note | `data/coco_ids/<split>/` and `configs/coco_ids.yaml`. The yaml is a tracked file, so "only under data/" is not literally true; the bytes it writes are identical to the committed file (checked), and the repository stores files byte for byte, so a clean checkout stays clean. |
| 19 | Test entry of `configs/coco_ids.yaml` | pass | Path resolution only, nothing opened: `val` resolves to `data/coco_ids/valid/images`; `test` resolves to `configs/data/coco_ids/test/images`, which does not exist, so it cannot fall on the real test folder by accident. The warning in the yaml and the handoff describes this correctly. `require_split("test")` stops when the folder is missing (test and code). |
| 20 | Test split from the code | pass | For `--split test` the script reads the names in the test image folder, links the images without opening them, reads each label file to replace the first field, and prints file counts only. It stops with the label file's name on an unknown class id. This path was exercised only on made-up files (the project test) and on validation (checks 15 to 17); see "Not checked". |
| 21 | R0 through the committed yaml | pass | `python scripts/eval_r0.py --check`: player 0.8680403991838619 / 0.5789704531589692, ball 0.18685778050135202 / 0.08423951837219121, "check against results.csv: identical". Nothing appended. |
| 22 | Test split unread | pass, as far as it can be shown | Label caches exist only for `train`, `valid` and `data/coco_ids/valid`; `data/coco_ids/test` does not exist. |
| 23 | Tests | pass | Clone of the bundle in `<scratch>`: 31 passed. |
| 24 | Tests can fail | pass | Ball id changed to 31 in the script: three tests failed. `mosaic: 0.9` put into `r5_1280.yaml`: `test_only_declared_keys_differ[r5_1280]` failed. Both undone. |
| 25 | First audit report copied unchanged | pass | `docs/agent-log/T2-audit-1.md` in `ecac40a` is identical to the delivered report. |
| 26 | Safe for a public repository | pass | The four commits and their trees searched: no user-folder or personal name, no e-mail address other than the author's GitHub no-reply address, no drive-letter or home-folder path, no key or token pattern, no host name, no session link, no name of a program running on the machine. New files are text only (csv, json, md, py, txt, yaml); no weights, images or video. The four commit messages are clean. `logs/gpu_history.csv`, which does hold program names, is not tracked. |

## Problems

None that blocks acceptance.

## Required fixes

None.

## Suggestions

1. **Wording of what the label script writes.** Its docstring already says it rewrites
   `configs/coco_ids.yaml`; any text that says it writes "only under `data/`" should add
   the yaml. Because the yaml is rewritten in step 4 of the test procedure, the check
   for uncommitted files in that procedure depends on the output staying byte-identical.
   It is today.
2. **Hard links mean one file with two names.** Nothing in the project writes to an
   image, and deleting `data/coco_ids` is safe (shown in check 17). A tool that edits an
   image in place under `data/coco_ids` would change the source as well. One sentence in
   `DATA.md` or the script would warn a later reader.
3. **Existing targets are trusted.** `convert()` skips an image name that already exists
   in the copy without comparing it, and does not remove files that are no longer in the
   source. This cannot matter for a first run on test; the rehearsal in the test
   procedure compares the image names of the two test folders.
4. **Seed noise in the README.** When the README reports it, keep the handoff's wording:
   one observed difference between two seeds at 640 px (ball AP50 0.003), not a measured
   spread, and nothing known at 1280 px. The gap between R5 and R2 (0.066) rests on one
   run each.
5. **The out-of-memory errors stay unexplained.** Four in one day with the card far
   from full. The handoff lists what was not examined (driver, event log, system and shared
   memory). Worth a line in the README's limitations.

## Not checked, and why

- **`--split test` on the real test split**, by instruction. Judged from the code and
  from runs on validation and made-up data.
- **Retraining.** No run was trained again. R5 was re-validated from its weights; the
  seed repeat was checked against its raw files and log, not re-validated.
- **The pause mechanism** (`logs/PAUSE`). It was not used in R5 or the seed repeat, and
  the logs show no pause.
- **Trial timings** for R5 in `configs/runs/README.md` (planning figures, from files not
  in git).
- **The first out-of-memory error** (about 02:45): its log no longer exists, as the
  handoff says.
- **Leakage between splits:** not rerun; every row carries the manifest hash audited in
  T1.
- **Whether the public repository's history contains these commits.** Out of scope here.
