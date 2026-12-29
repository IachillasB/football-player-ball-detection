# T4 audit 10: the validation step of the evaluation

_Edited after delivery, see `REDACTIONS.md`._

**Verdict: accepted.** No required fixes.

**Is the single test session ready to run?** Yes, as far as it can be shown before the
test folder is touched: nothing in this audit stands in its way. The remaining steps of
`docs/test-procedure.md` (2, 4, 5, 6) are still to do, and two things can only be shown
in step 5; see "What is still open before the test run".

- **Commit audited:** `0bde349` on `main`, parent `805142c` (the tip of the public
  `main`, confirmed with `git ls-remote`). Bundle `handoff/T4-validation.bundle`, SHA-256
  `a152cc43786b6546d7941cd39395d93687bde451806f6cad4836c7bcd24279c8`, recomputed for the
  file on the machine and for the copy in the shared files (read back): both match.
- **Date:** 29 December 2026, 15:45 to 16:25 UTC.
- **Role:** auditor. I did not build this work and did not read the implementer's
  conversation. No tracked file was changed; nothing was committed, pushed or switched.
  `<scratch>` is the auditor's temporary folder outside the repository.
- **Test split:** not used. `--split test` and the test session were not run; no test
  image or label was opened. `--check-only` was run (it lists file names of the test
  image folder and opens nothing).
- **GPU:** three short jobs, one at a time, each under a time limit: one prediction
  pass of R5 on validation and two hang rehearsals with R1 on validation. All ended
  normally. No process of the auditor is left. **The GPU is free.**

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | R5 thresholds recomputed from a new prediction run | pass | Auditor's own script: R5 `best.pt` (hash `b01c2559...75a3776f`) on the 2,726 validation images, one image per call, 1280 px, conf 0.01, IoU 0.7, max 300 boxes, output to `<scratch>`. Auditor's own counting code (not `metrics.py`), greedy matching at IoU 0.5 against the validation labels. Ball: best F1 at 0.26; TP 1,352, FP 537, FN 853; precision 0.7157, recall 0.6132. Player at 0.34: TP 35,178, FP 1,115, FN 1,656; precision 0.9693, recall 0.9550. All equal to `docs/val-run/val_result.json`. Counts at IoU 0.3 also equal (player 35,678 / 615 / 1,156; ball 1,555 / 334 / 650). |
| 2 | The whole F1 curve of R5 | pass | With confidences rounded to 4 decimals and boxes to 2, as the project stores detections (`postprocess.map_classes`), all 91 points for player and all 91 for ball equal the recorded `f1_by_threshold`. Without that rounding 28 and 15 points differ, by 0.0001 near the chosen thresholds. |
| 3 | The rule and the grid | pass, with a note | Grid 0.05 to 0.95 in steps of 0.01 (`metrics.GRID`, 91 values in every recorded curve), per class, best F1, lowest threshold on a tie. `metrics.py`, `evaluate.py`, `postprocess.py` and `configs/eval.json` are unchanged between `805142c` and `0bde349`; `metrics.py` was last changed in `332d568`, before the run. Note: F1 is rounded to 4 decimals before it is compared. For R5 player the rounded F1 is 0.9621 at 0.34, 0.35 and 0.36, and the rule takes the lowest, 0.34. Unrounded, 0.35 is ahead by 0.00003 (0.96214 against 0.96211). This is the rule as coded beforehand, not a choice made afterwards (suggestion 1). |
| 4 | Thresholds chosen on validation only | pass | `model_step` in mode "val" reads the `val` folder of `configs/h250.yaml`; the logs of the four model processes name only `valid` label caches; no label cache exists for a test folder; the recomputation in check 1 used validation files only and gives the same counts. |
| 5 | Identical NMS settings for the four models | pass | In `val_result.json` and in `configs/eval_thresholds.json`, for R5, R2, R1 and R0: IoU 0.7, max 300 boxes, `agnostic_nms` false, precision 32, prediction conf 0.01, AP conf 0.001, AP batch 4, `end2end` false (ordinary head followed by NMS). Only the image size differs (1280, 960, 640, 640), as intended. The `detect` block and weights hash of each thresholds entry equal those of the result. |
| 6 | Figures agree with `results.csv` | pass | Compared by script: 15 of 16 AP figures equal to 4 decimals; R1 ball AP50-95 is 0.2046 against 0.2047, as reported. R1's training value is 0.20465008, and it was validated at batch 16 then and batch 4 now; R5 (batch 4 both times) agrees in all four. |
| 7 | Weights | pass | SHA-256 of the four weight files recomputed; equal to `configs/eval_thresholds.json` and to the training records. |
| 8 | No interruption in the recorded run | pass | `interruptions` is empty; "out of memory" does not occur in the four model logs under `runs/eval/`; the command's log has the five lines quoted in the handoff. |
| 9 | The test fix changes only the stand-in | pass | `git diff 805142c 0bde349 -- tests/test_evaluate.py`: 8 lines added, 2 removed, all inside the one test; the stand-in now replaces only a command that carries `--heartbeat`. No other test and no source file is touched. |
| 10 | Tests | pass | Scratch clone at `0bde349`, project environment, pytest 8.3.4 from outside it: 197 passed. |
| 11 | Tests can fail | pass | With the parent's test file the hang test fails on Windows (`ValueError`, the stand-in receives the `taskkill` command), so the fix was needed. With the hang check in `supervise` disabled the hang test fails. With the "not committed" check disabled four tests fail. All undone. |
| 12 | A really hung model process is stopped and restarted | pass | Auditor's own rehearsal, twice, on validation with R1 only, `hang_timeout_s` 30, all output in `<scratch>`: the interpreter of the model process was frozen with `NtSuspendProcess` (returned 0) once its heartbeat was running. It was gone 31.9 s and 30.9 s after the freeze; a new model process started by itself; the command ended with exit code 0, thresholds player 0.39 and ball 0.30 (the same as the undisturbed run), and `interruptions` held one entry, "hung", 30 seconds without progress. No process of the run was left. |
| 13 | The stop reaches only what `evaluate.py` started | pass | Code: `kill_tree` is called only with the `Popen` object that `supervise` itself created, and runs `taskkill /PID <that id> /T /F`, so it addresses that process and its descendants. While the object is held, Windows does not hand the id to another process. Observation: a sentinel process started by the auditor before the run, outside its tree, was alive after the stop and at the end, both times. No process outside the tree was stopped in either rehearsal. (Shortened: [removed: a detail of the training machine].) |
| 14 | `--check-only` refuses an uncommitted config | pass | `copy configs\eval.json configs\eval_copy.json`, then `evaluate.py test --config configs/eval_copy.json --check-only`: "not committed in this repository: configs/eval_copy.json", exit code 1. A copy outside the repository is refused the same way. The copy was deleted. |
| 15 | `--check-only` on the committed config | pass | On the clean tree at `0bde349`: refused with one problem only, the missing test folder of `configs/coco_ids.yaml` for `R0_pretrained`, as step 3 of the procedure expects. That it is the only problem means the thresholds, weight hashes, detection settings, heads and class ids of all four models passed. |
| 16 | `--check-only` claims nothing | pass | File lists of `docs/`, `configs/` and `data/coco_ids/` identical before and after the three calls; `git status` unchanged; no `STARTED.json` anywhere. |
| 17 | No trace of the test set having been read | pass | No `STARTED.json` or `CONTINUED.json` on disk or in the history of any branch; `docs/test-run` does not exist; `data/coco_ids` holds only `valid`; label caches exist only for `train`, `valid` and `data/coco_ids/valid`; nothing under `runs/eval` belongs to a test run. |
| 18 | The record names `805142c` with an uncommitted test file | pass: stated and harmless | Stated in the handoff, in the commit message and in the record itself (`uncommitted_tracked_files: ["tests/test_evaluate.py"]`). Harmless because the files that compute the result are identical in `805142c` and `0bde349` (check 3), the test file takes no part in a validation run, and the auditor's independent run reproduces the result. The test run does not compare the `git_commit` field of the thresholds with HEAD (check 15 passed that stage at `0bde349`). |
| 19 | Safe for a public repository | pass, with a note | The five files of the commit searched: no user-folder or personal name, e-mail address, drive-letter or home-folder path, key or token pattern, host name, or name of a program on the machine. Text files only. `val_result.json` names the 55 validation matches, which are file-name stems of the public dataset already listed in `data_manifest/`. Author is the GitHub no-reply identity. Note: the commit message ends with a `Claude-Session:` link, like 16 commits already on the public branch (suggestion 3). |

## Problems

None that blocks acceptance.

## Required fixes

None.

## Suggestions

1. **Say how ties are broken.** Where the thresholds are reported, add that F1 is
   compared at 4 decimals and the lowest threshold wins a tie. It decided R5 player
   (0.34; 0.35 and 0.36 tie at 0.9621) and R2 player (0.35; 0.36 and 0.37 tie at
   0.9596). The thresholds must not be changed now: they are fixed by the rule that
   existed before the run.
2. **The path "error, then the process stays alive".** It is covered by tests only; a
   frozen process was shown to be stopped, here and by the implementer. If it happens in
   the test session the result will say so in `interruptions`.
3. **Session links in commit messages.** They are not keys and open only for the owner.
   They are already public in earlier commits, so this one changes nothing; the owner
   should simply know they are visible.
4. **Per-process GPU memory** was not recorded during the validation run. For the test session the same recording as in training would help if an
   out-of-memory error returns.

## What is still open before the test run

- **Step 2 of the procedure** (R5's thresholds into `configs/clip_117093.json`, then a
  commit) is not done; the handoff says so. The test command needs a clean tree, so any
  such edit must be committed before step 6.
- **Step 4** (`make_coco_id_labels.py --split test`) has not been run, correctly. Until
  then `--check-only` refuses, as shown.
- **Only step 5 can show** that the COCO-id test folder holds the same image names as
  the test folder and that "everything is in place" is printed.
- `0bde349` is not pushed. The procedure asks for the test run on a clean checkout of
  the commit that holds the thresholds.

## Not checked, and why

- **R2, R1 and R0 thresholds were not recomputed** from new predictions; only R5, as
  asked. Their recorded curves were read (a single best value for each except R2
  player) and R1's thresholds came out the same in three separate runs.
- **AP was not recomputed in this audit.** R5 and R2 were reproduced from their weights
  in the T2 audits; here the record was compared with `results.csv`.
- **`docs/clip-memory/imgsz_6464.json`** was read, not rerun.
- **The clip, `infer.py` and the test session**, by instruction.
- **`--continue-reason` and `--rerun-reason`:** covered by the project's tests, not
  exercised by hand, since doing so would need a started test run.
