# Procedure for the one test run

The test split of H250 is used once (plan rule 5). `evaluate.py test` enforces most of
that by itself; this page is the order of the steps around it, fixed before the run.
Every command is run from the repository root with the pinned environment, on a clean
checkout of the commit that holds the training results, `configs/coco_ids.yaml` and the
final `configs/eval.json`.

Four models are scored in the session: R5 (chosen on validation), and R2, R1 and R0 for
comparison only. **Nothing is chosen from the test result.** If another model scores
higher than R5 on the test set, the chosen model is still R5 and the README says what
happened.

## Before anything runs on the GPU

Training met four CUDA out-of-memory errors while the card was far from full, cause
unknown, and each time the process stayed alive afterwards without doing anything. So:

- `evaluate.py val` and `test` run every model in a process of its own and stop and
  restart one that crashes, falls silent for `hang_timeout_s` or does not exit. Nothing
  needs to be done by hand for that; every interruption is written into the result.
- Start `val` and `test` so that they survive the session that started them (detached,
  output to a log file), as the training queue was. If the session is cut off anyway,
  see "If something goes wrong" below.
- Nothing else may use the GPU during these steps (plan rule 6).
- Only processes that these commands started are ever stopped.

## Steps

1. **Validation.**

       python evaluate.py val --config configs/eval.json

   Compare the four `weights_sha256` values in `configs/eval_thresholds.json` with the
   hashes in the training records. Compare R5's AP in `docs/val-run/val_result.json`
   with its row in `results.csv`: same split, image size and batch (4), so it should
   be the same; if it is not, stop and find out why before going on. Commit
   `configs/eval_thresholds.json` and `docs/val-run/`. `val` reads the validation
   folders only; it works while the test labels with COCO ids do not exist yet. It may
   be repeated freely; `interruptions` in the result lists every restart.

2. **Clip thresholds.** Copy the player and ball thresholds of R5 from
   `configs/eval_thresholds.json` into `configs/clip_117093.json` and commit.
   (`evaluate.py clip` refuses any other values.)

3. **Rehearsal, part 1.** Nothing is claimed and no test file is read by these.

       python evaluate.py test --config configs/eval.json --check-only

   Expected at this point: refused, naming the missing test folder of
   `configs/coco_ids.yaml` for `R0_pretrained`. Then confirm on this machine that an
   uncommitted config is refused:

       copy configs\eval.json configs\eval_copy.json
       python evaluate.py test --config configs/eval_copy.json --check-only
       del configs\eval_copy.json

   Expected: "not committed in this repository". If it is not refused, stop.

4. **Test labels with COCO ids.** This is the first touch of the test folder. It links
   the test images and rewrites the class ids of their labels (player 1 to 0, ball 0
   to 32). It runs no model and looks at no result.

       python scripts/make_coco_id_labels.py --split test

   From here to step 6 nothing else is run on the test folder.

5. **Rehearsal, part 2.**

       python evaluate.py test --config configs/eval.json --check-only

   Expected: "everything is in place". It has loaded the four models, compared their
   hashes, heads and class ids, and compared the image names of the two test folders.
   If it reports a problem, fix it and repeat this step: the test set is still unused.

6. **The test run.** Once.

       python evaluate.py test --config configs/eval.json

   It ends with "wrote docs/test-run/test_result.json" (finished) or with "did not
   finish for: ..." (see below). Do not stop it by hand while a model is being
   restarted: a silent process is stopped after `hang_timeout_s` (5 minutes).

7. **Commit the result at once**, whatever it shows, **once the run is finished**
   (`finished_utc` in `test_result.json` is set):

       git add docs/test-run
       git commit -m "Record the test run"

   A test run that was never committed and then deleted leaves no trace for the guard.
   If step 6 ended with "did not finish", or was cut off, do NOT commit yet: a commit
   changes the commit the run recorded, and the run can then no longer be finished.
   First finish it with `--continue-reason` (next section), then commit. Commit an
   unfinished folder only when it has been decided that the run will not be continued.

## If something goes wrong in step 6

`docs/test-run/STARTED.json` exists from the first moment: the test set counts as used.

- **A model process crashed, hung or did not exit.** Handled by the command itself, up
  to `max_attempts` (3) per model. A restarted model keeps its counts if they were
  already saved and repeats only what is missing. Nothing to do; the restarts are in
  `interruptions` in `test_result.json` and go into the README.
- **The command ended with "did not finish for: ...", or the whole session was cut off**
  (power, the session, the command stopped by hand). Commit nothing. First make
  sure no `evaluate.py` process of this run is still alive; stop only those (the
  command refuses while one still shows signs of life). Then finish the same run:

      python evaluate.py test --config configs/eval.json --continue-reason "what happened"

  This is allowed only at the same commit, with the same config and thresholds. It
  scores only the models that are not finished, in the same folder, and records the
  reason in `CONTINUED.json` and in the result. It is not a second test run: nothing
  that was decided before the run can change, and no finished number is computed again.
  Then commit the folder (step 7).
- **Anything else** (a bug in the code, a wrong setting): do not fix and continue. A
  changed commit, config or threshold is refused by `--continue-reason`. Commit the
  folder as it is, report, and wait for a decision; another run needs `--rerun-reason`,
  which goes into the record and the README.
- **Out of memory** is recorded for each interruption (`out_of_memory_in_log`). It is
  not a reason to change `batch`, `precision` or the image size: the errors seen so far
  came with the card far from full.

## What the result may be used for

Reporting. Not for choosing a model, a threshold, an image size or a filter setting.
If the test result is clearly better than validation, or the ball comes close to the
player, stop and check for leakage before anything is written into the README.
