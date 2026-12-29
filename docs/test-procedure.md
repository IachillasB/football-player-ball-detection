# Procedure for the one test run

The test split of H250 is used once (plan rule 5). `evaluate.py test` enforces most of
that by itself; this page is the order of the steps around it, fixed before the run.
Every command is run from the repository root with the pinned environment, on a clean
checkout of the commit that holds the training results, `configs/coco_ids.yaml` and the
final `configs/eval.json`.

Three models are scored in the session: R2 (chosen on validation), R1 and R0 (for
comparison only). **Nothing is chosen from the test result.** If R1 or R0 scores higher
than R2 on the test set, the chosen model is still R2 and the README says what happened.

## Steps

1. **Validation.**

       python evaluate.py val --config configs/eval.json

   Compare the three `weights_sha256` values in `configs/eval_thresholds.json` with the
   hashes in the training records. Commit `configs/eval_thresholds.json` and
   `docs/val-run/`. `val` reads the validation folders only; it works while the test
   labels with COCO ids do not exist yet.

2. **Clip thresholds.** Copy the player and ball thresholds of R2 from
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

   Expected: "everything is in place". It has loaded the three models, compared their
   hashes, heads and class ids, and compared the image names of the two test folders.
   If it reports a problem, fix it and repeat this step: the test set is still unused.

6. **The test run.** Once.

       python evaluate.py test --config configs/eval.json

7. **Commit the result at once**, whatever it shows:

       git add docs/test-run
       git commit -m "Record the test run"

   A test run that was never committed and then deleted leaves no trace for the guard.

## If something goes wrong in step 6

- Do not run it again. `docs/test-run/STARTED.json` exists from the first moment, and a
  second run needs `--rerun-reason`, which goes into the record and the README.
- The counts of every finished model are in `docs/test-run/test_result.json`, also if
  the AP step of a model failed (`ap_status`). Commit the folder as it is and report.
- Out of memory: report it. Changing `batch` or `precision` changes `configs/eval.json`,
  which is a new commit and a rerun with a reason.

## What the result may be used for

Reporting. Not for choosing a model, a threshold, an image size or a filter setting.
If the test result is clearly better than validation, or the ball comes close to the
player, stop and check for leakage before anything is written into the README.
