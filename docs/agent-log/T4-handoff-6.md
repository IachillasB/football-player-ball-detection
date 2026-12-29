# T4 hand-off 6: the order of the test session

Role: implementer. Audit round 5 (`T4-audit-5.md`, added unchanged in this commit)
accepted `3f32df5` and `e579518`; they are on `main`. The training work will bring
`configs/coco_ids.yaml` and `scripts/make_coco_id_labels.py --split valid|test`; the
test labels with COCO ids are deliberately not made until the test session. The
coordinator asked whether `evaluate.py test` handles that order: its checks must not
fail in a harmful way, and must not claim the test set, before those labels exist.

Still true: **no evaluation has been run, the test split was not opened, no model
output on clip 117093 exists.**

Commit: the commit that adds this file, on top of `e579518`.

## Finding

The order was already safe; this commit makes it explicit and rehearsable.

With a data yaml whose test folder does not exist, Ultralytics 8.4.265 does not fail:
it resolves the entry to another, non-existent path (it drops the leading `../`).
`evaluate.py test` checks before the claim that the test folder of every `ap_data` is
an existing folder, so it stops with "ap_data has no test folder" and creates nothing.
`evaluate.py val` is not affected: it reads the validation entry only.

## What changed

| Change | Test |
|---|---|
| `evaluate.py test --check-only`: runs every check that comes before the run, loads the models, then stops. It claims nothing and reads no test image or label | `test_check_only_runs_every_check_and_claims_nothing` |
| The refusal for a missing `ap_data` test folder names the step that makes it | `test_foreseeable_failures_are_caught_before_the_test_set_is_claimed`, case `ap_test_folder_not_made_yet` (the path shape Ultralytics produces) |
| New refusal: an `ap_data` that is another file than `data` but resolves to the same test folder. AP would then be computed against labels with the wrong class ids, and nothing else would notice | same test, case `ap_points_at_main_test_folder` |
| `docs/test-procedure.md`: the order of the session, fixed in advance, including the check on Windows that an uncommitted config is refused and the commit straight after the run | none (a document) |

## Rehearsal by hand

Real Ultralytics 8.4.265, CPU, pretrained `yolo26n.pt`, the stand-in set of the
earlier rounds, in a git checkout, with the COCO-id yaml pointing at a test folder
that did not exist: `val` ran and wrote thresholds; `test --check-only` and `test`
both refused with the message above and no output folder was created; after the
folder was put in place `--check-only` reported that everything is in place and still
created nothing; `test` then ran once with AP for the COCO-id label set. No log of
this is committed.

## How to check it

```
python -m pytest -q          # 149 passed, 1 skipped without numpy
```

## Not done or uncertain

- `scripts/make_coco_id_labels.py` and `configs/coco_ids.yaml` are not in this tree;
  the procedure names them as the coordinator described them. The procedure and the
  message must be checked against the real script once the training commit is on
  `main`, in particular the direction of the class-id change written in step 4.
- `--check-only` loads all models, on the GPU if there is one. It needs the GPU queue.
- The Windows commands in step 3 are untested.
- If R5 wins, `configs/eval.json`, the clip scale and the model names in the
  procedure change before any run.
- Everything still open in the earlier hand-offs.
