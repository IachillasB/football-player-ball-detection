# T4 audit, round 6 (rehearsal mode and the order of the test session)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **accepted**, with one part marked unchecked: step 4 of the procedure, whose
script (`scripts/make_coco_id_labels.py`) and data file (`configs/coco_ids.yaml`) are
not in this tree. No evaluation exists yet, so no number is accepted by this.

Commit audited: `d98ce1f` on top of `e579518`, fetched from the bundle into a clean
clone. Role: auditor; nothing was fixed here. `docs/agent-log/T4-audit-5.md` in the
commit is byte-identical to the report delivered in round 5; `docs/test-procedure.md`
is byte-identical to the copy handed over.

Limits kept: cloud only, the training machine was not used, no real data, the test
split was not opened, nothing was pushed.

## Checks

| Check | Result | Evidence |
|---|---|---|
| `--check-only` cannot claim the test set | pass | Read of the code: it returns before `claim_test_run`, the only place that creates anything. Real Ultralytics 8.4.265, CPU, stand-in set in a git checkout: after a successful `--check-only` there was no `STARTED.json`, no output folder, no cache file in a test folder and no change in `git status` |
| `--check-only` reads no test image or label | pass | The same run traced with `strace` (all file opens, child processes included): no file inside either test folder was opened. The two test image folders were listed once each, for the comparison of file names |
| `--check-only` applies the same refusals as the real run | pass | It shares the code path up to the claim. Refused: uncommitted config; output under `runs/`; missing COCO-id test folder; an earlier run on record (and it passes with a rerun reason, still creating nothing) |
| The one-time guard still holds | pass | Stand-in model in a real git checkout: after `--check-only` the real run went through once; a second run, another output folder and `--check-only` itself were then refused; with a reason the run was recorded as number 2. Only the two real runs left a `STARTED.json` |
| The whole procedure, steps 1 to 7, on stand-in data | pass | With a COCO-id data file whose test folder did not exist: step 1 `val` ran and wrote thresholds; step 3 refused naming the missing folder and the script that makes it; the uncommitted copy was refused as "not committed"; a real `test` at that point was refused too and created nothing; after the folder was put in place (stand-in for step 4) step 5 reported everything in place; step 6 ran once with AP per class for the COCO-id labels; step 7 left a clean tree |
| The new refusal: AP data file pointing at the main test folder | pass | In the code and its test; `configs/eval.json` is not affected, because R1 and R2 name the same file for `data` and `ap_data` |
| Class-id direction written in step 4 | pass | `configs/h250.yaml` has 0 ball and 1 player; COCO has 0 person and 32 sports ball; the procedure says player 1 to 0, ball 0 to 32 |
| Tests | pass | 149 passed, 1 skipped, system Python and pinned packages |
| Tests fail when the code is broken | pass, 5 of 5 | Check-only falling through to the claim; the new refusal off; check-only skipping the commit check; check-only skipping the earlier-run search; output folder check off. Each undone |
| Nothing else changed | pass | `infer.py`, `metrics.py`, `postprocess.py`, the tool, scripts and configs are identical to round 5. Independent recount of the counting repeated: 9,000 comparisons, 0 mismatches |
| Safe to publish | pass | Diff and message scanned for drive and home paths, names, e-mail addresses, keys and links: only the noreply author lines and the session link the owner chose to keep. Six text files |

## Problems

None.

## Is the procedure safe to follow as written?

Yes, for every step that could be exercised here. Its order has one property worth
naming: if the check in step 3 failed on the training machine and the uncommitted
copy were not refused, `--check-only` would still claim nothing, and the real run
would still be stopped by the missing COCO-id test folder, because step 4 comes after
it. A mistake at that point cannot spend the test set.

## Unchecked: step 4

`scripts/make_coco_id_labels.py --split test` and `configs/coco_ids.yaml` are in the
training commit, which is not in the cloud. To be checked when it is on `main`,
before the session:

- The script writes only under the ignored `data` folder. If it changes a tracked
  file, step 5 refuses for uncommitted changes; that is safe, but a commit between
  steps 4 and 5 would then be needed and should be planned.
- How it "links" the test images. Symbolic links on Windows need a permission that
  is often missing; the image names must be the same as in the main test folder, or
  step 5 refuses.
- That it changes class ids only and drops no label line, by comparing line counts
  per file between the two label folders. This comparison reads label files of the
  test split, so it belongs in the script or its audit, not in an ad hoc look.
- That the `test:` entry of `configs/coco_ids.yaml` is the folder the script writes.

## Suggestions (not required)

- The procedure should say that steps 3, 5 and 6 load models on the GPU and so need
  the GPU queue, and that the session uses the same `--device` throughout.
- Step 3 expects a refusal. Say what to do if it reports "everything is in place"
  instead: the COCO-id test labels were then made early, which should be recorded.
- The Windows commands `copy` and `del` in step 3 are untested, as the hand-off says.

## Not checked, and why

- Step 4, as above.
- Anything on Windows, on a GPU, on real H250 data or with the fine-tuned weights.
- Everything listed as not checked in rounds 1 to 5.
