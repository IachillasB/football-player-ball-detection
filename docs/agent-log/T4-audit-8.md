# T4 audit, round 8 (fixes to round 7)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **accepted**. The three required fixes of round 7 hold, nothing else changed
against the rejected commit without an explanation, and the commit is safe to publish.
One observation about the model process is listed below; it needs a deliberate step
and gives no number the run itself would not give, so it does not block.

Commit audited: `d3951c1` on top of public main `d98ce1f`, fetched from the bundle
into a clean clone. It replaces `5b029b1`, which is not to be published. Role: auditor;
nothing was fixed here.

Limits kept: cloud only, no GPU, the training machine was not used, no real data, the
test split was not opened, nothing was pushed. R5's training figures are still taken
as reported.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Tests | pass | 170 passed, 1 skipped (pinned packages) |
| Fix 1: the model process cannot read the test set with other settings | pass | Real Ultralytics 8.4.265, CPU, 120 stand-in images, three models, run cut off during the third. Hand calls of `evaluate.py _model --mode test` at the same commit, all refused: the round 7 call (uncommitted config at image size 320, `part_peek.json`); the same config with the model's own part name; the committed config with `part_peek.json`; the committed config with a part file outside the folder; the committed config with a tracked file changed; the committed config edited in place. Hash over every file of the run folder identical before and after; no stray file |
| Fix 1: tests fail when it is broken | pass | Clean-tree and committed-config check off: caught. Part name check off: caught. Config hash and path check off: caught. Hash alone or path alone off: not caught, the other half and the commit check cover the same cases. Threshold check off: not caught, the config load refuses first |
| Fix 2: procedure says continue first, commit afterwards | pass | Step 7 and the section on interruptions read as required. Followed on the stand-in run: continued, then committed; a plain `test` after the commit is refused |
| Fix 3: wording | pass | Card 8,192 MiB (8.0 GiB); the corrected figures agree with the reported ones and the arithmetic is right. No old figure left in the tree outside the round 7 report. `docs/test-procedure.md` is reworded as asked. (Figures removed here: [removed: a detail of the training machine]) |
| Suggestion taken up: no continuation beside a live process | pass | `--continue-reason` straight after the processes were killed: refused, names the heartbeat file. About a minute later: accepted. Check off, or freshness never true: each caught by a test |
| Continuation still works | pass | Finished the third model only; part and prediction files of the two finished models byte-identical (SHA-256); result finished, continuation recorded; a second continuation and a plain `test` refused; no machine path in the result |
| Nothing else changed against `5b029b1` | pass | Diff: `evaluate.py` (the checks in the model process, `live_heartbeats`), its tests, the two config descriptions (figures only, word by word; no value changed), `docs/test-procedure.md` (the sentences above), the hand-off (fixes listed), and the round 7 report added. README, `docs/labelling.md`, both scripts, `infer.py`, `metrics.py`, `postprocess.py` and the labelling tool are identical |
| Included reports are the delivered ones | pass | `docs/agent-log/T4-audit-6.md` and `T4-audit-7.md` byte-identical to the delivered files; the hand-off equals the copy in the shared files |
| Safe to publish | pass | Whole diff against `d98ce1f` and the message: no drive or home paths, names, e-mail addresses, keys, links or program names of the training machine, apart from the noreply author lines and the session link the owner chose to keep. The round 7 report describes the sentence it objected to without repeating the names. Thirteen text files |

## Observation (not required)

The model process trusts whatever folder it is given as `--out`. With `STARTED.json`
copied into another folder, a hand call with the committed config and a clean tree
read the stand-in test folder and wrote its part and prediction file there. The same
would work with a `STARTED.json` written by hand before any run. It cannot use other
settings (same commit, clean tree, committed config, thresholds of the file) and
cannot touch the run's folder, so it yields only the numbers the run itself yields;
but before a run it would yield them without a claim. This takes a deliberate step,
and the hand-off says the guard is against mistakes, not intent. Cheap to close:
accept only a folder under the configured test output folder.

## Suggestions carried over

- `--check-only` together with `--continue-reason` does not look at whether the run
  can be continued. Prediction files are not written through a temporary file. Both
  named in the hand-off as not taken up.
- Rehearse the stopping path once during `val` on the training machine.
- The labelling tool's default box of 8 px gives scale 1.75, not 2.

## Not checked, and why

- Anything on Windows or on a GPU. The heartbeat freshness check reads file times;
  not exercised on Windows.
- R5's training results and hash; that `val` reproduces R5's AP.
- Step 4 of the procedure (`make_coco_id_labels.py --split test`): still not in the tree.
- Everything listed as not checked in rounds 1 to 7.
