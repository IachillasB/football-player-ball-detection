# T4 audit, round 9 (model process restricted to the configured test folder)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **accepted**. The round 8 observation is closed as far as a folder check can
close it, validation, a normal run, a continued run and a rerun still work, and the
commit is safe to publish.

Commit audited: `47b8f7d` on top of public main `d3951c1`, fetched from the bundle
into a clean clone. Role: auditor; nothing was fixed here.

Limits kept: cloud only, no GPU, the training machine was not used, no real data, the
test split was not opened, nothing was pushed.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Tests | pass | 170 passed, 1 skipped (pinned packages) |
| The change is what the message says | pass | Five lines in `evaluate.py` (the folder check in the model process), one extended test, a section in the hand-off, the round 8 report. Nothing else |
| A copied `STARTED.json` elsewhere opens nothing | pass | Real Ultralytics 8.4.265, CPU, stand-in data, after a cut-off run. Hand calls of the model process with the committed config, a clean tree and a copy of `STARTED.json` in: a folder outside the repository (the round 8 call), `docs/test-run-x`, `docs/test-run/sub`, `docs/test-run-02`. All refused; each folder held only the copied file afterwards; the run folder was unchanged (hash over all files) |
| The test fails when the check is removed | pass | Check switched off: 1 test failed. Undone |
| Validation still works | pass | `val` on the stand-in set wrote thresholds and the result |
| A normal run that is cut off and continued | pass | Supervisor and model process killed during the third model; no process left; `--continue-reason` a minute later finished the run; result finished, nothing unfinished |
| A rerun with a reason | pass | `--rerun-reason` wrote `docs/test-run-2`, all three models, finished. So the numbered folder passes the new check through the real command |
| Paths on Windows | judged from code | The supervisor and the model process build the folder path from the same expression and the same script path, so the comparison is between equal strings. Not run on Windows |
| Included report is the delivered one | pass | `docs/agent-log/T4-audit-8.md` byte-identical to the delivered file; the hand-off equals the copy in the shared files |
| Safe to publish | pass | Diff and message: no drive or home paths, names, e-mail addresses, keys, links or program names, apart from the noreply author lines and the session link the owner chose to keep. Four text files |

## What remains, as the hand-off says

A `STARTED.json` placed by hand in the configured folder or in a numbered folder next
to it (`docs/test-run-2`) is still accepted by the model process; tried with a copy in
`docs/test-run-2`, it ran. That takes intent, uses only the committed settings, and
leaves a folder that the guard counts as a test run. Not required to change.

## Not checked, and why

- Anything on Windows or on a GPU.
- A test output folder configured with a symbolic link or a differently written path
  in the config: the check compares path text. It would refuse, not open, but only
  after the claim; the committed config names `docs/test-run`, which is plain.
- Step 4 of the procedure, R5's training results, and everything listed as not
  checked in rounds 1 to 8.
