# T4 audit, round 3 (preparation: evaluation code and labelling tool)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **accepted** (the preparation part of T4: code, configs, labelling tool and
guide). No evaluation exists yet, so no number is accepted by this.

Commit audited: `8cf7fa0` on top of `332d568` and `96b6702`, fetched from the bundle
into a clean clone. Role: auditor; nothing was fixed here. `docs/agent-log/T4-audit-2.md`
in the commit is byte-identical to the report delivered in round 2.

Limits kept: cloud only, the training machine was not used, no real data, the test
split was not opened, nothing was pushed.

## Checks

| Check | Result | Evidence |
|---|---|---|
| The gap of round 2: output under a folder the search skips | closed | Real git checkout, stand-in model, committed configs. `test_out` set to `runs/test-a`, `data/t`, `.venv/t`, `docs/runs/t`: refused, naming the skipped folder. `docs/x.png` (ignored by a pattern, not by a folder name): refused through `git check-ignore`. `../out` and `.`: refused. Nothing was created and no model was called in any of these |
| An earlier run is still found | pass | After one run, configs naming `docs/sub/deep`, `docs/test-run` and `docs/test-run-b` were refused without a reason; with a reason the record says `run_number` 2 and names the earlier run |
| Folder name in another case | pass on Linux | `Runs/t` is a separate folder here: the run was allowed and the next run found it. On a file system that ignores case it is the ignored `runs/`; with `core.ignorecase` set as on Windows, `git check-ignore` reports it ignored, so it would be refused. Not run on Windows |
| The config checked is the config read | pass | Started from another folder with an uncommitted file at the same relative path as a committed one: refused as not committed |
| Tests | pass | 146 passed, 1 skipped, with the system Python and with the pinned packages |
| Tests fail when the fix is broken | pass, 4 of 4 | Skipped-folder rule off: 5 failed. Ignore rule off: 2 failed. Whole check off: 7 failed. `git_ignores` always false: 1 failed. Each undone |
| Nothing else changed | pass | Since round 2 only `evaluate.py` (the check above and the config path) and five lines of `docs/labelling.md` differ; `infer.py`, `metrics.py`, `postprocess.py`, the tool, scripts, configs and CI are identical, so the round 2 results for them stand. Independent recount of the counting repeated: 9,000 comparisons, 0 mismatches |
| Fixes 1, 3, 4, 5, 6 of round 1 | stand | Their code is unchanged since round 2 and their tests pass |
| Safe to publish, all three commits | pass | Diffs and messages of `96b6702`, `332d568`, `8cf7fa0` scanned for drive and home paths, names, e-mail addresses, keys and links: only the noreply author lines and the session link the owner chose to keep. 18 text files, no image, video or weights. One author and committer identity, the GitHub noreply one |

## Problems

None.

## Suggestions (not required)

- Compare folder names with the skipped list without regard to case, so that the
  refusal on Windows does not rest on git's setting alone.
- `evaluate.py clip` still asks for `--reason` on a second run in words only.
- Still open from the hand-offs and acceptable as stated there: no ball-only label
  file (needed only if filter option B or C is chosen); frames before and after the
  labelled stretch are recorded but not demanded; "Continue from a saved file" replaces
  work in progress without asking.

## Carried forward for the real runs

These are not defects of this commit, but nobody has checked them yet:

- Nothing has run on a GPU or at FP16, on H250, on the clip or with fine-tuned weights.
- All models of the config are loaded before the test run; memory on the 8 GB card is
  not measured.
- `git check-ignore`, the folder walk and the path checks were exercised on Linux only.
  Before the one test run on the training machine, try `evaluate.py test` there with a
  deliberately uncommitted config: it must refuse, and nothing may be created.
- Commit the test-run folder straight after the run. A run that is deleted before it
  is committed leaves no trace.
- The labelling tool has been driven by scripts on synthetic frames only. Real Chrome
  on Windows, display scaling and the time needed are unknown until the owner uses it.
- The files in the `kit` folder next to this report were not part of this audit.
