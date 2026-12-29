# T4 hand-off 3: fix after audit round 2

Role: implementer. `T4-audit-2.md` (added unchanged in this commit) confirmed five of
the six fixes of round 1 and rejected on one point. This commit answers it.
Earlier hand-offs are left as written; where they differ, this file is newer.

Still true: **no evaluation has been run, the test split was not opened, no model
output on clip 117093 exists, nothing was run on a GPU.**

Commit: the commit that adds this file, on top of `332d568`.

## Required fix

| Problem | Change | Test |
|---|---|---|
| 1. A test run written under an ignored folder is not found | `run_test` refuses a `test_out` that is not inside the repository, that has a part named in `SKIP_DIRS` (the folders the search for earlier runs does not read: `runs`, `data`, `.venv` and so on), or that git ignores (`git check-ignore`). The refusal comes before any model is loaded and before anything is created | `test_test_output_is_refused_where_an_earlier_run_could_not_be_found` (6 cases, among them the auditor's `runs/test-a`), `test_every_folder_the_search_skips_is_refused_as_output`, `test_git_is_asked_whether_the_output_folder_is_ignored` (real git repository) |

Broken on purpose once (the refusal switched off): 6 tests failed; restored.

## Suggestions taken

- The config file that is checked for being committed is now the file that was read
  (its absolute path), for `test` and for `clip`.
- `docs/labelling.md` says how to set the box size: click the ball, go back one frame,
  use minus or plus, go on.

## Suggestions not taken

- `evaluate.py clip` still prints that `--reason` should be given for a second run and
  does not demand it.
- The help text under the picture of the labelling tool is three lines long.

## How to check it

```
python -m pip install pytest==8.3.4
python -m pytest -q          # 146 passed, 1 skipped without numpy
```

## Not done or uncertain

- Everything still open in `T4-handoff.md` and `T4-handoff-2.md`.
- `git check-ignore` was exercised on Linux only.
- The real Ultralytics run of rounds 1 and 2 was not repeated for this commit: the
  change is in the checks before any model is loaded.
