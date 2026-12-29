# T3 handoff 2: follow-ups from audit round 1

Role: implementer. `T3-audit-1.md` accepted commit `34e3472`, which is now on `main`
with CI green. This second commit answers the follow-ups the coordinator selected from
that report. `T3-handoff.md` is left as written; where the two differ, this file is
newer.

Commit: the commit that adds this file, on top of `34e3472`.

## What changed

| Audit item | Change |
|---|---|
| M14: `max_gap_s` conversion tested at 25 fps only | `test_settings_in_seconds_follow_the_frame_rate` now also runs at 50 and 10 fps |
| M19: interpolation may overwrite another track's frame | New `test_interpolation_never_overwrites_frames_of_a_stronger_track` |
| M24: gap-end ownership check | New `test_no_interpolation_towards_a_gap_end_lost_to_a_stronger_track` |
| M20: one track taking two candidates in a frame | New `test_two_boxes_on_one_object_in_a_frame_count_as_one_hit` |
| Observation 4: `interpolate: true` silently ignored when `track_filter: false` | Now a configuration error. A config that switches the track filter off must set `interpolate` to false too. README says so |
| `fetch-depth: 0` | `ci.yml` fetches the whole history. On pull requests it checks out the newest commit of the pull request and not GitHub's merge commit, whose author address was the unverified point in the audit. CI also byte-compiles `infer.py`, `postprocess.py` and `conftest.py` |
| Audit report | `docs/agent-log/T3-audit-1.md` added unchanged (compare with the auditor's copy) |
| Observations 1 and 3 | No change in behaviour. Both are now listed as known limits in the docstring of `postprocess.py`. The filter values are left for T4 |

No filter logic changed. The only change in `postprocess.py` outside the docstring is
the new configuration check.

## How to check it

```
python -m pip install pytest==8.3.4
python -m compileall -q scripts tests infer.py postprocess.py conftest.py
python -m pytest -q                      # 49 passed, 1 skipped (numpy missing)
```

With the pinned environment: 50 passed.

## Claims

| Claim | Evidence |
|---|---|
| Each of M14, M19, M20 and M24 now fails exactly 1 test | Done by hand with these breaks, each alone, file restored after: M14 conversion fixed to 25 fps; M19 interpolation assigns in place of `setdefault`; M20 the `t[-1].frame != f` condition removed; M24 the two-line ownership check removed |
| CI passed on `34e3472` | Check run "checks" on that commit on GitHub: success |

## Not done or uncertain

- The first version of the M20 test did not catch the break (two boxes in every frame
  start two tracks, and each takes one box). The case that catches it is one box in the
  first frame and two in the second; both cases are in the test now.
- The changed `ci.yml` has not run on GitHub: nothing is pushed. The `ref` expression
  for pull requests is untested until a pull request exists. If a push that changes a
  workflow file is refused for lack of permission, the workflow change will have to be
  made by the repository owner.
- Existing configs that set `track_filter` to false without `interpolate` now fail to
  load. None exist in the repository.
- Observations 2 to 7 of the audit other than those in the table are not addressed:
  brightness-only cut test (5), steady false positive beating the real ball (6),
  rounding of `max_gap_s` to whole frames (7).
- Everything in "Not done or uncertain" of `T3-handoff.md` about the match clip, the
  GPU, FP16 and the fine-tuned model still holds.
