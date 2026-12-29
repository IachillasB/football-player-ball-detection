# T3 audit, round 1

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **accepted**, with follow-ups for T4 and T6 (none of them blocks T3).

Commit audited: `34e347283352ca93821d5faa82a79dbaca582b04` (parent `ddf5a58`), fetched
from the git bundle handed over by the implementer into a fresh clone of the public
repository. Nothing was changed, fixed or pushed by the auditor.

Role: auditor with fresh context. Read: the plan (sections 5 and 7), the handoff
`docs/agent-log/T3-handoff.md`, and the code. Not read: the implementer's conversation.
There is no T3 task sheet, so the checks below come from the plan's acceptance line
("runs on a clip; tests pass"), plan section 7, and the handoff's own claims.

Environment of the audit: Linux cloud machine, CPU only. Tests were run twice: with only
`pytest==8.3.4` on Python 3.13, and with Python 3.12.3, torch 2.16.0 (CPU use of the
`+cu132` build), ultralytics 8.4.265, OpenCV 5.1.0 and numpy 2.6.0. The lock file pins
numpy 2.5.5 and the `+cu134` torch build; the audit environment differs in both.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Tests pass as in CI (pytest only) | pass | `python -m pytest -q`: 46 passed, 1 skipped (numpy missing), as the handoff says |
| Tests pass with the full environment | pass | 47 passed |
| Byte-compile | pass | `python -m compileall -q scripts tests infer.py postprocess.py conftest.py` |
| Runs on a clip (handoff trial run) | pass | Synthetic clip from `scripts/make_synthetic_clip.py`, pretrained `yolo11n.pt`, `infer_pretrained_coco.json`, `--draw`: 150 lines in `raw.jsonl` and in `detections.jsonl`, `run.json` and `annotated.mp4` written |
| `--from-raw` reproduces the filtering | pass | `detections.jsonl` of the second run is byte-identical to the first (`cmp`) |
| Runs on a clip with real detections | pass | Auditor's own clip (see below): tracker, cut handling, ball filter and interpolation all exercised on detector output |
| Section 7: separate thresholds for player and ball | pass | `apply_thresholds`, `thresholds` in the configs; breaking it fails tests (M7, M8) |
| Section 7: non-maximum suppression settings | pass | `detect.iou`, `agnostic_nms`, `max_det` are passed to the detector and saved in `run.json`. They act before `raw.jsonl`, as the handoff says |
| Section 7: remove one-frame false positives | pass | Players: tracks shorter than `min_track_frames` and untracked boxes dropped. Ball: tracks with fewer than `min_hits` detections dropped. Seen on detector output: a one-frame false ball at confidence 0.56 was removed |
| Section 7: short-gap interpolation, marked in the output | pass | Interpolated boxes carry `"interpolated": true` and `"conf": 0.0` in `detections.jsonl`, are counted separately in `run.json`, and are drawn in another colour with the label "ball (interpolated)". Seen on detector output: a 4-frame gap was filled and marked, a 12-frame gap was left empty |
| Each step can be switched off for the before/after rows | pass | `track_filter`, `interpolate`, `min_track_frames: 0`; covered by a test |
| The tests would catch a broken filter | pass, with 4 gaps | 24 deliberate breaks, 20 caught. See "Mutation test" |
| Handoff claim: removing the `min_hits` check fails 5 tests | pass | Reproduced exactly: 5 failed (M1) |
| Thresholds and filter settings not tuned on test data | pass | No data was used at all. The configs and the README call the values untuned starting values |
| README claims no stronger than the evidence | pass | The new section states no number, says the filter is offline and not real time, and says the pipeline ran only on synthetic clips on a CPU |
| Safety of the commit before it becomes public | pass | See "Safety check" |

## The auditor's own clip

The synthetic clip of the repository is drawn shapes; the pretrained model finds no
player in it and the filter removes every ball candidate. That proves the code path, not
the filters. The handoff says so. To see the filters work on detector output, the
auditor drew a second clip (120 frames, 1280x720, 25 fps): three person cut-outs from
the sample image that ships inside the Ultralytics package, moving on a plain
background, a shaded ball with a 4-frame gap and a 12-frame gap, one extra ball for a
single frame far from the real one, and a hard cut at frame 70. Run with the COCO
config and `cut_threshold: 30`. The clip is not in the repository and was deleted with
the audit workspace.

Observed, by reading `raw.jsonl` against `detections.jsonl` and one drawn frame:

- 474 raw player boxes became 358; every dropped box was a low-confidence box that the
  tracker never confirmed. Three stable ids before the cut.
- The cut was found at frame 70. Ids after the cut are 4, 5 and 6: no id continues
  across it.
- Ball: 105 raw boxes became 104 detected plus 4 interpolated. The 4-frame gap was
  filled with boxes marked interpolated, the 12-frame gap was not filled, and the
  one-frame false ball was dropped.

This is a functional check on made-up footage. It says nothing about accuracy.

A first version of this clip had a cut between two backgrounds of nearly equal
brightness, and `cut_threshold: 30` did not find it, so one player id continued across
the cut. The cut test compares mean grey level only. The code comment already says to
check reported cuts by eye, and the feature is off by default. Noted as observation 5.

## Mutation test

Each line was broken alone, `tests/test_postprocess.py` and `tests/test_infer.py` were
run, and the file was restored.

| # | Break | Tests failed |
|---|---|---|
| M1 | `min_hits` check removed | 5 |
| M2 | Interpolated flag not set in `filter_ball` | 3 |
| M3 | Interpolated flag lost when the output object is built | 2 |
| M4 | Distance gate removed | 2 |
| M5 | Gap limit one frame too long | 2 |
| M6 | Gap limit ignored | 2 |
| M7 | Class thresholds swapped | 1 |
| M8 | Threshold uses `>` in place of `>=` | 1 |
| M9 | Short player tracks kept | 2 |
| M10 | Untracked player boxes kept | 1 |
| M11 | Weaker ball track wins | 2 |
| M12 | Scene cuts ignored | 1 |
| M13 | `max_speed` not converted with the frame rate | 1 |
| M14 | `max_gap_s` not converted with the frame rate | **0** |
| M15 | Interpolated position always the midpoint | 1 |
| M16 | Interpolated confidence not 0 | 1 |
| M17 | `interpolate: false` ignored | 2 |
| M18 | `track_filter: false` ignored | 1 |
| M19 | Interpolation may overwrite a frame owned by another track | **0** |
| M20 | One track may take two candidates in the same frame | **0** |
| M21 | Allowed step not scaled by the gap length | 3 |
| M22 | Check "detector confidence above lowest threshold" removed | 1 |
| M23 | Same check for `--from-raw` removed | 1 |
| M24 | Check that both ends of a gap still belong to the track removed | **0** |

The four that no test caught:

- **M14.** `test_settings_in_seconds_follow_the_frame_rate` tests `max_gap_s` only at
  25 fps. A conversion fixed to 25 fps passes.
- **M19 and M24.** `test_no_interpolation_into_a_frame_owned_by_another_track` uses a
  case in which either guard alone is enough, so removing one of them is not noticed.
  Cases that separate them exist (the auditor built one for each; the current code
  handles both correctly): a weak track with detections on both sides of two frames
  owned by a stronger track, and a weak track whose first gap end was lost to a
  stronger track.
- **M20.** No test has two ball candidates close to each other in the same frame, for
  example two boxes on the same ball. With M20 a two-frame false positive with doubled
  boxes would count 4 hits and pass `min_hits: 3`. The current code handles the case
  correctly (checked by hand: nothing is output).

These are gaps in the tests, not faults in the code.

## Problems and observations

No problem of a severity that fails an acceptance check. In order of weight:

1. **Medium, for T4: the distance gate is loose on a wide frame.** The allowed distance
   grows with the gap, so at the defaults (0.75 frame widths per second, gap up to
   0.2 s) a candidate may link to a track up to 6 times the per-frame step away. On a
   4096 px wide frame at 25 fps that is about 123 px per frame and about 737 px across
   the longest gap. Reproduce: 6,000 frames with 2 random candidates per frame over a
   4000x1000 px area give a "ball" in 5,947 frames; every one is a chain of noise.
   Real candidates above the ball threshold are much rarer than that, so this is a
   property to tune, not a defect, and the handoff lists the open question. T4 should
   choose `max_speed`, `max_gap_s` and `min_hits` on validation video and should not
   lower the ball threshold without re-checking them.
2. **Low: four test gaps** (M14, M19, M20, M24 above).
3. **Low: a track that loses most of its frames can still output a single box.** A
   track with 3 detections passes `min_hits`; if a stronger track owns 2 of its frames,
   the remaining one is output alone. Reproduce: strong track in frames 0 to 9, weak
   track in frames 8, 9 and 10 elsewhere; frame 10 carries the weak box. The output can
   therefore still contain a one-frame ball. Defensible, but it should be a stated
   limit or the check should count frames won.
4. **Low: `interpolate: true` has no effect when `track_filter: false`,** without a
   message. Interpolation is part of the track filter. One line in the README or a
   configuration error would prevent a wrong before/after row in T4.
5. **Low: the cut test sees brightness only** (see above). It matters only if broadcast
   footage is used; the labelled clip is from a fixed camera.
6. **Information: a steady false positive can beat the real ball.** 100 frames at
   confidence 0.3 against a real ball of 30 frames at 0.8: the real ball is output in 0
   of its 30 frames. This is the documented limit "a steady false positive can form a
   track and win" (module docstring). T4 should look for it on the labelled clip.
7. **Information:** `max_gap_s` is rounded to whole frames with Python's `round`, so
   0.1 s at 25 fps (2.5 frames) becomes 2. The filter took 9.6 s for 6,000 frames with
   30 candidates per frame, so speed is not a concern for the labelled clip. CI
   byte-compiles `scripts` and `tests` only; `infer.py` and `postprocess.py` are still
   compiled when the tests import them.

## Safety check before the commit becomes public

| Check | Result | Evidence |
|---|---|---|
| Files in the commit | pass | 10 added, 2 modified, all text: Python, JSON, Markdown. No binary, image, video, weights, archive or label file. Largest tracked file is unchanged from the parent |
| Keys, tokens, passwords | pass | Auditor's own pattern search over every added line, separate from the repository's hygiene test: no hit. The only matches for "password" and "secret" are prose in the handoff and sample strings inside the hygiene test |
| IP and MAC addresses, host names | pass | None in added lines. The only match is the sample address inside the hygiene test, which is a made-up private-range example |
| Machine paths, user names | pass | No drive path, no home-folder path, no user name in added lines |
| Private names | pass | No private names. The handoff names people by role |
| Network use by the new code | pass | `infer.py` and `postprocess.py` open no socket and read no environment variable. `run.json` stores file names without folders, plus the CPU or GPU model name; run outputs are not committed |
| Third-party material | pass | No dataset content, footage or frame. Test fixtures use made-up match ids and files of a few bytes. The synthetic clip is drawn by a script and is not committed |
| Licence | pass | The code imports Ultralytics (AGPL-3.0); the repository is AGPL-3.0. No code was copied from another project as far as a read of the files shows; the ball filter follows a common greedy nearest-neighbour design |
| Commit message | pass | No path, address or name. Trailers: the coding assistant's no-reply co-author line and a session link of the same kind as in the two commits already public, which the owner chose to keep |
| Commit metadata | pass | Author and committer use the GitHub no-reply address of the account that already owns the public repository. Time zone is +0000. The commit carries an SSH signature made by the cloud environment; it holds a public key only |
| Repository's own hygiene tests on the full history (3 commits) | pass | Part of the 47 passing tests |

Nothing in this commit exposes the training machine.

## The open question: `fetch-depth: 0` in CI

Confirmed: `actions/checkout@v4` without `fetch-depth` fetches one commit, so in CI the
commit-message and author tests read only the newest commit. A push of several commits
is checked at its tip only.

Not required for T3. Reasons: CI runs after a commit is already public, so it cannot be
the gate; the gate is the audit before each push, which reads the whole history, and the
same tests cover the whole history when run locally. Recommended all the same, and the
auditor would require it before the final audit (T6), because the README will point to
CI as evidence and a reader will assume it checks every commit. One thing to check when
it is added: on `pull_request` runs the checked-out commit is a merge commit made by
GitHub, and whether its author address passes the no-reply test was not verified.

## Not checked, and why

- **The match clip, a GPU, FP16 and the fine-tuned model.** The clip and the GPU are on
  the training machine, which is busy. `detect.precision: 16` has never been executed
  by anyone. This must be the first step of T4 or T5, before any number is taken.
- **Python 3.12.10 on Windows with the exact lock file.** The audit ran on Linux.
- **Whether any threshold or filter setting is good.** They are starting values. That
  is T4, on validation data only.
- **The real dataset split.** `tests/test_check_splits.py` was run (passes) and read,
  but not mutation-tested; it covers the script's logic on made-up files only.
- **The annotated video in a player.** One frame was extracted and looked at; the file
  was not played.
- **CI on GitHub for this commit.** It is not pushed. The CI commands were run locally.
