# T4 audit, round 2 (preparation: evaluation code and labelling tool)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **rejected, on one point only** (fix 2 is incomplete, see Problem 1).
Fixes 1, 3, 4, 5 and 6 hold. Nothing that passed in round 1 is broken. Both commits
are safe to publish. **The labelling tool is ready for the owner to use.**

Commit audited: `332d568` on top of `96b6702` (round 1), fetched from the bundle into a
clean clone. Role: auditor; nothing was fixed here. `docs/agent-log/T4-audit-1.md` in
the commit is byte-identical to the report delivered in round 1.

Limits kept: cloud only, the training machine was not used, no real data, the test
split was not opened, nothing was pushed.

## The six required fixes

| Fix | Result | Evidence |
|---|---|---|
| 1. Config and data files must be committed | holds | Real git checkout, stand-in model: untracked config refused with "not committed in this repository"; staged or changed tracked files refused as before. With real Ultralytics: changed config refused until committed |
| 2. An earlier test run is found whatever the config says | **holds only partly** | Holds for a first run in `docs/`: another `test_out` in a committed config was refused; a run committed and then deleted was still found in the history; with a reason the record says `run_number` 2 and names the earlier run; `test_out` outside the repository refused. **Fails when `test_out` lies under a folder the search skips**: Problem 1 |
| 3. Foreseeable errors are caught before the test set is claimed | holds | Real Ultralytics 8.4.265, CPU, stand-in set: an `ap_data` without a test split was refused and no output folder existed afterwards. Then the run went through with AP per class and `ap_status` "ok". Read of the code: counts are written before AP, an AP error is recorded and the run ends with an error |
| 4. The clip result says what "out" covers | holds | End-to-end run on synthetic frames: `clip_result.json` and the header of `clip_table.md` state the two cases and that they are not in the recall, and count "marked out by the labeller" and "labelled visible but outside the region" separately. The box side used and the raw frames before and after the stretch are written |
| 5. The clip result traces to a model and to validation thresholds | holds | `run.json` of a real infer.py run holds the SHA-256 of the weights (equal to `sha256sum` of the file). `evaluate.py clip` refused the placeholder thresholds, naming the model and its validation values; ran once they were equal and committed; result names model and hash |
| 6. Ball box size without the bracket keys | holds | Headless Chromium: plus and minus buttons 8, 10, 9; `-` and `+` keys; a `]` event with Ctrl and Alt changes the size, with Ctrl alone it does not; the size is stored on the labelled frame, survives a reload, and reaches the result (side 8 to 10 px reported) |

## Regression checks

| Check | Result | Evidence |
|---|---|---|
| Tests | pass | 138 passed, 1 skipped, both with the system Python and with the pinned packages |
| Tests fail when the code is broken | pass, 13 of 13 | Deliberate breaks, each undone: 11 in the new code (commit check, earlier-run search on disk and in history, `ap_data` test folder, write before AP, threshold comparison, outside-region count, weights hash in infer.py and its check, `test_out` outside the repository, AltGr rule) and 2 repeated from round 1 |
| Counting unchanged | pass | Same independent recount as round 1: 9,000 comparisons, 0 mismatches. `metrics.py` changed in a docstring only |
| infer.py without a region | pass | `raw.jsonl` and `detections.jsonl` byte-identical to those of `1dbcace` on the same synthetic video |
| infer.py with the clip region | pass | `raw.jsonl` byte-identical to the round 1 run, whose coordinates were checked against a known position |
| `val` then `test` with real Ultralytics | pass | Thresholds written, test ran once, second run refused |
| Whole chain on synthetic data | pass | Frames from `extract_clip_frames.py`, labels made in the tool, detections from infer.py with the clip region, counts from `evaluate.py clip`: the pretrained model found the drawn ball in some frames and those were counted as true positives, so tool, detector and counting agree on frame numbers and pixels |
| Labelling tool, things that passed before | pass | Ball clicks within 0.3 px of the truth after zooming with the wheel; referee keyframes and the filled-in box between them correct; state identical after reload; complete file accepted by `load_clip_labels`; no page error, no network request |
| Labelling tool, changes | pass | The view opens on the whole region; two clicks sent before the next picture arrived both landed on the frame on screen and none on a frame not shown; the picture does not move when referee mode is switched on; supplied players are drawn light blue |
| Safe to publish, both commits | pass | Diffs and commit messages of `96b6702` and `332d568` scanned for drive and home paths, names, e-mail addresses, keys and links: only the noreply author lines and the session link the owner chose to keep. 16 text files, 195 KB in all, no image, video or weights. Outputs of the stand-in runs held no machine path |

## Problems (required fix)

**1. A test run written under an ignored folder is not found. High, small.**
`find_test_runs_on_disk` skips `data`, `runs`, `datasets`, `.venv`, `venv` and others,
those folders are ignored by git so the history search cannot see them either, and
`test_out` may point there because it is inside the repository. Reproduced with three
committed configs: `test_out` `runs/test-a` ran; `runs/test-b` ran with no reason
asked; `docs/test-run` ran with no reason asked. All three records say `run_number` 1
and list no earlier run. A result under an ignored folder also cannot be committed,
which the plan requires of every reported number. `test_out` must be refused when it
lies under a folder the search skips or that git ignores.

## Suggestions (not required)

- The config path is read relative to the working directory but checked for being
  committed relative to the repository. Started from another directory, a different
  file than the one checked could be read. Not reproduced; seen in the code.
- `evaluate.py clip`: a second run prints that `--reason` should be given but does
  not demand it.
- `docs/labelling.md` says to set the box size once but not how: the red square shows
  only on a frame that already has a ball label, and the tool moves on after each
  click. Add: click the ball, go back one frame, set the size, go on.
- The help text under the picture is now three lines; on a small window the last line
  may fall below the edge.

## What the hand-off says was left out

- Replacing work in progress through "Continue from a saved file", and the browser's
  name for a second save: acceptable, both need a deliberate action and the work is
  also kept in the browser.
- No ball-only label file for tuning: acceptable while option A stands. It must be
  added before B or C could be run; this is the only way the code still stands in the
  way of those two options.
- Frames before and after the labelled stretch are recorded, not demanded: acceptable,
  the result shows the numbers.
- All models are loaded before the run: not measured on the 8 GB card. Listed under
  not checked.
- A test run never committed and then deleted leaves no trace: no code can find it.
  The remedy is to commit the folder at once, as the command prints.

## Is the labelling tool ready?

Yes. Nothing in Problem 1 touches it. Three things the owner should know first:
set the box size on the first frame (click the ball, press the left arrow, use the
minus and plus buttons until the red square just holds the ball, then go on); zoom in
with the wheel before clicking, because the view opens on the whole region where the
ball is about 3 px; the tool has been driven by scripts on synthetic frames only, never
by a person on real footage, so the 25 to 30 minutes are an estimate.

## Not checked, and why

- Anything on a GPU or at FP16, and memory with several models loaded: no GPU here.
- Real H250 images, the real clip, real fine-tuned weights: out of bounds.
- A person labelling real footage; Edge; a real Chrome on Windows (what it reports for
  AltGr is still unknown, the buttons do not depend on it; display scaling above 100 %).
- Windows path handling in the new code (`not_committed`, the folder walk, `rel()`).
- `--draw` with `--start-frame`; size of the committed test predictions; tightness of
  the supplied player boxes. As in round 1.
