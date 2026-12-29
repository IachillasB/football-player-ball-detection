# T4 hand-off 2: fixes after audit round 1

_Edited after delivery, see `REDACTIONS.md`._

Role: implementer. `T4-audit-1.md` (added unchanged in this commit) rejected `96b6702`
with six required fixes. This commit answers all six and most of the suggestions.
`T4-handoff.md` is left as written; where the two differ, this file is newer.

Still true: **no evaluation has been run, the test split was not opened, no model
output on clip 117093 exists, nothing was run on a GPU.**

Commit: the commit that adds this file, on top of `96b6702`.

## Required fixes

| Problem | Change | Test |
|---|---|---|
| 1. Test run accepted an uncommitted config | `run_test` asks git about the config file, the thresholds file, `data` and every `ap_data` (`not_committed`); any that is untracked or outside the repository stops the run. A changed tracked file was already refused | `test_the_config_and_the_data_files_must_be_committed`, `test_not_committed_asks_git_about_every_file` (real git repository) |
| 2. Another `test_out` allowed a second run without a reason | An earlier run is looked for everywhere: every `STARTED.json` of a test run under the repository folder (data and run folders left out) and every one ever added in the git history, also if deleted since. `test_out` must lie inside the repository. `run_number` and `earlier_runs` count all of them | `test_an_earlier_run_is_found_whatever_output_folder_the_config_names`, `test_a_run_that_was_committed_and_deleted_still_counts`, `test_the_output_folder_must_be_inside_the_repository`, `test_test_runs_on_disk_are_found_in_any_folder_but_not_in_data` |
| 3. A foreseeable error spent the test set and lost the counts | Before `STARTED.json`: every model is loaded, its head flag compared with the validation run, its class ids checked against `class_map`; every `ap_data` must resolve, have a test folder with labels, and hold the same image names as the test folder of `data`. After the claim: the counts of a model are written before its AP starts; an error in AP is recorded as `ap_status` and the run goes on with the next model, then exits with an error | `test_foreseeable_failures_are_caught_before_the_test_set_is_claimed` (5 cases), `test_counts_survive_a_failure_in_the_ap_step`, `test_counts_are_on_disk_before_ap_starts` |
| 4. "Out" also hid balls the detector was never shown | `clip_result.json` and the header of `clip_table.md` state what "out" covers and that such frames are not in the recall. Frames labelled visible but outside the region are counted on their own. The labelled box side (the tolerance of the headline rule) and the number of raw frames before and after the stretch are written too | `test_the_clip_result_says_what_out_means_and_counts_balls_outside_the_region` |
| 5. Clip result not traceable to a model or to validation thresholds | `infer.py` writes the SHA-256 of the weights file to `run.json`. `evaluate.py clip` finds the model with that hash in the committed `configs/eval_thresholds.json` and stops unless the thresholds of the clip config equal that model's. Model name and hash go into the result and the table | `test_the_clip_is_not_counted_unless_it_traces_to_validation` (5 cases, among them the raw-confidence check that no test caught before), `test_the_run_records_the_hash_of_the_weights_file` |
| 6. Ball box size only on `[` `]`, ignored with Ctrl | Minus and plus buttons in the toolbar; `-`, `+` and `=` keys as well; a key with Ctrl and Alt together (AltGr on Windows) is no longer ignored | Static check in CI (`test_the_labelling_tool_has_size_buttons_and_lets_altgr_through`). Behaviour driven by hand in headless Chromium: buttons 8 to 10 to 9, keys, a `]` event with Ctrl and Alt changes the size, with Ctrl alone it does not, the stored ball box has the chosen side |

Each fix was broken on purpose once and the tests named above failed; restored after.
For fix 3 the first break (removing the write before AP) was not caught, which is why
`test_counts_are_on_disk_before_ap_starts` exists.

Problem 4 has a limit that code cannot remove: a ball that the labeller marks "out"
because the tool does not show that part of the frame cannot be told apart from one
that left the picture. Only balls labelled visible and then cut by the region are
counted separately. The result says so.

## Suggestions taken

- `git_state` no longer loses the first letter of the first changed file.
- `match_class` docstring matches what it returns.
- A warning is printed when a class has no true positive on validation.
- `evaluate.py clip --reason` records why a run is not the first.
- Labelling tool: the frame number changes only together with the picture, so a click
  cannot land on a frame that is not on the screen yet; the view opens on the whole
  region; supplied player boxes are light blue and thicker; the toolbar no longer
  jumps when referee mode is switched on (checked at 1920 px).
- `docs/labelling.md` explains the browser's "Upload files?" question.

## Suggestions not taken

- "Continue from a saved file" still replaces work in progress without asking, and a
  second save is named by the browser.
- A ball-only label file for tuning (options B and C of the open decision) is still not
  accepted by `load_clip_labels`. To be added only if B or C is chosen.
- `evaluate.py clip` records how many raw frames lie before and after the labelled
  stretch but does not demand any.
- The sentence the audit pointed to stays in `T4-handoff.md`, which is not edited
  after an audit. (It was removed later: [removed: a detail of the training machine].)

## How to check it

```
python -m pip install pytest==8.3.4
python -m pytest -q          # 138 passed, 1 skipped without numpy
```

Repeated by hand with Ultralytics 8.4.265 on CPU, pretrained `yolo26n.pt` and the
stand-in set of round 1, in a real git checkout: `test` refused an untracked config;
refused an `ap_data` without a test split before any folder was created; ran once;
refused a committed config with another `test_out`. No log of this is committed.

## Not done or uncertain

- Everything under "Not done or uncertain" in `T4-handoff.md` except the points above.
- What Chrome on Windows reports for AltGr is still unknown; the buttons do not depend
  on it.
- The history search uses `git log --all`; a test run that was never committed and then
  deleted from disk leaves no trace and cannot be found.
- `preflight_models` loads every model before the run, so all models are in memory at
  once. Fine for a few nano models; not measured on the 8 GB card.
- A raw clip run made before this commit has no weights hash and is refused. None exists.
