# T4 audit, round 1 (preparation: evaluation code and labelling tool)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **rejected**

Commit audited: `96b6702` on top of `1dbcace` (public main), fetched from the bundle
into a clean clone. Role: auditor with fresh context; nothing was fixed here.

The counting, the threshold choice, the region mapping and the labelling tool's saving
all hold up. The rejection rests on the one-time test guard, which can be passed in
two ways that I reproduced, on a crash path that spends the test set, and on three
smaller points that would cost the owner time or weaken a published number. All six
are small changes.

Limits kept: cloud only, the training machine was not used, no real data, the test
split was not opened, nothing was pushed.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Tests, system Python (no numpy) | pass | `python -m pytest -q`: 117 passed, 1 skipped |
| Tests, pinned packages of `requirements-docker.txt` (torch 2.16.0, ultralytics 8.4.265) | pass | 117 passed, 1 skipped |
| Tests fail when the code is broken | pass, 11 of 12 | 12 deliberate breaks, each undone: region offset, FN count, tie rule, half-inside rule, test reading the validation folder, rerun refusal, dirty-tree refusal, ignore regions, centre rule, filter step order, start frame were all caught. Not caught: the check that raw detections were saved at or below the thresholds used on the clip (`run_clip`, `lowest`) |
| Counting is correct | pass | Independent brute-force recount written for this audit: 9,000 comparisons (300 random cases, 3 match rules, 2 classes, 5 thresholds, with ignore regions), 0 mismatches in TP, FP, FN, ignored |
| One matching serves every threshold | pass | Follows from the above (the recount matches again at each threshold). Also holds for NMS: a box is only suppressed by a more confident one |
| Threshold choice uses validation only | pass | `run_val` reads `folders["val"]` only; with real Ultralytics on a stand-in set the only folder predicted was `valid` |
| `val` and `test` run with real Ultralytics 8.4.265 | pass (CPU, stand-in data) | Pretrained `yolo26n.pt`, 6 + 6 copies of the two packaged sample images, labels made up. Thresholds and results written; `test` ran once; second run refused. AP path with a COCO-id label set and `ap_classes` [0, 32] returned per-class AP. `end2end` read False |
| Test refused with thresholds untracked, staged only, tree dirty | pass | Real git checkout with stand-in model: all three refused before any read |
| `STARTED.json` exists before the first test read | pass | Read of `run_test`; test with recorder; a crashed run blocks the next |
| Test guard holds against a second run | **fail** | Problems 1 and 2 |
| Test cannot fail for a foreseeable reason after it is claimed | **fail** | Problem 3 |
| infer.py unchanged without a region | pass | Old (`1dbcace`) and new infer.py on the same synthetic video, pretrained weights, CPU: `raw.jsonl` and `detections.jsonl` byte-identical. `run.json` gains `start_frame`, `roi`, `analysed_width`, `detect_config.roi` and nothing else changes |
| Region coordinates map back to the whole frame | pass | Synthetic 4096x1080 video, a sample image pasted at a known, moving position; `configs/clip_117093.json` region at `imgsz` 3232, `--start-frame 3`. Boxes minus the paste offset agree with a direct prediction on the pasted image within a few pixels in every frame, so both the offset and the frame numbers are right |
| Frame extraction matches infer.py frame numbers and pixels | pass | `extract_clip_frames.py` on a synthetic video: a drawn 6 px ball lands at the expected pixel of the cropped PNG; refuses a non-empty folder |
| Labelling tool saves what was clicked | pass | Headless Chromium, 30 synthetic frames: 6 ball clicks within 0.4 px of the truth, `H`, `O`, three referee keyframes (the filled-in box at a frame between is where the referee is), one ignore region. No page error, no network request |
| Work survives a reload | pass | After reload and reopening the folder the state was identical. A different browser profile sees nothing, as expected, and "Continue from a saved file" restores everything there |
| Incomplete label file is refused by evaluate.py | pass | File saved with 22 frames unlabelled: refused. Complete file: accepted |
| Clip counts honest about balls outside the region | **fail** | Problem 4 |
| Clip result traceable to a model and to validation thresholds | **fail** | Problem 5 |
| Labelling tool usable as documented | **fail** on one point | Problem 6 |
| Safe to publish | pass | Diff and commit message scanned for drive and home paths, names, e-mail addresses, keys, tokens, addresses and links: none. 14 text files, largest 37 KB, no image, video or weights. The labelling tool loads nothing from outside. Outputs written by evaluate.py on the stand-in run held no machine path. Author identity is the GitHub noreply one |

## Problems (required fixes)

**1. The test run accepts a config file that is not committed. High.**
`git_state` ignores untracked files and only the thresholds file is checked for being
tracked. With `configs/eval_real.json` untracked and the thresholds committed,
`evaluate.py test --config configs/eval_real.json` ran, and `STARTED.json` records a
commit that does not contain the config it names. The models, class maps, data file and
AP settings of the one test run would then not be in the repository. The placeholder
`configs/eval.json` makes a new, uncommitted file a likely thing to happen. The config
file and the data files it names must be committed and unchanged before the run.

**2. A second test run needs no reason if the output folder differs. High.**
The guard looks only at `test_out` of the config in hand. After a first run in
`docs/test-run`, a config with `"test_out": "docs/test-run-b"` ran the test split again
with no `--rerun-reason` and no trace of the first run in its record
(`run_number` 1, `earlier_runs` empty). Combined with problem 1 that config need not
even be committed. An earlier test run must be found whatever the config says.

**3. A foreseeable error spends the test set and loses the counts. High.**
`check_ready_for_test` does not look at `ap_data`. With an AP data file that has no
`test:` entry, the run wrote `STARTED.json`, predicted the test images, and then died
in `model.val` with `'test:' images not found`. `test_result.json` did not exist, so
the precision and recall already computed were gone, and the next attempt needs a
rerun reason. This is the likely case for the pretrained model: its COCO-id label set
was made for validation. Before `STARTED.json`: every model's `ap_data` must resolve
with a test split, each model must load and its head flag and class ids must be
checked (the head check now runs after the claim). The counts of a model should be on
disk before its AP is computed.

**4. The clip result does not say that "out" includes balls the detector was never shown. Medium.**
The tool shows only the region, the guide tells the labeller to mark a ball above or
below it as "out", and `clip_truth` turns a ball less than half inside into "out" as
well. Such frames leave the recall denominator. A lofted ball above the players is
exactly that case on a fixed panoramic camera. `docs/labelling.md` and the hand-off
say this, but `clip_result.json` (its `notes`, its `ball_frames`) and the header of
`clip_table.md` do not, and those are what the README will quote. The generated result
and table must state that "out" covers both out of the picture and outside the analysed
region, and must count the frames that `clip_truth` moved to "out" on their own.

**5. A clip result cannot be traced to a model or to the validation thresholds. Medium.**
`run.json` of infer.py holds the weights file name only, and every run's file is called
`best.pt`. `evaluate.py clip` records no hash and does not compare the thresholds in
the clip config with `configs/eval_thresholds.json`, yet it labels the row
"class thresholds from validation". Nothing stops thresholds chosen while looking at
the clip from carrying that label. The clip result needs the weights hash, and the
thresholds must be checked against (or taken from) the committed validation thresholds
of that model.

**6. The ball box size can only be set with `[` and `]`, and the tool ignores them when Ctrl is reported. Medium, before the owner labels.**
The key handler returns on `ctrlKey`. Reproduced: a `]` key event with Ctrl and Alt set
leaves the size at 8; a plain `]` changes it. On Windows, keyboard layouts that put the
brackets on AltGr have long reported AltGr as Ctrl+Alt. I
could not confirm what the current Chrome reports, so this is a risk, not a certainty.
There is no other way to set the size, and the size sets the tolerance of the headline
ball rule and both IoU rules. A control that does not depend on those keys is needed.

## Suggestions (not required)

- `git_state`: the first changed file loses its first letter in the message
  ("valuate.py"), because the output is stripped before the two status columns are cut.
- `match_class` documents a `missed` entry that it does not return.
- Add a test for the raw-confidence check in `run_clip` (the one break not caught).
- A class with no true positive on validation gets threshold 0.05 without a warning
  (seen on the stand-in set). Print one.
- Check that the `val` and `test` folders of each `ap_data` hold the same image names
  as those of `data`, so AP and the counts cannot come from different images.
- `evaluate.py clip` does not check that the raw run covers frames before and after the
  labelled stretch; the 25 frames either side exist only in the guide.
- The headline ball tolerance is the hand-set box size (3 to 40 px allowed, default 8
  for a ball estimated at 6). Write the box size used into the result and the table.
- A second clip run needs only another `--out`. The reason asked for in the message is
  not recorded anywhere by the code.
- Labelling tool: the view opens on the top-left corner at zoom 2 and the ball is under
  2 px in the overview, so finding it the first time means zooming out; the supplied
  player boxes are thin green lines on a green pitch; the toolbar wraps and the picture
  jumps down when referee mode is switched on at 1920 px width; a click made before the
  next frame has been decoded is stored on the next frame's number; "Continue from a
  saved file" replaces the work in progress without asking; a second save is named
  `... (1).json` by the browser.
- `docs/labelling.md`: say that Chrome asks "Upload N files to this site?" when the
  folder is opened and that nothing leaves the computer.
- The hand-off mentioned a detail of the training machine in a public file
  ([removed: a detail of the training machine]).

## The open filter decision (A, B or C)

Not decided here. The code blocks none of the three. A is what is implemented. B and C
would run through the same commands with another label file and output folder, but
need small additions: a written rule and a command for choosing values (the present
table changes one value at a time on a fixed list and is labelled as not used for any
choice), and a way to accept a ball-only label file (`load_clip_labels` demands
`referees_done` on every frame, so a ball-only tuning clip would need the box ticked
untruthfully).

## Not checked, and why

- Anything on a GPU or at FP16, including `quantize=16` in `predict` and `val`: no GPU
  here, and the training GPU is busy.
- Real H250 images, the real clip, real fine-tuned weights: out of bounds for this audit.
- A person labelling real footage, and the time estimate of 25 to 30 minutes.
- Edge, and a real Chrome on Windows (file dialog, AltGr, display scaling above 100 %).
- Windows path handling in `rel()` (the other-drive branch) and `labels_dir_of`.
- `--draw` with `--start-frame` (the video was written; the picture was not inspected).
- Size of the committed test predictions on 2,692 images.
- Whether the supplied player boxes of the clip are tight enough for IoU 0.5.
- Memory use of a 3232x640 input on the 8 GB card.
