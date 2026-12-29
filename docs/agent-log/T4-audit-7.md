# T4 audit, round 7 (R5 as the chosen model, clip scale 2, watched processes)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **rejected**. The restart and continuation logic does what it claims and the
one-time guard holds through every path of the `test` command that was tried. One way
around the guard was found in the new internal command (Problem 1), one step of the
procedure defeats the continuation (Problem 2), and two sentences need correcting
before they are public (Problem 3). All are small. The config values, the scale and
the reasons for them are sound.

Commit audited: `5b029b1` on top of public main `d98ce1f`, fetched from the bundle into
a clean clone. Role: auditor; nothing was fixed here. `docs/agent-log/T4-audit-6.md` in
the commit is byte-identical to the report delivered in round 6.

Limits kept: cloud only, no GPU, the training machine was not used, no real data, the
test split was not opened, nothing was pushed. R5's training figures are taken as
reported; its training results have not been audited.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Tests | pass | 169 passed, 1 skipped, system Python and pinned packages |
| Tests fail when the safeguards are broken | pass, 8 of 8 | Continuation with changed commit or thresholds allowed; commit check of the model process off; finished run continuable; both reasons at once; earlier-run check off; model process without a started run; saved counts recomputed; hang never detected. Each caught, each undone |
| A crash costs one restart, not the test set | pass | Real Ultralytics 8.4.265, CPU, 120 stand-in images, three models, real processes. The process of model A was killed: recorded "crashed", exit code -9, finished on attempt 2 |
| A hang is ended | pass | The process of model B was frozen: stopped after 30 s without a heartbeat (the limit set for this trial), recorded "hung", finished on attempt 2 with AP |
| A cut-off session can be finished and only finished | pass | Supervisor and the process of model C killed together. No process left. Result on disk: A and B complete, C unfinished, no finish time. Plain `test`: refused, test set already used. `--continue-reason`: scored C only; the files of A and B were byte-identical before and after (SHA-256); reason in `CONTINUED.json` and in the result; C's counts equal A's (same weights), so a restarted model gives the same numbers |
| Continuation cannot become a second run | pass | Refused: on a finished run; together with `--rerun-reason`; after the thresholds were changed and committed ("git_commit, thresholds changed"); when no run was started (test). After finishing, plain `test` is still refused |
| The claim itself | pass | Unchanged code path: `STARTED.json` is written before any model process starts; the model process refuses the test folder when no run is started |
| The test set cannot be read outside a guarded run | **fail** | Problem 1 |
| The procedure is safe as written | **fail** on one step | Problem 2 |
| Counting unchanged | pass | `metrics.py` identical; independent recount repeated: 9,000 comparisons, 0 mismatches |
| `infer.py`, `postprocess.py`, the labelling tool | pass | Identical to round 6 |
| `configs/eval.json` is what the code expects | pass | Loads: R5 at 1280, R2 at 960, R1 and R0 at 640, batch 4, hang limit 300 s, 3 attempts |
| Clip scale 2: arithmetic and reason | pass | Twice the 640 line of `data_manifest/h250_inspection.txt` (7.33 and 4.78) is 14.7 and 9.6 px; the 960 line of the same file is exactly 1.5 times the 640 line, so the factor is right. A 6 px ball is 9 px at 1.5 (below the 10th percentile) and 12 px at 2 (inside the range). 6464x1280 is 8.27 megapixels, 8.98 times a 1280x720 image. Rule bounds 7.3, 8.4, 9.8, 11.7 px and sizes 6464, 5664, 4864, 4064, 3232 recomputed |
| Scale 2 through the code | pass | Letterbox gives 6464x1280. infer.py with the committed clip config on the synthetic 4096x1080 video: the person is found at the known paste position in whole-frame pixels; `analysed_width` stays 3232. Whole process on CPU peaked at 2.0 GB (not a GPU figure) |
| Memory decided by measurement, not by an error | pass as a rule | Sound given four errors with the card far from full. `blank_pass_memory.py` reads no video and keeps no detection. It refuses without a GPU, so it was not run |
| `run_limited.py` | pass on Linux | A 30 s command was stopped after 2 s with exit code 124; a command's own exit code is passed through |
| Results hold no machine path | pass | The val and test results of the trial runs contain no path outside the repository; error text is not copied into results |
| Safe to publish | **one sentence to change** | No drive or home paths, names, e-mail addresses, keys or links in the diff or message, apart from the noreply author lines and the session link the owner chose to keep. Twelve text files. See Problem 3 for the sentence |

## Problems (required fixes)

**1. The model process reads the test set with any config once a run is started. High, small.**
`evaluate.py _model --mode test` checks that the output folder has a `STARTED.json` of
the current commit, and nothing about the config. Reproduced after an interrupted run,
at the same commit: called by hand with an uncommitted copy of the config at image
size 320 and `--part docs/test-run/part_peek.json`, it predicted the test images,
counted them and wrote the counts. It also wrote `predictions_C_plain_part01.jsonl`,
the official prediction file name of that model; for a finished model that would
replace committed evidence with predictions made at other settings. No reason is
asked and nothing records it except the stray file. The window is from the claim to
the commit of the result, which is exactly when test numbers are on screen. The model
process must hold to what `--continue-reason` holds to: the config file hash recorded
in `STARTED.json`, a clean tree, and the part file name that belongs to the model.

**2. Committing an unfinished run makes it impossible to finish. Medium, one sentence.**
Reproduced: after `git add docs/test-run; git commit`, `--continue-reason` is refused
with "git_commit changed", and only `--rerun-reason` is left. Step 7 says to commit
the result "at once, whatever it shows", and the section on interruptions does not say
that continuing comes first. Someone following step 7 after "did not finish" turns a
recoverable interruption into a second test run. The procedure must say: when the run
is unfinished, continue first and commit afterwards (or the code must accept a commit
that adds only the run folder; the first is simpler).

**3. Two sentences in public files. Low.**
- `configs/clip_117093.json` and `configs/eval.json` give the card as "8.2 GiB"; it is
  8,192 MiB, which is 8.0 GiB, and figures derived from it were off by 0.1 GiB. The
  budget itself need not change. (Other figures removed here: [removed: a detail of the training machine].)
- `docs/test-procedure.md` said more about the training machine than a public file
  should. The owner's condition for a public repository was that nothing about their
  computer goes into it. (Shortened: [removed: a detail of the training machine].)

## Windows, as far as the code shows

Nothing ran on Windows. Read for Windows behaviour:

- Stopping: `taskkill /PID n /T /F` on the process started here. `/T` matters, because
  the Python of a virtual environment on Windows is a launcher that starts the real
  interpreter as a child; killing the launcher alone would leave it. Correct as written.
- The heartbeat file is rewritten by the model process while the supervisor reads its
  time and text. Python opens files on Windows with sharing allowed, and a failed read
  is caught, so this should not raise. Not exercised.
- Result parts are written to a temporary file and moved over the old one; that works
  on Windows as long as no other process holds the file. Two processes of the same
  model would collide on the same temporary name (see the first suggestion).
- A killed supervisor does not take its model process with it on Windows. The process
  goes on, and nothing stops it if it hangs. The procedure tells the operator to look
  for it; the code does not.
- Output of the model process goes to a log file in the work folder. If Ultralytics
  prints characters the Windows default encoding lacks, the process could fail on a
  print. Step 1 (`val`) uses the same process and would show it without spending
  anything.

Step 1 of the procedure therefore doubles as the Windows rehearsal of the supervisor,
except for the stopping path, which only runs if something hangs or crashes.

## Suggestions (not required)

- `--continue-reason` should refuse while a heartbeat file of that run is fresh, so
  that a model process left alive by a cut-off session cannot run beside its
  replacement (two jobs on the GPU, two writers of the same files).
- Rehearse the stopping path on the training machine once, during `val`: stop one model
  process by hand and see that it is recorded as crashed and restarted. `val` may be
  repeated, so this spends nothing.
- `--check-only` together with `--continue-reason` reports "everything is in place"
  without looking at whether the run can be continued.
- Prediction files are written directly, not through a temporary file like the parts.
- The labelling tool starts with a box of 8 px. Under the new rule that gives scale
  1.75, not 2. As in round 5: the box size must be set with care.
- The first AP pass on a split builds a label cache in the model process with no
  heartbeat until the first batch. On 2,700 images this should take seconds; `val`
  on the training machine will show whether it comes near the 300 s limit.

## Not checked, and why

- Anything on Windows or on a GPU: `taskkill`, the launcher, FP16, `blank_pass_memory.py`,
  memory and time at 6464x1280.
- R5's training results, its hash, and the account of the four out-of-memory errors:
  reported by the training work, not audited, and its commits are not in the cloud.
- That `val` reproduces R5's AP in `results.csv`: no real data here. The procedure
  makes it a check.
- How player sizes at scale 2 compare with the training data: not measured by anyone.
- Step 4 of the procedure (`make_coco_id_labels.py --split test`): still not in the tree.
- Everything listed as not checked in rounds 1 to 6.
