# T4 hand-off 7: R5 as the chosen model, and runs that survive a crash or a hang

_Edited after delivery, see `REDACTIONS.md`._

Implementer: T4 thread. Parent commit: d98ce1f (public main). Not pushed.
This commit replaces 5b029b1, which audit round 7 rejected (`T4-audit-7.md`) and which
is not to be published; the fixes are folded in and listed at the end.
No evaluation was run, the test split was not opened, no GPU was used. Everything
below was built and tried in a cloud checkout on CPU with stand-in images.

## What was asked

1. R5 becomes the chosen model in `configs/eval.json`; R0, R1, R2 stay for comparison.
2. Reconsider the clip scale for a model trained at 1280 px, with the reason, before
   any clip run.
3. Training met out-of-memory errors with the card far from full, and processes that
   hang afterwards. Check that the GPU runs, above all the one test run, survive that
   without spending the test set or losing results; correct memory reasoning.

## Facts used (from the training thread, read from its files and logs; not audited)

- R5: `runs/r5_1280/weights/best.pt`, imgsz 1280, training batch 4,
  SHA-256 b01c25596c713e3cfa994f87acc9d56fdf147d22c8a1f2757d142ebe75a3776f.
- R5's results.csv numbers: separate validation of best.pt, 1280 px, batch 4. That
  call completed twice. In-training validation (batch 8) completed 26 times, failed once.
- R5 error 1: in-training validation after epoch 11, batch 8, PyTorch peak reserved
  2,992 MB, memory use of the 8,192 MiB (8.0 GiB) card flat and far below its size. Error 2: in training, epoch 14,
  batch 4, peak 3,114 MB, card flat again. Both times the error was
  raised and the process then stayed alive a little over two minutes until the queue
  stopped it. With R2's error and one in a resume test: four, cause unknown.
- The training queue found hangs through a marker file written at the end of the work
  plus "still alive 120 s later"; a hard exit inside the process did not help.

## What changed

**`evaluate.py`**

- Every model of `val` and `test` runs in a process of its own
  (`evaluate.py _model ...`, started by `run_model_supervised`). `supervise` watches a
  heartbeat file that the process rewrites after every image and every AP batch.
  Three ways out besides a clean end: the process exits with an error ("crashed"); the
  heartbeat is older than `hang_timeout_s`, default 300 ("hung"); the process has
  written "ended ok" or "ended failed" and is still alive 60 s later (the pattern seen
  in training). In the last two cases the process tree is stopped (`taskkill /PID n
  /T /F` on Windows, only the process started here). Then the model is started again,
  up to `max_attempts` (default 3).
- `model_step` saves the counts and the prediction files of a model before AP, in
  `part_<model>.json`, written through a temporary file. A restarted model keeps
  saved counts and repeats only the AP step. A finished model is never run again.
- Each interruption is recorded in the result: model, attempt, what happened, exit
  code, whether "out of memory" is in the log. The error text itself is not copied
  (it can hold paths of the machine): `ap_status` is now "FAILED: <error type>" and
  the full text stays in the uncommitted work folder (`runs/eval/log_*.txt`).
- `test --continue-reason "..."` finishes an interrupted test run. Refused unless the
  newest test folder has a STARTED.json, is not finished, and commit, config file hash,
  thresholds file and thresholds are those it recorded. It reuses the folder, scores
  only unfinished models, and writes the reason to `CONTINUED.json` and the result.
  It cannot be combined with `--rerun-reason`.
- The process of one model reaches the test folder only if the output folder holds a
  STARTED.json of the current commit; called by hand without one, it refuses.
- Prediction for the counts is now one image per call (before: `batch` images per
  call). Reasons: it is what `infer.py` does on video, and several images of
  different sizes in one call are padded differently from a single image. `batch` now
  applies to the AP validation only. **This changes what the counts would have been**
  had the old code been run; nothing was run with it.
- `val` writes nothing unless every model finished, and can be repeated freely.
- The supervising process no longer starts CUDA itself; the GPU name is recorded by
  the model process.

**`configs/eval.json`**: R5_1280 (chosen, imgsz 1280), R2_960, R1_baseline,
R0_pretrained (comparison only). `batch` 4, `hang_timeout_s` 300, `max_attempts` 3.
The description no longer calls the batch a memory precaution: nothing shows that a
smaller batch avoids the error. Batch 4 is R5's own validation batch, so `val` should
reproduce R5's results.csv AP; the procedure makes that a check.

**`configs/clip_117093.json`**: imgsz 6464 (scale 2) instead of 4864 (1.5). At 1280
the training ball is 14.7 px at the median and 9.6 px at the 10th percentile (twice
the 640 figures of the inspection file; derived, not a line of that file). The clip
ball, about 6 px (estimate), would be about 9 px at 1.5, below that 10th percentile,
and about 12 px at 2. The rule for the measured label size is now: largest of 2,
1.75, 1.5, 1.25, 1 with labelled side x scale at most 14.7 px.
Memory reasoning corrected: the earlier text let an out-of-memory error alone step
the size down. That is withdrawn, because such errors occur with the card far from
full. Whether a size fits is now measured (`scripts/blank_pass_memory.py`) against a
budget of 5,632 MB peak reserved, fixed now; an out-of-memory error at a size within
the budget means "run the same size again", at most three attempts.

**New scripts**: `scripts/run_limited.py` (time limit for GPU steps without a
heartbeat: the memory pass and `infer.py` on the clip; a hang there loses only time)
and `scripts/blank_pass_memory.py`.

**Docs**: `docs/test-procedure.md` (four models, R5 AP check after `val`, what to do
when the run is interrupted), `docs/labelling.md` (memory pass, time limit), README.
`docs/agent-log/T4-audit-6.md` added unchanged.

## Answer to question 3

- Before this commit: a crash in prediction ended the session with STARTED.json and
  nothing else; a hang would have held the GPU until someone noticed; either way the
  test set was spent and the only way on was `--rerun-reason`. So no, it did not
  survive it.
- Now: a crash, a hang, or a process that does not exit costs one restart of one
  model and is recorded. If all attempts fail, or the session dies, the same run can
  be finished. The test set is still claimed once and the claim is never undone.
- `evaluate.py clip` uses no GPU. `infer.py` on the clip has no watchdog of its own;
  it is run under `run_limited.py` and may be repeated.

## How it was checked

- 170 tests pass, 1 skipped (pinned environment and system Python). New tests: the
  supervisor with real child processes (ok, crash, silent hang, slow but alive, reports
  its end and does not exit); retry after a hang; continuation (finishes, keeps
  finished models byte for byte, refused when commit, thresholds or config changed,
  when nothing is started, when the run is finished, together with a rerun reason);
  the model process refuses the test folder outside a started run; error notes carry
  no message text; prediction is one image per call.
- 13 deliberate breaks of the new safeguards: 12 caught by a test. Not caught: letting
  the test command start the process of an already finished model; `model_step` then
  still does nothing for it (second layer), so no observable difference.
- Real Ultralytics 8.4.265 on CPU, fresh clone, pretrained yolo26n, 3 stand-in images,
  two models (one with AP): `val` ran; `--check-only` passed; in the test run the first
  model's process was frozen (SIGSTOP) and stopped after 30 s as "hung", the second
  model's process was killed and recorded as "crashed", both finished on attempt 2,
  result complete, no process left. In a second run (with a rerun reason) the
  supervising process and the model process were killed mid-run: a plain `test` was
  refused, `--continue-reason` finished it, the finished model's file was unchanged.
  `--continue-reason` on a finished run and a hand call of `_model` were refused.
  The AP validation calls the heartbeat once per batch.

## Not checked, and limits

- Nothing ran on Windows or on a GPU. `taskkill` is the path there; the tests used
  the Linux path. Step 3 of the procedure exercises Windows git checks only. Suggest
  a rehearsal of `val` on the training machine before the test run: it uses the same supervisor and
  spends nothing.
- `scripts/blank_pass_memory.py` has never run on a GPU (it refuses on CPU; only its
  verdict function is tested).
- A CUDA error that makes a process hang inside one image without raising is covered
  by the 300 s silence rule only; that costs five minutes per event.
- If the same model fails three times and again after continuing, the run stays
  unfinished for that model; the others are complete and reported.
- [removed: a detail of the training machine] The memory budget of 5,632 MiB is unchanged.
- 6464x1280 per frame is slow; no speed figure may be taken from the clip run.
- Scale 2 enlarges the players too (median height about 91 px); how that compares
  with player sizes in H250 at 1280 px was not measured.
- Step 4 of the procedure (`make_coco_id_labels.py --split test`) is still unchecked:
  the training commits are not on main.
- Still open with the owner: the hand labels, and the card on ball filter values.

## Fixes after audit round 7 (folded into this commit)

1. **The model process inside a started test run.** `evaluate.py _model --mode test`
   now holds to what `--continue-reason` holds to: the commit of STARTED.json, no
   uncommitted change to a tracked file, a committed config file whose path and hash
   are those in STARTED.json, thresholds for the model in STARTED.json, and the part
   file `part_<model>.json` in the folder of the run and nowhere else. Tests cover each
   refusal and that nothing is read or written; five deliberate breaks, all caught.
   Rehearsed with real Ultralytics after an interrupted run: the audit's call with an
   uncommitted copy of the config at image size 320 was refused, and so was the
   committed config with `part_peek.json`; the folder was unchanged both times.
   What this does not stop: a person who edits the code can always read the files.
   The guard is against mistakes and shortcuts, not against intent.
2. **Procedure.** Step 7 now says to commit once the run is finished, and that an
   unfinished run is continued first and committed afterwards; the section on
   interruptions says "commit nothing" first.
3. **Wording.** Card 8,192 MiB (8.0 GiB); the budget is unchanged. The sentence in
   `docs/test-procedure.md` was reworded as asked. (Figures removed here: [removed: a detail of the training machine].)
4. From the suggestions: `--continue-reason` refuses while a heartbeat file of a test
   model process is younger than 60 s and does not say "ended" (rehearsed: refused
   straight after the processes were killed, accepted a minute later). Not taken up:
   `--check-only` with `--continue-reason`, prediction files through a temporary file.

## After audit round 8 (separate commit on d3951c1)

Round 8 accepted d3951c1 (`T4-audit-8.md`, added unchanged) with one observation: the
model process trusted any folder given as its output folder, so a copy of STARTED.json
elsewhere let a hand call read the test folder. Closed: in a test run the model process
accepts only the test output folder that the config names, or its numbered reruns
(`<folder>-2`, ...). Test added (four other folders refused, nothing read or written, a
numbered rerun accepted); removing the check makes it fail. Rehearsed with real
Ultralytics on CPU: a normal test run and a rerun with a reason still finish, and the
auditor's call with a copied STARTED.json is refused with the folder left as it was.
Still true: a STARTED.json written by hand into the configured folder before any run
would open it; that folder then counts as a test run for the guard, and it takes
intent. 170 tests pass, 1 skipped.
