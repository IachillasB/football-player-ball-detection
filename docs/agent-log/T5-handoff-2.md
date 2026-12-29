# T5 handoff 2: follow-ups from audit round 1

Role: implementer. `T5-audit-1.md` accepted commit `05792e3`, which is now on `main`
with CI green. This second commit answers the follow-ups the coordinator selected from
that report, and one new fact: training uses `yolo26n`, not `yolo11n`. `T5-handoff.md`
is left as written; where the two differ, this file is newer.

Commit: the commit that adds this file, on top of `05792e3`.

## What changed

| Audit item | Change |
|---|---|
| Problem 1: `.dockerignore` protected the top folder only; key files not listed | `.dockerignore` is now an allow list: `*` first, then the seven files the Dockerfile copies. Nothing else reaches the build context, in any folder. The comment says this. The handoff claim "keeps data, runs, weights, video, images and `.git` out of the build context" was wrong for subfolders in `05792e3` and is true from this commit on |
| Problem 1: test checked strings only | `test_ignore_file_is_an_allow_list_of_exactly_the_copied_files` ties the list to the Dockerfile's `COPY` lines. `test_build_context_holds_only_the_copied_files` asks Docker itself: it plants 16 files (weights, video, images, key and certificate files, `.env`, `.git/config`, in the root and in subfolders, also inside `configs/` and `scripts/`), exports the context with `FROM scratch` and `COPY .`, and expects exactly the seven files. It is skipped where no Docker daemon runs |
| Problem 2: timings in `infer.detect_video` untested | New `tests/test_infer_timings.py`. torch, OpenCV, Ultralytics and the clock are replaced by stand-ins that move a counter by a known amount per stage, so the test knows what each stage must report and that the total covers decode, detect and track |
| Problem 2: `is_a_result` untested | The output document is now built by `benchmark.build_result`, which needs no torch. `test_a_smoke_run_is_never_marked_as_a_result` |
| Problem 3: precision reported as asked | `infer.loaded_precision` reads the `fp16` flag of the Ultralytics backend after the run. `precision` in `run.json` and in the benchmark output is that value; `precision_asked` is the request. A difference prints a warning and is listed under `warnings` in the benchmark output. Each repeat records its own `precision` |
| Problem 4: peak GPU memory only clean in the first repeat | Before each repeat: garbage collection, `torch.cuda.empty_cache()`, then the reset of the peak. The output has the reserved peak (`peak_gpu_memory_mb`) and the allocated peak (`peak_gpu_memory_allocated_mb`) |
| Note 5: settings behind a figure not all in the output | The output has the whole configuration of the run under `config`. The commit is not recorded: the image has no git |
| Note 6: processor model in `device` on a CPU | The benchmark output says `"cpu"` on a CPU. `run.json` of `infer.py` is unchanged |
| Note 7: README commands not valid in Windows shells | Commands are single lines with `${PWD}`, which PowerShell and Linux shells both accept. Not run on Windows |
| Audit reports | `docs/agent-log/T5-audit-1.md` and `docs/agent-log/T3-audit-2.md` added unchanged (compare with the auditors' copies) |

Output changes that a reader of old files must know: `warning` (text) became `warnings`
(list); `ball_filter` was replaced by the full `config`; on a CPU a request for FP16 is
now reported as `precision_asked: fp16` with a warning, as before, but `run.json` gained
the key `precision_asked`.

## The pretrained yolo26n

Checked with the Ultralytics release asset `yolo26n.pt`, on a CPU, Ultralytics 8.4.265:

- `infer.py` and `benchmark.py` run with it unchanged, outside the container and in the
  image with `--network none`. The COCO class map of `infer_pretrained_coco.json`
  applies (0 person, 32 sports ball). Container and host gave byte-identical
  `raw.jsonl` and `detections.jsonl` on both test clips.
- **The NMS settings still have an effect.** In this version a YOLO26 model loaded from
  a `.pt` file is run with ordinary non-maximum suppression unless `nms=False` is
  passed, and `infer.py` does not pass it. Evidence: the loaded model and the
  predictor's backend both report `end2end` false, and on 15 frames of the clip with
  people the number of raw boxes was 71 at `iou` 0.7 (the config value), 60 at 0.1 and
  249 at 0.95. `max_det` 3 gave 45. `yolo11n.pt` behaved the same way (70, 60, 235, 45).
- `agnostic_nms` true changed nothing for either model on that clip. This shows nothing
  either way: only persons were detected, so no box of another mapped class overlapped.
- The README states the NMS point. Nothing in the code had to change.

## How to check it

```
python -m pip install pytest==8.3.4
python -m pytest -q        # 72 passed, 1 skipped without numpy; 73 with numpy and Docker
                           # without Docker one more test is skipped
```

Docker: as in `T5-handoff.md`, with `yolo26n.pt` in place of `yolo11n.pt`. To see the
context by hand: plant files in a checkout, then

```
printf 'FROM scratch\nCOPY . /ctx\n' > /tmp/probe.Dockerfile
docker buildx build -f /tmp/probe.Dockerfile -o /tmp/ctx .
find /tmp/ctx -type f
```

## Claims

| Claim | Evidence |
|---|---|
| CI passed on `05792e3` | Check run "checks" on that commit on GitHub: completed, success |
| Only the seven copied files reach the build context | `test_build_context_holds_only_the_copied_files`, run here with Docker 29.10.2 |
| A `--no-cache` build from a fresh clone of this commit succeeds and runs both clips with `yolo26n.pt` and no network | Done in the cloud workspace, with the proxy arrangement described in `T5-handoff.md` |
| Each new test fails when its code is broken | Done by hand, each alone, file restored after: `total_ms` without decoding (1 test fails); `is_a_result` always true (1); `precision` taken from the request (1); `.dockerignore` of `05792e3` restored (2); an allow list with `!*.py`, `!configs`, `!scripts` in place of exact files (2) |

**No speed figure is claimed.** Everything ran on a cloud CPU.

## Not done or uncertain

- **Still never run on a GPU.** The precision read-back and the memory clean-up are
  therefore untested where they matter. On a CPU the read-back gives fp32, which is
  right. That the `fp16` flag of the backend is true on a GPU at FP16 was read from the
  Ultralytics source, not seen.
- If `fp16` cannot be read, `precision` is `"unknown"` and a warning is given. That
  would need looking into before any figure is used.
- Whether the memory clean-up gives equal peaks across repeats is unknown until a GPU
  run. If the model of the previous repeat is still referenced somewhere inside
  Ultralytics, the reserved peak would still carry over; the allocated peak is the
  second figure to compare.
- The fine-tuned model comes from `yolo26n`. Whether it also runs with ordinary NMS
  after training has not been seen: it does not exist yet. Check `end2end` in the first
  run with it, and repeat the `iou` comparison.
- The Docker context test runs in CI only if the runner has a working Docker daemon
  with buildx; otherwise it is skipped there, and the allow-list test still runs. Which
  of the two happens on GitHub is unknown until this commit is pushed.
- The timing test proves the bookkeeping of the clock, not that the real stages take
  the time they report. Check 9 of the audit covers that on a CPU; the GPU check is in
  the audit's list.
- Audit notes not addressed: `--device` accepts only a number or `cpu` (8); base image
  not pinned by digest, packages without hashes (8).
- Everything in "Not done or uncertain" of `T5-handoff.md` about the GPU, the CUDA
  build, the stock base image, the fine-tuned weights and the match clip still holds.
  Decided since: the headline speed is measured on Windows directly, with a run in the
  container as a second figure.
