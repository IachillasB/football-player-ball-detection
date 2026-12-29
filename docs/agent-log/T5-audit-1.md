# T5 audit, round 1: Docker image and speed benchmark

_Edited after delivery, see `REDACTIONS.md`._

- **Verdict: accepted** for what the commit can show without a GPU, and **safe to publish**.
  One fix is asked for in a follow-up commit (problem 1). T5 as a whole is not finished:
  no speed figure exists, and the list in "To check once the GPU is free" is open.
- **Commit audited:** `05792e3` (parent `33dd536`, the public main at the time).
- **Task audited:** T5. Acceptance line in the plan: "Clean build runs on a sample."
- **Role:** auditor, fresh context. Read: the commit, `docs/agent-log/T5-handoff.md`, the
  repository. Not read: the implementer's conversation. Nothing was fixed or pushed.
- **Where:** a cloud workspace, CPU only, Docker 29.10.2, behind a proxy that replaces
  TLS certificates. The training machine was not used.

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Bundle holds one commit on top of the public main | pass | `git bundle verify`; `git rev-list --count 33dd536..05792e3` gives 1 |
| 2 | Tests pass from a clean checkout | pass | `python -m pytest -q`: 65 passed (numpy present here; CI without numpy skips 1). `compileall` of all scripts including `benchmark.py`: clean |
| 3 | Tests fail when the code is broken | partly | Nine changes, one at a time, each undone. Caught: warm-up frames kept (3 fail), fps as mean of rates (2), headline as best repeat (1), minimum frames lowered (1), `*.pt` removed from `.dockerignore` (1), unpinned requirement (3), `USER` removed (1). **Not caught:** decoding left out of `total_ms` in `infer.py`; a smoke run marked as a result. See problem 2 |
| 4 | **Acceptance: clean build runs on a sample** | pass | `docker build --no-cache` from a fresh clone of `05792e3`: success, 9.71 GB on disk, 3.35 GB compressed. Then, all with `--network none`: help text; synthetic clip written in the container (150 frames); `infer.py` wrote `raw.jsonl` and `detections.jsonl` (150 lines each), `run.json`, `annotated.mp4`; `benchmark.py` wrote its JSON. As in the handoff, the base image was replaced at build time by a local copy carrying the proxy certificate; the committed Dockerfile was used unchanged |
| 5 | Container output equals a run outside it | pass | Same pinned packages in a virtual environment (Python 3.13) against the container (Python 3.12.16), CPU. `raw.jsonl` and `detections.jsonl` byte-identical (`cmp`) for the synthetic clip and for a 140-frame clip made by sliding the Ultralytics sample image over a grey background (958 raw player boxes, 420 with track ids). Neither clip is in the repository |
| 6 | Image holds no weights, video or data | pass | `/app`: 3 Python files, 2 configs, 1 script, the requirements file. `find` for `*.pt`, `*.mp4`, `*.onnx`: nothing. The only images are the two sample pictures inside the Ultralytics package |
| 7 | Container is not root; packages complete | pass | `id`: uid 1000. `pip check`: only the expected line (Ultralytics asks for `opencv-python`; the headless package is installed). 48 packages, all pinned with `==` |
| 8 | Change to `infer.py` leaves results alone | pass | Diff read: one new optional argument, five clock readings, one `append`. `detect_video` called with and without `timings` on both clips: identical frames and cuts. `infer.py` itself never passes `timings` |
| 9 | Timing covers the whole loop | pass on CPU | Sum of `total_ms` over all frames divided by the loop's own wall clock: 1.0000 and 1.0003 on the two clips, so nothing in the loop escapes the per-frame clock. Median stage times add up to the end-to-end median within 0.1 ms. Model-only time is below detect time in every repeat |
| 10 | Warm-up | pass by reading | First 20 frames dropped (`summarise`, tested). Ultralytics 8.4.265 also runs its own model warm-up inside the first call, which falls in those frames. The model is loaded again for each repeat, and each repeat drops its own warm-up |
| 11 | GPU synchronisation | pass by reading, **not run** | `ultralytics/utils/ops.py` in the pinned version: `Profile.time()` synchronises the CUDA stream before reading the clock, so `speed["inference"]` waits for the GPU. The end-to-end clock stops after `result.boxes.cpu().numpy()`, which also waits. Reasoned from the source only; no GPU was available |
| 12 | Image size and precision are reported | pass | Output has `device`, `gpu`, `imgsz`, `precision`, `precision_asked`, `batch`, source width, height and fps, `in_container`, `system`, versions, and lists of what the end-to-end figure includes and leaves out. `--precision 16` on a CPU gave `"precision": "fp32", "precision_asked": "fp16"` |
| 13 | Short clips | pass | Below 100 timed frames: refused (tested). A 150-frame clip with `--frames 500` runs on 130 timed frames and records both `timed_frames` and `timed_frames_asked`, as the handoff says |
| 14 | Arithmetic | pass | fps is frames over summed time; headline is the median of the repeats; filter time is shared over all frames and added to end to end only. Read and covered by tests (check 3) |
| 15 | No README line claims an unmeasured speed | pass | Every README line with "fps", "speed", "frames per second" or "real-time" read. The only figure is the image size ("about 10 GB"), reproduced in check 4. The README says twice that there is no speed figure yet, and that the image has not run on a GPU |
| 16 | Output files carry no folder names | pass | Benchmark JSON searched for `/` and `\` inside strings: none. Video, weights and config appear as file names |

## Safety check before publishing

| # | Check | Result | Evidence |
|---|---|---|---|
| S1 | Keys, tokens, passwords in the diff | none | Diff read in full; pattern search (`token`, `secret`, `passw`, `api key`, key headers); the repository's own hygiene tests pass on the commit and its message |
| S2 | IP addresses, host names, machine paths | none | No IPv4 address in the diff; the only dotted numbers are package versions in `requirements-docker.txt`. No drive letters, home folders, host names or `localhost` |
| S3 | Traces of the cloud proxy or its certificate | none in the commit | Search of the tree for proxy variables, certificate paths and certificate blocks: nothing. The handoff describes the proxy workaround in words, with no address, no certificate and no image name. `Dockerfile` uses the stock `python:3.12-slim` and sets no proxy or certificate. (The image built for this audit does carry the certificate setting, from the local base image; that image is not published and was built only here) |
| S4 | Private names | none | Search of the tree for private names: nothing |
| S5 | Commit author, committer, message | as before | Author and committer are the GitHub no-reply identity already used on main. The message ends with a co-author line and a session link, the same form the owner chose to keep on earlier commits |
| S6 | Other commit metadata | note | The commit is SSH-signed, like the two newest public commits. The signature block holds a public key and no secret. GitHub shows those commits as unverified ("unknown key"); this one will show the same |
| S7 | New file types | pass | 9 files changed, all text (`.py`, `.md`, `.txt`, `Dockerfile`, `.dockerignore`), mode 644, ASCII only, no binary |
| S8 | What the Docker build copies into the image | pass | Only files named in the Dockerfile, all tracked (also a test). With weights, video, an `.env` and key files placed in the folder, the image content did not change |
| S9 | What the Docker build context contains | **gap**, problem 1 | Nothing leaves the machine and nothing reaches the image, but files in subfolders are not kept out of the context as claimed |
| S10 | Third-party content | pass | No dataset frame, footage or weights. `requirements-docker.txt` lists public package names and versions |

## Problems

1. **Minor, fix asked. `.dockerignore` protects the top folder only.** Patterns such as
   `*.pt`, `*.mp4`, `*.jpg` match in the root of the context, not in subfolders. Reproduce:
   create `weights/best.pt`, `video/clip.mp4`, `frames/a.jpg`, `cert.pem`, `id_rsa` in a
   checkout, build `FROM scratch` + `COPY . /ctx` with `-o` to a folder, and list it: all
   five are there (a `top.pt` and `top.mp4` in the root are not). `weights/` and `video/`
   are exactly the folders the README tells the reader to create. Effect: the fine-tuned
   weights and the match footage are sent to the local Docker daemon on every build
   (slow for a long clip), though the Dockerfile copies none of it. So the handoff line
   "keeps data, runs, weights, video, images and `.git` out of the build context" and the
   comment "this list is the second guard" say more than is true, and
   `test_weights_video_and_data_are_ignored` checks only that the strings exist. Key and
   certificate files (`*.pem`, `*.key`, `id_*`) are not listed at all.
2. **Minor. Two behaviours have no test.** The timing code in `infer.detect_video` (the
   handoff says so) and the `is_a_result` flag. Changing `total_ms` to leave out decoding,
   or marking a smoke run as a result, passes all 65 tests. The first is the number the
   README will quote.
3. **Minor. Precision is reported as asked, not as loaded.** `meta["precision"]` is the
   requested value after the CPU fallback. Nothing reads it back from the loaded model,
   so a silent fall-back to FP32 on a GPU would be reported as FP16.
4. **Minor. `peak_gpu_memory_mb` is only clean in the first repeat.** The peak is reset
   before each repeat, but memory still held from the previous repeat's model counts
   towards the next peak. Untested here (no GPU).
5. **Note. The settings behind a figure are not all in the output.** It names the config
   file, image size, precision and two ball-filter values, but not `detect.conf`, the
   tracker settings or the commit. If the config changes after tuning, an old output
   file can no longer be tied to its settings.
6. **Note. `device` on a CPU run is the processor string of the machine.** In the
   container it is "cpu"; on Windows directly it is the CPU model. Not sensitive, but it
   is a hardware detail that would be committed with a CPU result.
7. **Note. The README commands use shell syntax that Windows shells do not accept**
   (line continuation with `\`, `$(id -u)`), and the measurement machine runs Windows.
8. **Note.** `--device` accepts only a number or `cpu`. The base image is not pinned by
   digest and packages are pinned by version without hashes (the handoff states the first).

## To check once the GPU is free

1. Run the image with `--gpus all` on the RTX 2060 Super and confirm that the device line
   names the card. The image has the CUDA 13.2 build of torch 2.16.0; the training
   environment has the CUDA 13.4 build. Whether the driver runs it is unknown.
2. Confirm that FP16 is really active (read the loaded model's precision, problem 3), and
   that accuracy at FP16 matches FP32 on validation before FP16 becomes a headline.
3. Recompute one figure from raw output: frames divided by wall-clock time of the loop
   against `end_to_end_fps`, and the stage sum against the total, as in check 9. This is
   the test of GPU synchronisation that could not be run here.
4. Nothing else on the GPU: training finished, `nvidia-smi` checked before the run, and
   that fact recorded next to the result.
5. Measure on match footage with players in every frame, with the fine-tuned weights
   and the tuned config, at least 520 frames, FP16 and FP32, 3 repeats each. Commit every
   JSON output. Look at the spread between repeats, not only the median.
6. State next to each README figure: card, image size, precision, batch 1, source
   resolution, container or Windows directly, that drawing and encoding are left out,
   and that it is a throughput of an offline filter, not a latency.
7. Check `peak_gpu_memory_mb` across repeats (problem 4).
8. Build once on an ordinary connection with the stock base image. That exact build has
   not been done by the implementer or by this audit.
9. Run the README commands as written on the Windows machine and correct them if needed.
10. The committed result files must pass the hygiene tests, and every speed number in the
    README must point to one of them.

## Not checked, and why

- Anything on a GPU: FP16, speed, memory, `--gpus all`. No GPU here and the training
  machine was off limits.
- A build with the stock base image: the proxy in this workspace makes it impossible.
- The fine-tuned weights and the match clip: the first do not exist yet, the second is
  not in the cloud.
- CI on GitHub for this commit: it is not pushed. The same test command passes locally.
- Whether the pinned package versions are free of known vulnerabilities.
