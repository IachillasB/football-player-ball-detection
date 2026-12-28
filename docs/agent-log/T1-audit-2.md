# T1 audit, round 2

_Edited after delivery, see `REDACTIONS.md`._

- **Date:** 28 December 2026
- **Role:** auditor, fresh context. Took no part in building T1 or in the changes made after
  round 1. Reports problems and does not fix them.
- **Round 1:** `docs/agent-log/T1-audit-1.md`, 40,154 bytes, SHA-256
  `0c52740a5138ee5540eb07a1edf013e05d02834c36546525960b8a3c2daf1683` at the start and at the
  end of this audit. It was not edited.
- **Task audited:** T1, data. Acceptance line in the plan: "Licence checked; no match in two
  splits."

## Verdict: rejected

One sentence in `DATA.md` is stronger than its source. Everything else passes.

`DATA.md` lines 54 to 55 say the paper "says the players signed informed written consent
agreements". The text of section 4.11 that the auditor was given says the recordings "were
carried out under informed written consent agreements"; it does not say who signed. The rule
for this audit is to reject when a licence or consent sentence is stronger than its source,
so this is the single cause of rejection (problem 1). It is a change of a few words.

The split is clean, the data is the same as in round 1, all measured numbers trace to a log
and reproduce, and the five claimed fixes are in place. Nothing found here blocks T2 from
using the data.

## Acceptance lines

| Line | Result | Why |
|---|---|---|
| No match in two splits | **pass** | 0 match ids in more than one split under the manifest column and under the auditor's own rule; 0 identical images across splits by SHA-256; manifest equals the folders; the script's rerun equals its log byte for byte; all mutations fail as they should |
| Licence checked | **fail, narrowly** | Sources, licences, read date, access gate, challenge origin, both split listings and the owner's decision are now recorded. One consent sentence says more than the source text (problem 1) |

## The five claimed fixes

| # | Claim | Verified? | Evidence |
|---|---|---|---|
| 1 | Zip size and MD5 logged in `data_manifest/download_check.txt` | yes | The log holds `2544758991 bytes` and `cdc2401a3275615da894a1b8edfec119`, each as expected value and as command output. Auditor's re-hash of `YOLO.zip`: 2,544,758,991 bytes read, MD5 `cdc2401a3275615da894a1b8edfec119`. `DATA.md` line 11 lists the log and says it holds "size and `certutil` MD5 of the zip". It is a transcript made by hand, not by a script (note 4) |
| 2 | Consent claim cites arXiv 2508.01802 v2, section 4.11; H250 reads "no consent is stated" | partly | Citation, section title, the quoted phrase and the identifiability caveat are there. H250 reads "no consent is stated" (lines 53 and 78) and no sentence asserts non-consent any more. But "the players signed" is not in the source text (problem 1) |
| 3 | Hugging Face access wording, MMSports 2025 origin, validation-split fact, both listings | yes | `DATA.md` lines 34 to 42 and 61 to 64. Both the on-disk README's "Training Dataset" listing and the card's validation split are recorded, with the reason it does not matter here. The gate wording is stated as not recorded (problem 2) |
| 4 | Section on the owner's licence decision, without names | yes | `DATA.md` lines 69 to 73, heading "Decision". Date, approval and conditions are given; no names. Two things are implied rather than stated (note 5) |
| 5 | `check_splits.py` compares manifest with disk; `.gitignore` is wider | yes | Mutations m3 to m7 now end in `FAIL` with exit code 1 (appendix B). `.gitignore` grew from 42 to 641 bytes and covers every item asked about (check 14) |

## What was audited

There is still no git repository, so no commit can be named. SHA-256 of each audited file as
read, size in bytes, modification time (UTC, 28 December 2026), and status
against the hashes in the round 1 report.

| File | Bytes | Modified | SHA-256 | Against round 1 |
|---|---|---|---|---|
| `DATA.md` | 10,111 | 20:44 | `48aeb08ac3967bf573bf8c7477ccd09623708cf34132699699557d72402e0f10` | changed |
| `.gitignore` | 641 | 20:43 | `af35cef6f4e1299ff566bc93d56dadf2ae513e2d76726c123b675eb6e10ba821` | changed |
| `configs/h250.yaml` | 554 | 20:41 | `25138c1b4100bf9e0796ff26d006f726f69b6b253cc5019fcad9145b49c10cd6` | changed (not among the claimed changes, note 6) |
| `data_manifest/manifest.csv` | 3,064,621 | 20:41 | `4bac97c2a492de00fe41b9edf7ef6cf22111ea459bbe3957f72231bd63e5e9ec` | identical content, rewritten at 20:41 |
| `data_manifest/prepare_data.txt` | 243 | 20:41 | `094bc4af33cfa993c587a1f363270897f80d761edfa95980a339acfeee2c3c90` | identical content, rewritten at 20:41 |
| `data_manifest/split_check.txt` | 874 | 20:44 | `39ca04dfe2391095d62ad80f090dec358918dbeacc24f2bfc9fadcb480431e32` | changed (8 new lines, new last line) |
| `data_manifest/h250_inspection.txt` | 7,154 | 20:24 | `b4dffb18adf482682c925c5455b537d3f9c7c0244689741e4b009e453a17bdfc` | identical |
| `data_manifest/clip_117093_info.txt` | 354 | 20:24 | `df130e233400c3afb651f1dba8257f78f174e987e11ab149f601804f9bbc1afc` | identical |
| `data_manifest/download_check.txt` | 500 | 20:43 | `82892fe63284b676b9c49fefdcec28f7a8b44080404e9270f1387dfc7bb3c799` | new |
| `scripts/prepare_data.py` | 4,346 | 20:41 | `b31202375a4492f640fe0249fc2757951e1a100088d258873ebfd2041fd7c608` | changed (not among the claimed changes, note 6) |
| `scripts/check_splits.py` | 7,981 | 20:44 | `79b075f2c00953fbb0b15a1fb6b01e4541ebe64bea6ff38c8c6fa1b8b4fe35f1` | changed |
| `scripts/inspect_h250.py` | 7,862 | 20:23 | `8c29e836b3961267aea15ac7bd186dc62553f2603b095f73af6e196bfabade44` | identical |
| `scripts/mp4_info.py` | 4,518 | 20:24 | `d8a9c6d7eb643954dc5688c8c7f57f2ed0ed45247ca421ab83a1041179646aff` | identical |
| `requirements-lock.txt` | 1,334 | 20:41 | `df67c295f2e9362683ed6e1dfacae3417ee08f75ab7504f903a7815899144fbd` | new |
| `docs/agent-log/T1-audit-1.md` | 40,154 | 20:34 | `0c52740a5138ee5540eb07a1edf013e05d02834c36546525960b8a3c2daf1683` | new as a file; unchanged during this audit |

Also read: `.ultralytics/Ultralytics/settings.json` (466 bytes, new), and
`data/raw/soccertrack_v2/README.md` (2,589 bytes, SHA-256
`9ec942c8d789ae5d4944de1a8c86399f4bda538bf53e5092f6e201c6da8c6f08`).

Data, not part of the repo, unchanged since round 1: `YOLO.zip` 2,544,758,991 bytes;
`117093.mp4` SHA-256 `dfe2260a…c91e43`; `117093.txt` SHA-256 `f081ed8f…1e2331` (both equal
to round 1). A digest over the sorted list of (SHA-256, path) of all 19,786 images is
`cd5c1b7be48b1d7ee9f5d5485c1c923f1ef4b5e76d973eae3235e872d3a366da`, for use in later rounds.

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | `manifest.csv` equals round 1 | pass | Same SHA-256 (`4bac97c2…`). A rerun of `prepare_data.py` with the manifest pointed at scratch is byte-identical too |
| 2 | Zip size and MD5 | pass | Re-hashed with the standard library: 2,544,758,991 bytes, MD5 `cdc2401a3275615da894a1b8edfec119`, equal to the log and to `DATA.md` |
| 3 | Rerun of `check_splits.py` equals its log | pass | `python scripts/check_splits.py --log <scratch>/rerun_split_check.txt`, exit code 0, 17 lines, byte-identical to `data_manifest/split_check.txt` (appendix A) |
| 4 | Unmodified manifest passes | pass | A copy of the manifest in scratch, `--no-hash`: `OK`, exit code 0 |
| 5 | Mutations m1 to m7 end in `FAIL`, non-zero exit | pass | Appendix B. All seven print at least one `FAIL:` line and exit with code 1 |
| 6 | Hash check alone catches a copied image | pass | m2b: in a 7-file tree in scratch whose manifest equals its folders, a val image was overwritten with the bytes of a train image. Only the byte check fails: "groups of identical bytes across splits: 1", exit code 1. The same tree before the overwrite: `OK`, exit code 0 |
| 7 | Script still hashes bytes, does not read test contents, has no personal or absolute path | pass | SHA-256 over raw bytes in 1 MiB chunks (lines 37 to 42, 153 to 172). Folders are listed by name; labels are matched by file name only; nothing is decoded or parsed. Defaults are relative paths. Pattern search: no hit |
| 8 | Manifest equals the files on disk (auditor's script) | pass | 19,786 rows; 0 on disk and not in manifest; 0 in manifest and not on disk; 0 duplicate rows; 0 rows whose split differs from the folder |
| 9 | No match in two splits (auditor's rule: strip all trailing all-digit tokens) | pass | 14,368 / 2,726 / 2,692 images; 290 / 55 / 54 matches; 399 distinct; 0 in more than one split under both rules; 0 stems where the auditor's id differs from the manifest; 0 ids that are a prefix of another |
| 10 | No identical image in two splits | pass | 19,786 images hashed, 19,775 distinct, 0 groups across splits |
| 11 | Identical images inside a split | pass (matches claim) | 11 pairs, 10 in train and 1 in val, each pair in one match |
| 12 | Images and labels pair up | pass | Per split 0 images without a label file, 0 label files without an image, only `.jpg` and `.txt`, no other entries in the split folders |
| 13 | Other project scripts reproduce their logs | pass | `mp4_info.py --out <scratch>` and `inspect_h250.py <YOLO folder> <scratch file>`: both outputs byte-identical to the logs in `data_manifest/` |
| 14 | `.gitignore` coverage | pass, with notes | Covers `data/`, `runs/`, `.venv/`, `.ultralytics/`, `__pycache__/`, `*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.torchscript`, `*.safetensors`, `*.mp4`, `*.avi`, `*.mkv`, `*.mov`, `*.webm`, `*.zip`, `*.tar`, `*.tar.gz`, `*.7z`, image files, `*.cache`. Gaps in note 7 |
| 15 | `configs/h250.yaml` loads in the training tool | pass | Appendix C. `check_det_dataset` with `autodownload=False`: train, val and test resolve to the three image folders, all exist, `nc` 2, names `{0: 'ball', 1: 'player'}`. Nothing was downloaded |
| 16 | The load test wrote nothing in the project | pass | No file under the project root (including `data/`, `.venv/` and `.ultralytics/`) is newer than the start of the test; `settings.json` has the same SHA-256 before and after; no `labels.cache` or `*.npy` under `data/`; no `datasets/`, `weights/` or `runs/` folder appeared |
| 17 | Lock file | pass | `torch==2.16.0+cu134`, `torchvision==0.29.2+cu134`, `ultralytics==8.4.265`; header says Python 3.12.10. 43 pinned packages. No hashes. No local paths, no `file:` or `@` references. The load test reported the same two versions at run time |
| 18 | No personal names, user names, home paths, e-mail addresses, keys or private names in audited files | pass | Pattern search over all audited text files, the manifest and the lock file: 0 hits for user names, private names, e-mail addresses or token patterns. URLs found are the two dataset pages, the Zenodo download address and the PyTorch wheel index. `settings.json`: see note 8 |
| 19 | "How to reproduce" matches the scripts | pass | Defaults and output files named in `DATA.md` steps 4 and 5 equal the scripts' defaults; the list of failure conditions for `check_splits.py` equals the script. `inspect_h250.py` takes positional arguments, not options, which `DATA.md` does not need to say |
| 20 | Datasets and footage not committed | not checked | No git repository exists yet |
| 21 | Licence and consent sentences against sources | **fail** on one sentence | Problem 1. Other sentences: see "Licence comparison" |

## Number trace

All measured numbers in the current `DATA.md` were traced again. "Recomputed" is the
auditor's own script, not the project's code. Test contents were not opened.

| `DATA.md` claim | Log source | Recomputed | Result |
|---|---|---|---|
| `YOLO.zip` 2,544,758,991 bytes | `download_check.txt` 4 and 7 | 2,544,758,991 | matches (new log) |
| MD5 `cdc2401a…c119` | `download_check.txt` 4 and 11 | same | matches (new log) |
| train 290 matches, 14,368 images | `prepare_data.txt` 3 | 290, 14,368 | matches |
| val 55 matches, 2,726 images | `prepare_data.txt` 4 | 55, 2,726 | matches |
| test 54 matches, 2,692 images | `prepare_data.txt` 5 | 54, 2,692 | matches |
| train player boxes 199,350, ball boxes 11,189 | `h250_inspection.txt` 84 | 199,350, 11,189 | matches |
| No train image has more than 2 class-0 boxes | `h250_inspection.txt` 86 | max 2 (8 images) | matches |
| Match ids in more than one split: 0 | `split_check.txt` 4 | 0 | matches |
| Identical file names in more than one split: 0 | `split_check.txt` 5 | 0 | matches |
| Identical bytes across splits: 0, over 19,786 images | `split_check.txt` 14 to 15 | 0 over 19,786 | matches |
| Identical bytes inside a split: 11 groups, 10 train, 1 val | `split_check.txt` 16 | 11, 10, 1 | matches |
| All 19,786 names match the rule | `h250_inspection.txt` 64, 66, 68; `prepare_data.txt` 1 | 19,786 | matches |
| Ball width, source: 10.28 / 16.67 / 31.53 | `h250_inspection.txt` 89 | same | matches |
| Ball width at 640: 4.78 / 7.33 / 13.90 | `h250_inspection.txt` 91 | same | matches |
| Ball width at 960: 7.16 / 10.99 / 20.85 | `h250_inspection.txt` 92 | same | matches |
| Sample of 500 train images: 330 / 161 / 8 / 1 | `h250_inspection.txt` 82 | same with seed 0 | matches |
| About 18 player boxes per ball box | `h250_inspection.txt` 84 | 17.82 | matches |
| 22.2% of train images have no ball (3,187 of 14,368) | `h250_inspection.txt` 85 to 86 | 3,187 = 22.18% | matches |
| Train: 0 zero-area boxes, 0 out of range | `h250_inspection.txt` 87 to 88 | 0 and 0 with the script's tolerance of 1e-6 (note 9) | matches |
| Clip 4096x1080, 25 fps, 5,976 frames | `clip_117093_info.txt` 3 | same from the project script; not decoded | matches |
| 22 boxes per frame, 131,472 rows, frames 0 to 5975 | `clip_117093_info.txt` 6 to 9 | 131,472 rows, 5,976 frames, 0 to 5975, 22 ids, 10 fields | matches |

No measured number was added to `DATA.md` since round 1 other than the two now logged in
`download_check.txt`. Val box counts are still "not counted" and the image sizes are still
the sample of 500 (round 1 note 9 is open). The numbers that are new on the page are
citations, not measurements: paper version and date (v2, 5 October 2026), section numbers
(4.6, 4.11), the benchmark split (test M7 + M9, validation M2 + M10), "release v1.2",
"MMSports 2025", "4-minute clips". None of these is in a log, and line 3 of `DATA.md` says
every number comes from a file in `data_manifest/` (note 3).

## Problems

Severity: blocker (stops acceptance), should fix, note.

1. **Blocker for acceptance. Consent sentence says who signed; the source does not.**
   Where: `DATA.md` lines 54 to 59. Current text:

   > **(b), consent:** the paper (arXiv 2508.01802 v2, section 4.11 "Ethics and
   > consent") says the players signed informed written consent agreements approved by
   > a university ethics committee, and that the consent covers "public release and
   > redistribution of the recordings". The same section says the release is
   > pseudonymised (names replaced by jersey numbers) and that individuals may remain
   > identifiable to people who know the teams. No approval number is given. The
   > dataset card states the pseudonymisation and says nothing about consent.

   Source text given to the auditor (a stored copy of the PDF of v2, retrieved 13 October
   2026; the auditor did not download the paper): "All recordings were carried out under
   informed written consent agreements" "approved by the ethical committee at the University
   of Tsukuba" "and the consent covers public release and redistribution of the recordings."
   Then: "The release is pseudonymised: personal names are replaced by jersey numbers" …
   "individuals may remain identifiable to those who know the teams."

   Comparison:
   - "the players signed": **not in the source.** The section says under what agreements the
     recordings were made, not who signed them. This is the cause of rejection.
   - "approved by a university ethics committee": weaker than the source, which names the
     committee. Fine.
   - The quoted phrase "public release and redistribution of the recordings" is word for
     word.
   - The pseudonymisation and the identifiability caveat are both present. Pass.
   - "No approval number is given": consistent with the text given; the auditor cannot
     confirm an absence from excerpts.

   If the paper says elsewhere that the players signed, cite that place instead.

2. **Should fix before any clip frame is published. The gate conditions are unread on record.**
   `DATA.md` lines 61 to 64:

   > **(b), access conditions:** the dataset is gated. Read without login, the page
   > says: "You need to agree to share your Hugging Face information to access this
   > dataset", and that the conditions must be accepted to access the files. The page
   > shows the conditions only after login; wording of the conditions not recorded.

   This agrees with what the auditor has on the page (publicly visible; conditions must be
   accepted and contact information shared to access files; login needed to review the
   conditions; tag cc-by-4.0), and it does not overstate what the gate permits. The quoted
   sentence could not be checked word for word. Open points: it does not say who read the
   page; and step 3 of "How to reproduce" says to accept the terms, so somebody did accept
   them to get the files, yet their wording is not recorded. Line 80 ("Frames from the
   SoccerTrack v2 clip may be shown with attribution (CC BY 4.0)") therefore still rests on
   the licence tag and the paper alone. Not a blocker, because `DATA.md` says plainly that the
   wording was not recorded.

3. **Note. Line 3 claims more than the page delivers.** "Every number on this page comes from
   a file in `data_manifest/`" is true for measurements. Citation numbers (listed under
   "Number trace") and "at most 250 px" (line 23) and "the 8 px stride" (line 155) have no log.
   Lines 66 to 67 say the licence statements are not measurements, which covers part of this.
   "No ball labels and no referee labels are provided" (line 166) sits under "the numbers
   below are from `clip_117093_info.txt`", but that log does not say it; the on-disk README
   does ("No ball, no referees").

4. **Note. `download_check.txt` is a hand-made transcript.** No script writes it. The size
   command is abbreviated (`os.path.getsize(...)`), one line ends in CRLF and the rest in LF,
   and "Checked: 2026-12-28T20:43:42Z" is about 25 minutes after the zip's modification time
   (20:18 UTC), so it records a later re-check, not the check at download. Step 1 of "How
   to reproduce" shows the MD5 command but no size command.

5. **Note. The decision section implies two things it does not state.** `DATA.md` lines 69
   to 73:

   > On 28 December 2026 the project owner approved both sources and their licences for
   > download. Agreed conditions: metrics only from SoccerNet_v3_H250, no frames; frames
   > may be shown only from the SoccerTrack v2 clip, with attribution.

   Present: date, who (by role), what (both sources and licences), the two conditions, no
   names. Not stated: that the approval came before the downloads ("for download" implies
   it), and the use of each source (H250 for training, clip 117093 for the hand-labelled
   clip), which is stated under "Sources" instead. From files alone the auditor can only see
   that the clip files are dated 20:06 to 20:08 and the zip 20:18 on the same day; the order
   of decision and download cannot be verified.

6. **Note. Two files changed that were not in the list of claimed changes.**
   `scripts/prepare_data.py` (4,396 to 4,346 bytes) and `configs/h250.yaml` (583 to 554
   bytes). The yaml now carries a comment "Checked with ultralytics 8.4.265
   (check_det_dataset)"; that version is hard-coded in the script and will go stale. The
   manifest and summary log were rewritten at 20:41 with identical content. Without a git
   repository the old script cannot be compared line by line. The yaml was compared with the
   script by reading the code, because a rerun with the yaml in scratch stops (round 1 note 6).

7. **Note. `.gitignore` gaps and one side effect.**
   - Not covered: `*.tgz`, `*.gz`, `*.rar`; video such as `*.m4v`, `*.ts`; images such as
     `*.webp`, `*.tif`; exports such as `*.tflite`, `*.pb`, `*.mlpackage` or an OpenVINO
     folder; `*.npy`; folders `datasets/` and `weights/`, which
     `.ultralytics/Ultralytics/settings.json` names as the tool's dataset and weights
     folders. Images and `*.pt` inside them are caught by pattern; label `.txt` files in a
     `datasets/` folder would not be.
   - Side effect: `*.png` and `*.jpg` are ignored everywhere, so result charts or failure-case
     pictures for the README cannot be committed without an exception rule. That is a
     decision for T6, and any exception must keep H250 frames out.

8. **Note. `.ultralytics/Ultralytics/settings.json`** holds an absolute path,
   a random id and `"sync": true`. It is ignored
   by `.gitignore` and must stay uncommitted.

9. **Note. "0 out of range" depends on an unstated tolerance.** `inspect_h250.py` lines 166
   to 167 allow 1e-6. With a strict comparison, 1,215 train boxes (and 228 val boxes) have
   an edge outside 0..1 by at most 5e-7, which is rounding of six-decimal labels. No raw
   coordinate is outside 0..1. `DATA.md` line 185 does not mention the tolerance.

10. **Note. `check_splits.py` sees only `.jpg`, `.jpeg` and `.png`.** The training tool reads
    more image formats. Today every image is `.jpg`, so nothing is missed. The script writes
    its log from the first line, so a failing run replaces the passing log, which is the
    right behaviour but worth knowing.

11. **Note. Unverified source statements.** Not checked by the auditor in either round:
    "the paper's data availability statement says the same" (line 51 to 52), "the paper says
    the same in section 4.6" (line 40), "v2 (5 October 2026), which describes release v1.2"
    (lines 32 to 33), "upstream SoccerNet-v3 code repository is MIT and its paper says the
    dataset will be freely downloadable" (lines 48 to 49), "at most 250 px" (line 23), and
    the identifiers in the attribution section. "The files were first distributed from the
    challenge organisers' public drive" (lines 36 to 37) is a reading of the on-disk README,
    which says its copy was downloaded from that drive.

## Licence comparison

| Point | `DATA.md` now | Finding |
|---|---|---|
| H250 consent | "no consent is stated on the Zenodo record" (line 53); "no consent is stated" (line 78) | as asked. No sentence asserts non-consent |
| Clip consent | lines 54 to 60 | one clause stronger than the source (problem 1); caveat present |
| Clip gate | lines 61 to 64 | agrees with the page as known; wording not recorded and said so (problem 2) |
| Challenge origin | lines 34 to 37 | recorded: `mot/` is the subset for the SoccerTrack Challenge at MMSports 2025, ground-truth files and 4-minute clips. Agrees with the page as known and with the on-disk README |
| Split of match 117093 | lines 38 to 42 | recorded both ways: validation split on the dataset card (M2), "Training Dataset" in the on-disk README; "Nothing in this repo is trained on SoccerTrack v2, so this does not affect leakage here." The on-disk README lists 117093 under `Training Dataset/`, as `DATA.md` says |
| Citation asked by the page | lines 90 to 91 | the paper is cited |
| Owner's decision | lines 69 to 73 | recorded (note 5) |
| What is published | lines 77 to 83 | metrics and charts from H250, no frames; frames only from the clip, with attribution; nothing committed; weights not committed unless the owner decides |

## Round 1 notes left open on purpose

- **Note 6, open.** `prepare_data.py` with `--yaml` on another drive than `--yolo-dir` still
  writes the manifest and then stops with `ValueError: path is on mount ...`, exit code 1,
  before the yaml and the summary log. Reproduced.
- **Note 8, open.** `data/split_check.txt` (839 bytes) and
  `data/raw/soccernet_v3_h250/inspection.txt` still exist under the ignored `data/` folder.
- **Note 9, open.** `DATA.md` still gives image sizes from the sample of 500 (four sizes; all
  train images have five: 1280x720 9,845; 1920x1080 4,280; 854x480 143; 1366x768 63; 704x576
  37), does not mention that the smallest train match has 1 image, the `1.FSVMainz05` names,
  or the clip's audio track. The on-disk README still contains an organisers' e-mail address
  and must stay uncommitted.
- **Note 10, open.** `h250_inspection.txt` has CRLF line ends (92 lines); the other script
  logs have LF. `download_check.txt` and `requirements-lock.txt` have mixed line ends.

## Gaps and not checked

- No git repository. No commit can be named and "not committed" cannot be tested.
- No task sheet and no implementer handoff for T1. `docs/agent-log/` holds only
  `T1-audit-1.md` (and now this file). The claims audited here came from the coordinator's
  brief, not from a handoff file.
- T0 is partly visible: `.venv`, `requirements-lock.txt` and `.ultralytics/` exist; there is
  no README stub, no CI and no repository. Whether PyTorch sees the GPU was not checked (out
  of scope and not allowed here).
- The paper and the live dataset pages were not opened by the auditor. Consent and gate
  wording were compared with text supplied to the auditor from stored copies (paper: 13
  October 2026; dataset page: 22 November 2026). The conditions behind the login were read
  by nobody on record.
- Whether the decision preceded the downloads cannot be verified from files.
- Clip resolution, frame rate and frame count come from container headers, not decoding.
- Near-duplicate images across splits are still not measured by anyone; only exact bytes.
- Test labels and images were not opened, so box validity in test is unknown.
- No dataloader was built and no label cache was created; the load test only resolved paths.

## What the auditor did and did not do

- System Python 3.12 standard library for everything except the load test, which used the
  project's `.venv` Python with the config folder set to the project's `.ultralytics` folder
  and bytecode writing switched off. Importing the library imports its GPU module; no GPU
  function was called. No training, no validation, no installs, no downloads.
- Test split: listed file names, read sizes, hashed bytes. One test image and its label file
  were copied by bytes into the scratch tree for m2b and deleted with it. Nothing from test
  was decoded or parsed.
- All project scripts were run with their outputs pointed at a scratch folder under the
  system temp directory. No project log was overwritten: every file in the table above has
  the same hash at the end as at the start.
- Mutations ran on copies in scratch. The scratch folder was deleted at the end.
- The only project file created or changed is this report.

## Appendix A: rerun of `scripts/check_splits.py`

```
train images  14368  distinct matches  290
val   images   2726  distinct matches   55
test  images   2692  distinct matches   54
match ids in more than one split: 0
identical file names in more than one split: 0
images on disk: 19786 manifest rows: 19786
on disk, not in manifest: 0
in manifest, not on disk: 0
duplicate manifest rows: 0
rows with an absolute or unexpected image path: 0
rows whose split differs from the folder on disk: 0
rows whose match_id does not follow from the file name: 0
images without a label file: 0 label files without an image: 0
images hashed (sha256 of file bytes): 19786 missing files: 0
groups of identical bytes across splits: 0
groups of identical bytes inside one split (not an error): 11 by split: {'train': 10, 'val': 1, 'test': 0}
OK: manifest equals the folders on disk; no leakage found by match id, file name or exact image bytes
exit code: 0
```

Byte-identical to `data_manifest/split_check.txt`.

## Appendix B: mutation runs

Each run: `python scripts/check_splits.py --manifest <scratch>/<name>.csv --log <scratch>/log_<name>.txt`,
with `--no-hash` unless marked. Shown for each: the change, then every printed line that
differs from appendix A, in order. Lines not shown are identical to appendix A, except that
with `--no-hash` the three hash lines are replaced by `sha256 check: skipped (--no-hash)`.
`<scratch>` and `<project>` stand for absolute paths that the script printed in full.

```
m1: data row 100 (train/images/england_epl_2014-2015_2015-02-21-18-00CrystalPalace1-2Arsenal_7_0.jpg) split train -> val
train images  14367  distinct matches  290
val   images   2727  distinct matches   56
match ids in more than one split: 1
    england_epl_2014-2015_2015-02-21-18-00CrystalPalace1-2Arsenal ['train', 'val']
rows whose split differs from the folder on disk: 1
FAIL: 1 match ids are in more than one split
FAIL: 1 rows have a split that differs from the folder on disk
exit code: 1

m2 (as in round 1): first val row points at a byte copy, in scratch, of the first train image; with hashing
on disk, not in manifest: 1
in manifest, not on disk: 1
    valid/images/england_epl_2014-2015_2015-04-11-19-30Burnley0-1Arsenal_0.jpg
    <scratch>/copy_of_train_image.jpg
rows with an absolute or unexpected image path: 1
groups of identical bytes across splits: 1
    ['train/images/england_epl_2014-2015_2015-02-21-18-00Chelsea1-1Burnley_0.jpg', '<scratch>/copy_of_train_image.jpg']
FAIL: 1 images on disk are not in the manifest
FAIL: 1 manifest images are not on disk
FAIL: 1 rows have an absolute or unexpected image path
FAIL: 1 groups of identical image bytes span more than one split
exit code: 1
(with --no-hash: the same without the two byte-group lines and the last FAIL line; exit code 1)

m2b: 7-file tree in scratch (3 train, 3 val, 1 test, byte copies, manifest rows unchanged), --yolo-dir <scratch>/mini, with hashing
before the change:
train images      3  distinct matches    1
val   images      3  distinct matches    1
test  images      1  distinct matches    1
images on disk: 7 manifest rows: 7
images hashed (sha256 of file bytes): 7 missing files: 0
groups of identical bytes inside one split (not an error): 0 by split: {'train': 0, 'val': 0, 'test': 0}
OK: manifest equals the folders on disk; no leakage found by match id, file name or exact image bytes
exit code: 0
after overwriting val image ...Burnley0-1Arsenal_0.jpg with the bytes of train image ...Chelsea1-1Burnley_0.jpg:
groups of identical bytes across splits: 1
    ['train/images/england_epl_2014-2015_2015-02-21-18-00Chelsea1-1Burnley_0.jpg', 'valid/images/england_epl_2014-2015_2015-04-11-19-30Burnley0-1Arsenal_0.jpg']
FAIL: 1 groups of identical image bytes span more than one split
exit code: 1

m3: data row 201 deleted (train/images/england_epl_2015-2016_2015-08-29-17-00Chelsea1-2CrystalPalace_19.jpg); file stays on disk
train images  14367  distinct matches  290
images on disk: 19786 manifest rows: 19785
on disk, not in manifest: 1
    train/images/england_epl_2015-2016_2015-08-29-17-00Chelsea1-2CrystalPalace_19.jpg
FAIL: 1 images on disk are not in the manifest
exit code: 1

m4: all 41 rows of train match england_epl_2014-2015_2015-02-21-18-00Chelsea1-1Burnley relabelled test; files stay in train/
train images  14327  distinct matches  289
test  images   2733  distinct matches   55
rows whose split differs from the folder on disk: 41
FAIL: 41 rows have a split that differs from the folder on disk
exit code: 1

m5: data row 301 duplicated (train/images/england_epl_2015-2016_2015-08-30-18-00Swansea2-1ManchesterUnited_3.jpg)
train images  14369  distinct matches  290
images on disk: 19786 manifest rows: 19787
duplicate manifest rows: 1
FAIL: 1 manifest rows are duplicates
exit code: 1

m6: match_id of the first val row (valid/images/england_epl_2014-2015_2015-04-11-19-30Burnley0-1Arsenal_0.jpg) set to "bogus"
val   images   2726  distinct matches   56
rows whose match_id does not follow from the file name: 1
FAIL: 1 rows have a match_id that does not follow from the file name
exit code: 1

m7: image of data row 401 replaced by the absolute path of the same file
on disk, not in manifest: 1
in manifest, not on disk: 1
    train/images/england_epl_2015-2016_2015-09-12-17-00CrystalPalace0-1ManchesterCity_1_0.jpg
    <project>/data/raw/soccernet_v3_h250/YOLO/train/images/england_epl_2015-2016_2015-09-12-17-00CrystalPalace0-1ManchesterCity_1_0.jpg
rows with an absolute or unexpected image path: 1
FAIL: 1 images on disk are not in the manifest
FAIL: 1 manifest images are not on disk
FAIL: 1 rows have an absolute or unexpected image path
exit code: 1
(with hashing, in addition: "images hashed (sha256 of file bytes): 19785 missing files: 1" and
"FAIL: 1 images in the manifest are missing on disk"; exit code 1)

m0: unmodified copy of the manifest, --no-hash
OK: manifest equals the folders on disk; no leakage found by match id, file name or exact image bytes
exit code: 0
```

## Appendix C: config load test

`.venv` Python, config folder set to `.ultralytics`, working directory in scratch,
`check_det_dataset(<absolute path of configs/h250.yaml>, autodownload=False)`. Paths are
printed relative to the project root.

```
ultralytics 8.4.265
torch 2.16.0+cu134
config dir: .ultralytics/Ultralytics
yaml_file: configs/h250.yaml | exists: True
path: configs | exists: True
train: data/raw/soccernet_v3_h250/YOLO/train/images | exists: True
val: data/raw/soccernet_v3_h250/YOLO/valid/images | exists: True
test: data/raw/soccernet_v3_h250/YOLO/test/images | exists: True
nc: 2
names: {0: 'ball', 1: 'player'}
channels: 3
other keys: []
datasets_dir setting inside project: datasets | exists: False
exit: 0
```

The font the function looks for was found among the system fonts, so nothing was fetched.

## Appendix D: auditor's independent check

```
=== A. disk ===
train images 14368 {'.jpg': 14368} labels 14368 {'.txt': 14368} img w/o label 0 label w/o img 0 other entries []
val images 2726 {'.jpg': 2726} labels 2726 {'.txt': 2726} img w/o label 0 label w/o img 0 other entries []
test images 2692 {'.jpg': 2692} labels 2692 {'.txt': 2692} img w/o label 0 label w/o img 0 other entries []
=== B. manifest vs disk ===
header ['image', 'match_id', 'split'] rows 19786 rows != 3 fields 0
duplicate image paths 0
split values {'train': 14368, 'val': 2726, 'test': 2692}
on disk not in manifest 0
in manifest not on disk 0
split differs from folder 0
=== C. match ids ===
stems where auditor id != manifest match_id 0
train matches auditor 290 manifest 290 images/match min 1 max 97
val matches auditor 55 manifest 55 images/match min 16 max 78
test matches auditor 54 manifest 54 images/match min 7 max 82
distinct auditor 399 manifest 399
in >1 split auditor rule (by folder) []
in >1 split manifest column []
match id prefix of another 0
=== D. sha256 of all images ===
hashed 19786 distinct 19775
groups across splits 0
groups inside one split 11 {'train': 10, 'val': 1} all pairs True all same match True
=== E. recompute, train and valid only (test not opened) ===
-- train images 14368
   sizes all: {'1280x720': 9845, '1920x1080': 4280, '854x480': 143, '1366x768': 63, '704x576': 37}
   sizes random.seed(0) sample 500: {'1280x720': 330, '1920x1080': 161, '854x480': 8, '704x576': 1}
   boxes per class {0: 11189, 1: 199350} player per ball 17.82
   balls per image {0: 3187, 1: 11173, 2: 8} no ball 3187 = 22.18%
   rows != 5 fields 0 zero area 0 edges outside 0..1: 0 beyond 1e-6, 1215 beyond 0 (max 5e-7)
   ball width source: n 11189 p10 10.28 median 16.67 p90 31.53
   ball width 640: n 11189 p10 4.78 median 7.33 p90 13.90
   ball width 960: n 11189 p10 7.16 median 10.99 p90 20.85
-- val images 2726
   sizes all: {'1280x720': 1876, '1920x1080': 850}
   boxes per class {0: 2205, 1: 36834} player per ball 16.70
   balls per image {0: 524, 1: 2199, 2: 3} no ball 524 = 19.22%
   rows != 5 fields 0 zero area 0 edges outside 0..1: 0 beyond 1e-6, 228 beyond 0 (max 5e-7)
   ball width source: n 2205 p10 10.32 median 17.31 p90 31.86
   ball width 640: n 2205 p10 4.84 median 7.56 p90 13.49
   ball width 960: n 2205 p10 7.26 median 11.33 p90 20.24
```

The two "edges outside" lines join the output of the main script and of a follow-up script
that measured the size of the excess.
