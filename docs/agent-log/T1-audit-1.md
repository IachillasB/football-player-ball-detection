# T1 audit, round 1

_Edited after delivery, see `REDACTIONS.md`._

- **Date:** 28 December 2026
- **Role:** auditor, fresh context. Took no part in building T1. Reports problems and does not fix them.
- **Task audited:** T1, data. Acceptance line in the plan: "Licence checked; no match in two splits."

## Verdict: rejected

The split is clean and every measured number in `DATA.md` reproduces. The rejection is
narrow and is about documentation only:

1. Two numbers in `DATA.md` (zip size and MD5) are in no log under `data_manifest/`, although
   `DATA.md` line 3 says every number comes from one. Both values are correct (re-hashed by the
   auditor).
2. Some licence and consent sentences are stronger than, or different from, what the auditor
   could confirm on the source pages, and the owner's licence decision required by the plan is
   not recorded.

No data, script or split problem blocks T2. See "Problems" for what to change.

## Acceptance lines

| Line | Result | Why |
|---|---|---|
| No match in two splits | **pass** | 0 match ids in more than one split under the manifest column and under the auditor's own rule; 0 identical images across splits by SHA-256; the script's rerun output equals its log; the mutation test fails as it should |
| Licence checked | **fail** | Source, licence and read date are recorded, and the MD5 equals the Zenodo value. But the consent claim for the clip has no checkable source, the gate conditions are understated and not recorded, one sentence about consent in H250 is stated as fact, and the owner's decision is not recorded (problems 2 to 4) |

## What was audited

There is no git repository, so no commit can be named. SHA-256 of each audited file as read,
with size in bytes and modification time (UTC, 28 December 2026):

| File | Bytes | Modified | SHA-256 |
|---|---|---|---|
| `DATA.md` | 7,815 | 20:24 | `31dd809a6b0bb32f215a67ed77a9fdf72b0dd268a50d36a9e90bd95bdea5fdae` |
| `.gitignore` (at start) | 34 | 20:02 | `d65e7fea3ee5d53f8d77d42a37bbf6f6876335a2e59199688ad2d90e06098b3b` |
| `.gitignore` (at end, see problem 7) | 42 | 20:32 | `6eecc2555bf1be743c7f9269bae32e2e3f8b124162a128bb116cb75f78354548` |
| `configs/h250.yaml` | 583 | 20:24 | `3c5f2d3f42e2961e45ba4c4dead08633cd3db4a49664147b0275268806085468` |
| `data_manifest/manifest.csv` | 3,064,621 | 20:24 | `4bac97c2a492de00fe41b9edf7ef6cf22111ea459bbe3957f72231bd63e5e9ec` |
| `data_manifest/prepare_data.txt` | 243 | 20:24 | `094bc4af33cfa993c587a1f363270897f80d761edfa95980a339acfeee2c3c90` |
| `data_manifest/split_check.txt` | 488 | 20:24 | `fff557871765df211b521d0ebcf3b62a46076d8ffddaa5100bc62f97c57d7a52` |
| `data_manifest/h250_inspection.txt` | 7,154 | 20:24 | `b4dffb18adf482682c925c5455b537d3f9c7c0244689741e4b009e453a17bdfc` |
| `data_manifest/clip_117093_info.txt` | 354 | 20:24 | `df130e233400c3afb651f1dba8257f78f174e987e11ab149f601804f9bbc1afc` |
| `scripts/prepare_data.py` | 4,396 | 20:23 | `eb812f5e140292d7ad2b3a1b50420abd6124a0c23406bb44cc491ce52f22434c` |
| `scripts/check_splits.py` | 4,465 | 20:23 | `37b16b58168d291bb8027ae8ed0efeec680d3d2576759ccb929b5e3c165bfab6` |
| `scripts/inspect_h250.py` | 7,862 | 20:23 | `8c29e836b3961267aea15ac7bd186dc62553f2603b095f73af6e196bfabade44` |
| `scripts/mp4_info.py` | 4,518 | 20:24 | `d8a9c6d7eb643954dc5688c8c7f57f2ed0ed45247ca421ab83a1041179646aff` |

Data read but not part of the repo: `data/raw/soccernet_v3_h250/YOLO/{train,valid,test}/{images,labels}`,
`data/raw/soccernet_v3_h250/YOLO.zip` (2,544,758,991 bytes), `data/raw/soccertrack_v2/117093.mp4`
(304,980,773 bytes, SHA-256 `dfe2260aaed37dacc98204b76f6f8e0f31604f8e7342926b6586e677abc91e43`),
`data/raw/soccertrack_v2/117093.txt` (6,221,412 bytes, SHA-256
`f081ed8f4c7feb76e0fb0982c645fe6ae2039cf69bf2ffeaa787896fa01e2331`) and
`data/raw/soccertrack_v2/README.md` (2,589 bytes).

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Rerun of `scripts/check_splits.py` equals its log | pass | `python scripts/check_splits.py --log <scratch>/rerun_split_check.txt`, exit code 0, 9 lines, identical to `data_manifest/split_check.txt` line by line (appendix A). `--log` was pointed at scratch because the script rewrites its log on every run |
| 2 | Manifest equals the files on disk | pass | Appendix B, section C: 19,786 rows, 0 on disk and not in manifest, 0 in manifest and not on disk, 0 duplicate rows, 0 rows whose split differs from the folder |
| 3 | Match-id rule cannot merge or split matches in this data | pass | Appendix B, section D: every stem ends in one (12,031) or two (7,755) all-digit tokens; the auditor's rule (strip all trailing all-digit tokens) agrees with the manifest on all 19,786 stems; no match id ends in a digit; no match id is a prefix of another; no date+home+away appears under two ids |
| 4 | No match in two splits | pass | Appendix B, section D: 290 / 55 / 54 matches, 399 distinct, 0 in more than one split under both rules |
| 5 | No identical image in two splits | pass | Appendix B, section E: 19,786 images hashed, 19,775 distinct digests, 0 groups across splits |
| 6 | Identical images inside a split | pass (matches claim) | 11 pairs, 10 in train and 1 in val, 0 in test. Each pair is a frame and its `_<n>_0` or `_<n>_1` twin in the same match |
| 7 | Identical label files across splits | pass | Appendix B, section F: 19,786 non-empty label files hashed, 0 identical across splits |
| 8 | Images and labels pair up | pass | Appendix B, section A: per split 0 images without a label file, 0 label files without an image, 0 zero-byte label files |
| 9 | Label rows valid, train and val | pass | Appendix B, section G: 0 rows with other than 5 fields, 0 non-numeric, class ids only 0 and 1, 0 coordinates outside 0..1, 0 box edges outside 0..1, 0 zero-area boxes |
| 10 | Mutation: one row of a match moved to another split | pass | `m1`: script prints the match with `['train', 'val']`, `FAIL`, exit code 1 |
| 11 | Mutation: a val row points at a byte copy of a train image | pass | `m2`: "groups of identical bytes across splits: 1", `FAIL`, exit code 1 |
| 12 | Script notices a manifest that no longer matches the disk | **fail** | `m3` to `m6` all end `OK`, exit code 0 (problem 5) |
| 13 | Split by match, not by random frames | pass | `prepare_data.py` has no random call; split comes from the folder name; `grep random\|seed\|shuffle scripts/*.py` finds only the image-size sample in `inspect_h250.py` lines 135 to 136 |
| 14 | `prepare_data.py` is repeatable | pass | Run with all three outputs pointed at scratch: the manifest is byte-identical to `data_manifest/manifest.csv`. The run then stopped with an error while writing the yaml (problem 6), so the yaml and summary were compared by reading the code, not by rerun |
| 15 | Scripts do not open test contents | pass | `prepare_data.py` lists names only. `check_splits.py` hashes raw bytes. `inspect_h250.py` lists names for valid and test and opens images and labels for train only (lines 132 to 181) |
| 16 | `check_splits.py` hashes images and exits non-zero on failure | pass | SHA-256 over file bytes, lines 28 to 33 and 91 to 110; `sys.exit(1)` at line 115; confirmed by checks 10 and 11 |
| 17 | `configs/h250.yaml` class order and paths | pass | 0 = ball, 1 = player, same as `DATA.md` and the Zenodo description (which calls class 1 "person"); train boxes are 11,189 of class 0 and 199,350 of class 1 with at most 2 class-0 boxes per image, consistent with 0 = ball. The three paths exist relative to `configs/`. No `path` key, no absolute path |
| 18 | `configs/h250.yaml` loads in the training tool | not checked | The training library is not installed in the audit environment |
| 19 | No `labels.cache` under `data/` | pass | File search under `data/` finds none |
| 20 | Clip facts | pass | `python scripts/mp4_info.py --out <scratch>/clip.txt` output is identical to `data_manifest/clip_117093_info.txt`. Auditor's own read of `117093.txt`: 131,472 rows, 10 fields each, frames 0 to 5975 (5,976 distinct), ids 1 to 22, 22 boxes on every frame, last four fields always `-1,-1,-1,-1`, no class field |
| 21 | Clip resolution and frame rate by decoding | not checked | No video decoder available; values come from the MP4 container headers only |
| 22 | MD5 of the zip | pass | Re-hashed: `cdc2401a3275615da894a1b8edfec119`, equal to `DATA.md` and to the Zenodo record. It is in no log (problem 1) |
| 23 | Licence statements against the source pages | **fail** | Problems 2 to 4 |
| 24 | No personal names, user names, absolute paths, e-mail addresses, keys or private names in audited files | pass | Pattern search over all audited text files and the manifest: 0 hits apart from the two public dataset URLs |
| 25 | `.gitignore` covers data, video, weights, caches | pass, with gaps | `data/`, `runs/`, `*.pt`, `*.mp4`, `*.zip` are covered, and label caches fall under `data/`. Gaps in problem 7 |
| 26 | Datasets and footage not committed | not checked | No git repository exists yet |

## Number trace

Log line numbers refer to the files in `data_manifest/`. "Recomputed" is the auditor's own
script (appendix B), not the project's code.

| `DATA.md` claim | Log source | Recomputed | Result |
|---|---|---|---|
| `YOLO.zip` 2,544,758,991 bytes | none | 2,544,758,991 | **no log found** (value correct) |
| MD5 `cdc2401a…c119` | none | same | **no log found** (value correct) |
| train: 290 matches, 14,368 images | `prepare_data.txt` 3 | 290, 14,368 | matches |
| val: 55 matches, 2,726 images | `prepare_data.txt` 4 | 55, 2,726 | matches |
| test: 54 matches, 2,692 images | `prepare_data.txt` 5 | 54, 2,692 (and 2,692 label files) | matches |
| train player boxes 199,350, ball boxes 11,189 | `h250_inspection.txt` 84 | 199,350, 11,189 | matches |
| No train image has more than 2 class-0 boxes | `h250_inspection.txt` 86 | max 2 (8 images) | matches |
| Match ids in more than one split: 0 | `split_check.txt` 4 | 0 | matches |
| Identical file names in more than one split: 0 | `split_check.txt` 5 | 0 | matches |
| Identical image bytes across splits: 0, over 19,786 images | `split_check.txt` 6 to 7 | 0 over 19,786 | matches |
| Identical bytes inside a split: 11 groups, 10 train, 1 val | `split_check.txt` 8 | 11, 10 train, 1 val | matches |
| All 19,786 names match the rule | `h250_inspection.txt` 64, 66, 68; `prepare_data.txt` 1 | 19,786 | matches |
| Six competitions, 2014-15 to 2016-17, in all three splits | `h250_inspection.txt` 77 to 79 | 6 leagues and 3 seasons in each split | matches |
| Ball width, source: 10.28 / 16.67 / 31.53 | `h250_inspection.txt` 89 | 10.28 / 16.67 / 31.53 (all 11,189 boxes) | matches |
| Ball width at 640: 4.78 / 7.33 / 13.90 | `h250_inspection.txt` 91 | 4.78 / 7.33 / 13.90 | matches |
| Ball width at 960: 7.16 / 10.99 / 20.85 | `h250_inspection.txt` 92 | 7.16 / 10.99 / 20.85 | matches |
| Clip 4096x1080, 25 fps, 5,976 frames | `clip_117093_info.txt` 3 | same from the project script; not decoded | matches |
| 22 boxes per frame, 131,472 rows, frames 0 to 5975 | `clip_117093_info.txt` 6 to 9 | same | matches |
| No ball labels and no referee labels in the clip | none in `data_manifest/`; stated in `data/raw/soccertrack_v2/README.md` | file has 22 ids and no class field | **no log found** (consistent with the data) |
| Sample of 500 train images: 330 / 161 / 8 / 1 | `h250_inspection.txt` 82 | same with seed 0 | matches |
| About 18 player boxes per ball box | `h250_inspection.txt` 84 | 17.82 | matches |
| 22.2% of train images have no ball (3,187 of 14,368) | `h250_inspection.txt` 85 to 86 | 3,187 = 22.18% | matches |
| Train: 0 zero-area boxes, 0 out of range | `h250_inspection.txt` 87 to 88 | 0, 0 | matches |
| "release v1.2" of the clip dataset | none | not checked | **no log found** |

Extra values recomputed for val, which `DATA.md` marks "not counted" or "not measured":
36,834 player boxes, 2,205 ball boxes, 80.78% of images with a ball, median ball width 17.31 px
at source, 7.56 px at 640 and 11.33 px at 960, 0 invalid rows or boxes.

## Problems

Severity: blocker, should fix, note. No blocker for the data itself was found.

1. **Should fix (cause of rejection). Zip size and MD5 are in no log.**
   Where: `DATA.md` lines 3 and 20. How to see: search `data_manifest/` for `cdc2401a` or
   `2544758991`; no hit. Either log the download check or change line 3.

2. **Should fix (cause of rejection). Consent claims are stronger than the sources checked.**
   - `DATA.md` lines 38 to 39: "The paper states that players gave written informed consent
     covering public release". The dataset page says nothing about player consent or who filmed.
     `data/raw/soccertrack_v2/README.md` has no line about licence, consent or access terms at
     all; its only provenance line is "Downloaded 2026-08-29 from the organisers' public Google
     Drive". The auditor did not read the paper, so the claim is unverified; it needs the paper
     section or a quote.
   - `DATA.md` lines 47 to 48: "the people shown did not consent". No source says this. What is
     known is that the Zenodo page states nothing about consent or broadcast rights.

3. **Should fix (cause of rejection). Access terms of the clip are understated and not recorded.**
   `DATA.md` line 37 says access is "gated behind a login". The page requires accepting
   conditions and sharing contact details. The text of those conditions is not in `DATA.md`,
   so line 50 ("Frames ... may be shown with attribution") rests on the CC BY 4.0 tag alone.
   Also unrecorded: the box files and 4-minute clips come from the SoccerTrack Challenge
   (MMSports 2025) and, by the on-disk README, were first distributed from the organisers'
   drive; and match 117093 is in that dataset's own validation split (the on-disk README lists
   it under "Training Dataset" of the challenge). This does not affect leakage here, because
   nothing is trained on that dataset, but `DATA.md` should say so.

4. **Should fix. The owner's licence decision is not recorded.** The plan says to stop and ask
   the owner about dataset and video licence before downloading or publishing. Both datasets
   are already downloaded; `DATA.md` does not say who decided or when. Unverified by the
   auditor and unsourced in `DATA.md`: "upstream SoccerNet-v3 code repository is MIT", "its
   paper says the dataset will be freely downloadable", "release v1.2", and the two paper
   identifiers in the attribution section.

5. **Should fix. `check_splits.py` trusts the manifest and never looks at the folders.**
   Training reads the folders through `configs/h250.yaml`, not the manifest. On copies of the
   manifest, each of these ends with `OK` and exit code 0 (run with `--no-hash`):
   - `m3`: one row deleted while its image stays on disk
   - `m4`: all 62 rows of one train match relabelled `test` while the files stay in `train/`
   - `m5`: one row duplicated
   - `m6`: one row's `match_id` replaced by the text `bogus`

   Today the manifest equals the disk (check 2), so this is not a current leak. The script also
   accepts an absolute path in the `image` column.

6. **Note. `prepare_data.py` can leave half its outputs.** With `--yaml` on a different drive
   from `--yolo-dir` it writes the manifest and then stops with
   `ValueError: path is on mount ...` from `os.path.relpath` (line 28), before the yaml and the
   summary log. With default arguments this cannot happen.

7. **Should fix before the first commit. `.gitignore` gaps, and it changed during the audit.**
   Not covered: `__pycache__/`, exported weights other than `*.pt` (for example `*.onnx`,
   `*.engine`), video other than `*.mp4`, and frames or pictures extracted outside `data/` and
   `runs/`. The file changed from 34 to 42 bytes at 20:32 while the audit ran (a `.venv/` line
   was added and a `.venv` folder appeared). The auditor did not make that change.

8. **Note. Files outside the documented layout.** `data/split_check.txt` (839 bytes, an older
   transcript of both scripts) and `data/raw/soccernet_v3_h250/inspection.txt` (byte-identical
   to `data_manifest/h250_inspection.txt`). Both are under the ignored `data/` folder.

9. **Note. Facts `DATA.md` leaves out.**
   - Over all train images there are five sizes, not four: 1280x720 9,845; 1920x1080 4,280;
     854x480 143; 1366x768 63; 704x576 37. The sample of 500 missed 1366x768.
   - The smallest train match has 1 image.
   - Two match names contain a team written `1.FSVMainz05`, so `<Home><score>` cannot be parsed
     by digits alone. The match-id rule does not depend on that and is unaffected.
   - The clip has an audio track (`clip_117093_info.txt` line 4).
   - `data/raw/soccertrack_v2/README.md` contains an e-mail address of the challenge organisers.
     It sits under the ignored `data/` folder and must stay uncommitted.

10. **Note. Log line endings differ.** `h250_inspection.txt` has CRLF line ends, the other logs
    LF, so a rerun on another system will not be byte-identical.

## Licence comparison in detail

| Point | `DATA.md` | Finding |
|---|---|---|
| Date the terms were read | Line 32: 28 December 2026 | present |
| H250 licence | CC BY 4.0, stated by the Zenodo record | same as the page. `DATA.md` lines 35 to 36 and 46 to 48 correctly say the broadcasters' rights are not stated |
| H250 MD5, size, DOI, class meaning, 14,368 / 2,726 / 2,692 | lines 19 to 21, 70 to 74, 89 to 93 | same as the page |
| Clip licence | CC BY 4.0 stated by the page | same as the page |
| Clip gate | "gated behind a login" | weaker than the page (problem 3) |
| Player consent for the clip | claimed, source "the paper" | not on the page or in the on-disk README; unverified (problem 2) |
| Results, weights, frames kept apart | results: metrics and charts from H250; frames: none from H250, clip frames with attribution; weights: not committed unless the owner decides | separated. Whether either licence allows publishing weights is not stated |
| "Metrics only from H250, pictures only from the clip" | lines 48 to 51 | stated in substance, not as one rule |
| Attribution text for both | lines 57 to 61 | present; identifiers not verified |
| Ball and referee labels for the clip are hand-made | lines 136 to 138 | stated |
| Clip match not in train, val or test | line 130 | stated |

## Gaps and not checked

- No git repository, so no commit can be named and "not committed" cannot be tested.
- No task sheet and no implementer handoff exist for T1 in `docs/agent-log/`.
- T0 (environment, repository, CI), on which T1 depends, was not finished when the audit began.
- `configs/h250.yaml` was not load-tested (training library not installed).
- Clip resolution, frame rate and frame count come from container headers, not from decoding.
- Near-duplicate images across splits (re-encoded or neighbouring frames) were not measured by
  anyone; only exact bytes.
- The papers, the upstream code licence and the live dataset pages were not re-read during this
  audit. Licence facts were compared with notes taken from the source pages on 28 December 2026.
- Test labels and images were not opened, so box validity in test is unknown.

## What the auditor did and did not do

- Used Python 3.12 standard library only. No GPU, no training, no installs, no downloads.
- Test split: listed file names, read file sizes and hashed file bytes. No test image was
  decoded and no test label was parsed.
- Ran `check_splits.py`, `mp4_info.py` and `prepare_data.py` only with their outputs pointed
  at a scratch folder outside the project. `inspect_h250.py` was audited by reading it and by
  independent recomputation.
- Mutation tests ran on copies of the manifest in the scratch folder. The scratch folder was
  deleted at the end.
- Changed nothing in the project. The only file written is this report.

## Appendix A: rerun of `scripts/check_splits.py`

```
train images  14368  distinct matches  290
val   images   2726  distinct matches   55
test  images   2692  distinct matches   54
match ids in more than one split: 0
identical file names in more than one split: 0
images hashed (sha256 of file bytes): 19786 missing files: 0
groups of identical bytes across splits: 0
groups of identical bytes inside one split (not an error): 11 by split: {'train': 10, 'val': 1, 'test': 0}
OK: no leakage found by match id, file name or exact image bytes
exit code: 0
```

Mutation runs (first line of each is the change made to the copy):

```
m1: row 100 (a train image of ...CrystalPalace1-2Arsenal) set to split val
match ids in more than one split: 1
    england_epl_2014-2015_2015-02-21-18-00CrystalPalace1-2Arsenal ['train', 'val']
FAIL: 1 match ids are in more than one split
exit code: 1

m2: first val row points at a byte copy, in scratch, of the first train image
images hashed (sha256 of file bytes): 19786 missing files: 0
groups of identical bytes across splits: 1
    ['train/images/england_epl_2014-2015_2015-02-21-18-00Chelsea1-1Burnley_0.jpg', '<scratch>/copy_of_train_image.jpg']
FAIL: 1 groups of identical image bytes span more than one split
exit code: 1

m3: one train row deleted            -> train images 14367, OK, exit code 0
m4: one train match (62 rows) -> test -> train 14306 / 289 matches, test 2754 / 55 matches, OK, exit code 0
m5: one train row duplicated         -> train images 14369, OK, exit code 0
m6: one val match_id set to "bogus"  -> val distinct matches 56, OK, exit code 0
```

## Appendix B: auditor's independent check

Own script, own file-name rule, own JPEG header reader. Sample names in section B were drawn
with a fixed seed.

```
=== A. files on disk ===
train: image files 14368 ext {'.jpg': 14368} label files 14368 ext {'.txt': 14368} images without label 0 labels without image 0 zero-byte label files 0 other entries in split folder []
   case-insensitive duplicate names: 0
val: image files 2726 ext {'.jpg': 2726} label files 2726 ext {'.txt': 2726} images without label 0 labels without image 0 zero-byte label files 0 other entries in split folder []
   case-insensitive duplicate names: 0
test: image files 2692 ext {'.jpg': 2692} label files 2692 ext {'.txt': 2692} images without label 0 labels without image 0 zero-byte label files 0 other entries in split folder []
   case-insensitive duplicate names: 0

=== B. example names (30 per split, random seed 7) ===
-- train
    england_epl_2015-2016_2015-09-26-17-00Liverpool3-2AstonVilla_0_1.jpg
    england_epl_2015-2016_2015-10-03-17-00ManchesterCity6-1NewcastleUtd_39.jpg
    england_epl_2015-2016_2015-11-07-18-00ManchesterUnited2-0WestBrom_25.jpg
    england_epl_2015-2016_2015-11-07-18-00ManchesterUnited2-0WestBrom_8.jpg
    england_epl_2015-2016_2015-12-19-18-00Chelsea3-1Sunderland_14_1.jpg
    england_epl_2015-2016_2015-12-26-18-00Chelsea2-2Watford_11_0.jpg
    england_epl_2015-2016_2016-01-13-22-45Chelsea2-2WestBrom_26_2.jpg
    england_epl_2015-2016_2016-01-24-19-00Arsenal0-1Chelsea_8.jpg
    england_epl_2015-2016_2016-02-07-19-00Chelsea1-1ManchesterUnited_8.jpg
    england_epl_2015-2016_2016-05-07-17-00Sunderland3-2Chelsea_14_0.jpg
    england_epl_2016-2017_2016-10-22-19-30Liverpool2-1WestBrom_16.jpg
    europe_uefa-champions-league_2014-2015_2014-11-05-22-45Ajax0-2Barcelona_0_0.jpg
    europe_uefa-champions-league_2014-2015_2014-12-09-22-45Benfica0-0BayerLeverkusen_15_0.jpg
    europe_uefa-champions-league_2014-2015_2014-12-10-22-45BayernMunich3-0CSKAMoscow_20.jpg
    europe_uefa-champions-league_2015-2016_2015-11-03-22-45B.Monchengladbach1-1Juventus_5_2.jpg
    europe_uefa-champions-league_2015-2016_2015-11-24-22-45MaccabiTelAviv0-4Chelsea_30_1.jpg
    europe_uefa-champions-league_2016-2017_2016-10-19-21-45ParisSG3-0Basel_13_0.jpg
    europe_uefa-champions-league_2016-2017_2017-04-18-21-45RealMadrid4-2BayernMunich_28.jpg
    france_ligue-1_2015-2016_2015-09-26-18-30Nantes1-4ParisSG_17.jpg
    france_ligue-1_2016-2017_2016-09-09-21-45ParisSG1-1StEtienne_19.jpg
    france_ligue-1_2016-2017_2017-05-14-22-00StEtienne0-5ParisSG_14.jpg
    germany_bundesliga_2015-2016_2016-01-31-19-30BayernMunich2-0Hoffenheim_17.jpg
    germany_bundesliga_2016-2017_2016-12-10-17-30FCKoln1-1Dortmund_15.jpg
    italy_serie-a_2014-2015_2015-02-15-14-30ACMilan1-1Empoli_8.jpg
    italy_serie-a_2014-2015_2015-05-16-19-00Inter1-2Juventus_6_0.jpg
    italy_serie-a_2016-2017_2016-12-04-14-30ACMilan2-1Crotone_10.jpg
    italy_serie-a_2016-2017_2016-12-17-20-00ACMilan0-0Atalanta_11.jpg
    italy_serie-a_2016-2017_2017-02-12-14-30Crotone0-2ASRoma_0.jpg
    spain_laliga_2016-2017_2017-02-26-18-15Atl.Madrid1-2Barcelona_17.jpg
    spain_laliga_2016-2017_2017-03-01-21-30Barcelona6-1Gijon_3_2.jpg
-- val
    england_epl_2015-2016_2016-02-27-18-00Southampton1-2Chelsea_4_0.jpg
    england_epl_2016-2017_2016-09-10-17-00Arsenal2-1Southampton_28.jpg
    england_epl_2016-2017_2016-10-17-22-00Liverpool0-0ManchesterUnited_21.jpg
    england_epl_2016-2017_2016-10-17-22-00Liverpool0-0ManchesterUnited_2_0.jpg
    england_epl_2016-2017_2016-10-29-14-30Sunderland1-4Arsenal_0_0.jpg
    england_epl_2016-2017_2016-10-29-14-30Sunderland1-4Arsenal_26.jpg
    england_epl_2016-2017_2016-10-29-14-30Sunderland1-4Arsenal_4_1.jpg
    england_epl_2016-2017_2016-10-29-17-00Tottenham1-1Leicester_35.jpg
    england_epl_2016-2017_2016-11-26-18-00Liverpool2-0Sunderland_10.jpg
    england_epl_2016-2017_2016-11-26-18-00Liverpool2-0Sunderland_18_0.jpg
    europe_uefa-champions-league_2014-2015_2014-11-04-22-45RealMadrid1-0Liverpool_4.jpg
    europe_uefa-champions-league_2014-2015_2015-05-06-21-45Barcelona3-0BayernMunich_23.jpg
    europe_uefa-champions-league_2016-2017_2016-09-28-21-45Ludogorets1-3ParisSG_10_4.jpg
    europe_uefa-champions-league_2016-2017_2016-09-28-21-45Ludogorets1-3ParisSG_31.jpg
    europe_uefa-champions-league_2016-2017_2017-02-15-22-45RealMadrid3-1Napoli_44.jpg
    germany_bundesliga_2015-2016_2015-09-26-16-301.FSVMainz050-3BayernMunich_13_2.jpg
    germany_bundesliga_2016-2017_2016-09-23-21-30Dortmund3-1SCFreiburg_23_2.jpg
    italy_serie-a_2014-2015_2015-04-11-21-45Verona0-3Inter_29_1.jpg
    italy_serie-a_2015-2016_2015-11-07-22-45ACMilan0-0Atalanta_25_1.jpg
    italy_serie-a_2015-2016_2015-11-07-22-45ACMilan0-0Atalanta_37.jpg
    italy_serie-a_2016-2017_2016-09-17-21-45Napoli3-1Bologna_2_0.jpg
    spain_laliga_2014-2015_2015-02-22-23-00Elche0-2RealMadrid_30_1.jpg
    spain_laliga_2015-2016_2015-09-12-17-00Espanyol0-6RealMadrid_26_0.jpg
    spain_laliga_2015-2016_2016-02-07-22-30GranadaCF1-2RealMadrid_30.jpg
    spain_laliga_2015-2016_2016-02-21-18-00Malaga1-1RealMadrid_35.jpg
    spain_laliga_2015-2016_2016-04-09-17-00RealMadrid4-0Eibar_18.jpg
    spain_laliga_2015-2016_2016-04-09-17-00RealMadrid4-0Eibar_5_0.jpg
    spain_laliga_2016-2017_2017-02-26-22-45Villarreal2-3RealMadrid_27.jpg
    spain_laliga_2016-2017_2017-02-26-22-45Villarreal2-3RealMadrid_5.jpg
    spain_laliga_2016-2017_2017-03-01-23-30RealMadrid3-3LasPalmas_9.jpg
-- test
    england_epl_2015-2016_2015-10-03-19-30Chelsea1-3Southampton_20.jpg
    england_epl_2015-2016_2015-11-07-20-30StokeCity1-0Chelsea_11_0.jpg
    england_epl_2015-2016_2015-12-28-20-30ManchesterUnited0-0Chelsea_15.jpg
    england_epl_2015-2016_2015-12-28-20-30ManchesterUnited0-0Chelsea_18.jpg
    england_epl_2015-2016_2015-12-28-20-30ManchesterUnited0-0Chelsea_25.jpg
    england_epl_2015-2016_2016-03-01-22-45Norwich1-2Chelsea_17.jpg
    england_epl_2015-2016_2016-03-01-22-45Norwich1-2Chelsea_22.jpg
    england_epl_2016-2017_2016-09-24-14-30ManchesterUnited4-1Leicester_23.jpg
    england_epl_2016-2017_2016-09-24-14-30ManchesterUnited4-1Leicester_31.jpg
    england_epl_2016-2017_2016-10-15-14-30Chelsea3-0Leicester_0.jpg
    europe_uefa-champions-league_2014-2015_2014-11-04-20-00ZenitPetersburg1-2BayerLeverkusen_25.jpg
    europe_uefa-champions-league_2014-2015_2015-03-10-22-45RealMadrid3-4Schalke_34.jpg
    europe_uefa-champions-league_2015-2016_2016-04-05-21-45BayernMunich1-0Benfica_17.jpg
    europe_uefa-champions-league_2016-2017_2016-11-01-22-45ManchesterCity3-1Barcelona_18.jpg
    europe_uefa-champions-league_2016-2017_2017-03-08-22-45Barcelona6-1ParisSG_25.jpg
    germany_bundesliga_2016-2017_2016-11-05-17-30HamburgerSV2-5Dortmund_21_0.jpg
    italy_serie-a_2014-2015_2015-04-29-21-45Juventus3-2Fiorentina_22_0.jpg
    italy_serie-a_2015-2016_2015-09-27-21-45Inter1-4Fiorentina_3.jpg
    italy_serie-a_2016-2017_2016-12-04-17-00Lazio0-2ASRoma_30.jpg
    italy_serie-a_2016-2017_2017-01-29-17-00Sampdoria3-2ASRoma_13.jpg
    italy_serie-a_2016-2017_2017-01-29-17-00Sampdoria3-2ASRoma_9.jpg
    spain_laliga_2014-2015_2015-05-09-19-00Barcelona2-0RealSociedad_27.jpg
    spain_laliga_2015-2016_2015-12-05-18-00RealMadrid4-1Getafe_4_1.jpg
    spain_laliga_2015-2016_2016-02-27-18-00RealMadrid0-1Atl.Madrid_9.jpg
    spain_laliga_2015-2016_2016-05-08-18-00RealMadrid3-2Valencia_0_0.jpg
    spain_laliga_2015-2016_2016-05-08-18-00RealMadrid3-2Valencia_33_1.jpg
    spain_laliga_2016-2017_2016-09-10-21-30Barcelona1-2Alaves_15.jpg
    spain_laliga_2016-2017_2017-03-12-22-45RealMadrid2-1Betis_18.jpg
    spain_laliga_2016-2017_2017-03-12-22-45RealMadrid2-1Betis_24.jpg
    spain_laliga_2016-2017_2017-04-08-21-45Malaga2-0Barcelona_43_1.jpg

=== C. manifest vs disk ===
header: ['image', 'match_id', 'split'] rows: 19786 rows with != 3 fields: 0
duplicate image paths in manifest: 0
split values: {'train': 14368, 'val': 2726, 'test': 2692}
on disk, not in manifest: 0
in manifest, not on disk: 0
manifest split column differs from folder on disk: 0
manifest row order equals sorted disk order (train, valid, test): True

=== D. match ids, auditor's rule vs manifest column ===
trailing all-digit tokens per stem: {1: 12031, 2: 7755}
stems where auditor's id != manifest match_id: 0
auditor ids not matching the strict pattern league_comp_season_datetimeHomeH-AAway: 2
    germany_bundesliga_2015-2016_2015-09-26-16-301.FSVMainz050-3BayernMunich
    germany_bundesliga_2016-2017_2017-01-29-19-301.FSVMainz051-1Dortmund
train: matches (auditor rule) 290  matches (manifest column) 290
val: matches (auditor rule) 55  matches (manifest column) 55
test: matches (auditor rule) 54  matches (manifest column) 54
total distinct: auditor 399 manifest 399
match ids in >1 split, auditor rule: []
match ids in >1 split, manifest column: []
match ids ending in a digit (team name ends in digits): 0
league+season+kickoff keys holding more than one match id (simultaneous kick-offs): 35
league+season+kickoff keys present in >1 split (different matches, same kick-off): 15
    ('europe_uefa-champions-league', '2014-2015', '2014-11-04-22-45') ['train', 'val'] ['europe_uefa-champions-league_2014-2015_2014-11-04-22-45Arsenal3-3Anderlecht', 'europe_uefa-champions-league_2014-2015_2014-11-04-22-45Dortmund4-1Galatasaray', 'europe_uefa-champions-league_2014-2015_2014-11-04-22-45RealMadrid1-0Liverpool']
    ('europe_uefa-champions-league', '2014-2015', '2015-02-17-22-45') ['train', 'val'] ['europe_uefa-champions-league_2014-2015_2015-02-17-22-45ParisSG1-1Chelsea', 'europe_uefa-champions-league_2014-2015_2015-02-17-22-45ShakhtarDonetsk0-0BayernMunich']
    ('europe_uefa-champions-league', '2014-2015', '2015-03-10-22-45') ['test', 'val'] ['europe_uefa-champions-league_2014-2015_2015-03-10-22-45FCPorto4-0Basel', 'europe_uefa-champions-league_2014-2015_2015-03-10-22-45RealMadrid3-4Schalke']
    ('europe_uefa-champions-league', '2014-2015', '2015-04-15-21-45') ['test', 'train'] ['europe_uefa-champions-league_2014-2015_2015-04-15-21-45FCPorto3-1BayernMunich', 'europe_uefa-champions-league_2014-2015_2015-04-15-21-45ParisSG1-3Barcelona']
    ('europe_uefa-champions-league', '2015-2016', '2015-09-16-21-45') ['train', 'val'] ['europe_uefa-champions-league_2015-2016_2015-09-16-21-45ASRoma1-1Barcelona', 'europe_uefa-champions-league_2015-2016_2015-09-16-21-45BayerLeverkusen4-1BATE', 'europe_uefa-champions-league_2015-2016_2015-09-16-21-45Chelsea4-0MaccabiTelAviv', 'europe_uefa-champions-league_2015-2016_2015-09-16-21-45Dyn.Kiev2-2FCPorto', 'europe_uefa-champions-league_2015-2016_2015-09-16-21-45Gent1-1Lyon', 'europe_uefa-champions-league_2015-2016_2015-09-16-21-45OlympiakosPiraeus0-3BayernMunich']
    ('europe_uefa-champions-league', '2015-2016', '2015-09-29-21-45') ['train', 'val'] ['europe_uefa-champions-league_2015-2016_2015-09-29-21-45Arsenal2-3OlympiakosPiraeus', 'europe_uefa-champions-league_2015-2016_2015-09-29-21-45Barcelona2-1BayerLeverkusen', 'europe_uefa-champions-league_2015-2016_2015-09-29-21-45FCPorto2-1Chelsea', 'europe_uefa-champions-league_2015-2016_2015-09-29-21-45Lyon0-1Valencia']
    ('europe_uefa-champions-league', '2015-2016', '2015-11-03-22-45') ['test', 'train', 'val'] ['europe_uefa-champions-league_2015-2016_2015-11-03-22-45B.Monchengladbach1-1Juventus', 'europe_uefa-champions-league_2015-2016_2015-11-03-22-45Benfica2-1Galatasaray', 'europe_uefa-champions-league_2015-2016_2015-11-03-22-45ManchesterUnited1-0CSKAMoscow', 'europe_uefa-champions-league_2015-2016_2015-11-03-22-45PSV2-0Wolfsburg', 'europe_uefa-champions-league_2015-2016_2015-11-03-22-45RealMadrid1-0ParisSG', 'europe_uefa-champions-league_2015-2016_2015-11-03-22-45ShakhtarDonetsk4-0MalmoFF']
    ('europe_uefa-champions-league', '2015-2016', '2015-11-25-22-45') ['test', 'train'] ['europe_uefa-champions-league_2015-2016_2015-11-25-22-45Atl.Madrid2-0Galatasaray', 'europe_uefa-champions-league_2015-2016_2015-11-25-22-45B.Monchengladbach4-2Sevilla', 'europe_uefa-champions-league_2015-2016_2015-11-25-22-45Juventus1-0ManchesterCity', 'europe_uefa-champions-league_2015-2016_2015-11-25-22-45MalmoFF0-5ParisSG', 'europe_uefa-champions-league_2015-2016_2015-11-25-22-45ShakhtarDonetsk3-4RealMadrid']
    ('europe_uefa-champions-league', '2016-2017', '2016-09-13-21-45') ['train', 'val'] ['europe_uefa-champions-league_2016-2017_2016-09-13-21-45Barcelona7-0Celtic', 'europe_uefa-champions-league_2016-2017_2016-09-13-21-45Dyn.Kiev1-2Napoli']
    ('europe_uefa-champions-league', '2016-2017', '2016-09-28-21-45') ['train', 'val'] ['europe_uefa-champions-league_2016-2017_2016-09-28-21-45Ludogorets1-3ParisSG', 'europe_uefa-champions-league_2016-2017_2016-09-28-21-45Napoli4-2Benfica']
    ('germany_bundesliga', '2014-2015', '2015-05-09-16-30') ['test', 'train'] ['germany_bundesliga_2014-2015_2015-05-09-16-30BayernMunich0-1FCAugsburg', 'germany_bundesliga_2014-2015_2015-05-09-16-30Dortmund2-0HerthaBerlin']
    ('italy_serie-a', '2016-2017', '2016-10-26-21-45') ['train', 'val'] ['italy_serie-a_2016-2017_2016-10-26-21-45Napoli2-0Empoli', 'italy_serie-a_2016-2017_2016-10-26-21-45Sassuolo1-3ASRoma']
    ('italy_serie-a', '2016-2017', '2017-01-15-17-00') ['train', 'val'] ['italy_serie-a_2016-2017_2017-01-15-17-00Napoli3-1Pescara', 'italy_serie-a_2016-2017_2017-01-15-17-00Udinese0-1ASRoma']
    ('italy_serie-a', '2016-2017', '2017-05-28-19-00') ['train', 'val'] ['italy_serie-a_2016-2017_2017-05-28-19-00ASRoma3-2Genoa', 'italy_serie-a_2016-2017_2017-05-28-19-00Sampdoria2-4Napoli']
    ('spain_laliga', '2014-2015', '2015-05-17-20-00') ['train', 'val'] ['spain_laliga_2014-2015_2015-05-17-20-00Atl.Madrid0-1Barcelona', 'spain_laliga_2014-2015_2015-05-17-20-00Espanyol1-4RealMadrid']
same date+home+away under more than one match id (one match split in two names): 0
match ids that are a prefix of another match id: 0
train: images per match min 1 median 50.0 max 97
val: images per match min 16 median 49.0 max 78
test: images per match min 7 median 52.0 max 82
competition_season counts per split (auditor rule):
    train 18 groups; leagues: ['england_epl', 'europe_uefa-champions-league', 'france_ligue-1', 'germany_bundesliga', 'italy_serie-a', 'spain_laliga'] seasons: ['2014-2015', '2015-2016', '2016-2017']
    val 15 groups; leagues: ['england_epl', 'europe_uefa-champions-league', 'france_ligue-1', 'germany_bundesliga', 'italy_serie-a', 'spain_laliga'] seasons: ['2014-2015', '2015-2016', '2016-2017']
    test 16 groups; leagues: ['england_epl', 'europe_uefa-champions-league', 'france_ligue-1', 'germany_bundesliga', 'italy_serie-a', 'spain_laliga'] seasons: ['2014-2015', '2015-2016', '2016-2017']

=== E. sha256 of every image ===
images hashed: 19786 distinct digests: 19775
digest groups spanning >1 split: 0
digest groups with >1 file inside one split: 11 {'train': 10, 'val': 1} files involved: 22
    train same match: True ['england_epl_2015-2016_2016-01-03-16-30CrystalPalace0-3Chelsea_11.jpg', 'england_epl_2015-2016_2016-01-03-16-30CrystalPalace0-3Chelsea_11_0.jpg']
    train same match: True ['england_epl_2015-2016_2016-03-05-18-00Chelsea1-1StokeCity_34.jpg', 'england_epl_2015-2016_2016-03-05-18-00Chelsea1-1StokeCity_34_0.jpg']
    train same match: True ['europe_uefa-champions-league_2016-2017_2016-11-23-22-45Celtic0-2Barcelona_1.jpg', 'europe_uefa-champions-league_2016-2017_2016-11-23-22-45Celtic0-2Barcelona_1_0.jpg']
    train same match: True ['europe_uefa-champions-league_2016-2017_2016-12-06-22-45Benfica1-2Napoli_31.jpg', 'europe_uefa-champions-league_2016-2017_2016-12-06-22-45Benfica1-2Napoli_31_0.jpg']
    train same match: True ['france_ligue-1_2016-2017_2016-12-21-22-50ParisSG5-0Lorient_27.jpg', 'france_ligue-1_2016-2017_2016-12-21-22-50ParisSG5-0Lorient_27_1.jpg']
    train same match: True ['italy_serie-a_2016-2017_2016-10-26-21-45Napoli2-0Empoli_7.jpg', 'italy_serie-a_2016-2017_2016-10-26-21-45Napoli2-0Empoli_7_0.jpg']
    train same match: True ['spain_laliga_2014-2015_2015-02-21-18-00Barcelona0-1Malaga_2.jpg', 'spain_laliga_2014-2015_2015-02-21-18-00Barcelona0-1Malaga_2_0.jpg']
    train same match: True ['spain_laliga_2016-2017_2016-08-20-19-15Barcelona6-2Betis_8.jpg', 'spain_laliga_2016-2017_2016-08-20-19-15Barcelona6-2Betis_8_0.jpg']
    train same match: True ['spain_laliga_2016-2017_2016-08-27-21-15RealMadrid2-1CeltaVigo_24.jpg', 'spain_laliga_2016-2017_2016-08-27-21-15RealMadrid2-1CeltaVigo_24_0.jpg']
    train same match: True ['spain_laliga_2016-2017_2017-05-21-21-00Barcelona4-2Eibar_0.jpg', 'spain_laliga_2016-2017_2017-05-21-21-00Barcelona4-2Eibar_0_0.jpg']
    val same match: True ['france_ligue-1_2016-2017_2016-10-28-21-45Lille0-1ParisSG_14.jpg', 'france_ligue-1_2016-2017_2016-10-28-21-45Lille0-1ParisSG_14_0.jpg']

=== F. sha256 of label files (bytes only) ===
non-empty label files hashed: 19786
identical non-empty label files spanning >1 split: groups 0 files 0 by split pair {}

=== G. recompute, train and valid only ===
-- train: images 14368 matches 290
   image sizes, all images: {'1280x720': 9845, '1920x1080': 4280, '854x480': 143, '1366x768': 63, '704x576': 37}
   image sizes, random.seed(0) sample of 500 of the sorted list: {'1280x720': 330, '1920x1080': 161, '854x480': 8, '704x576': 1}
   label files 14368 empty (no rows) 0 rows with != 5 fields 0 non-numeric rows 0 non-integer class ids 0 exact duplicate rows inside a file 0
   boxes per class id: {0: 11189, 1: 199350} class ids outside {0,1}: 0
   images with >=1 ball: 11181 of 14368 = 77.82% ; without ball 3187 = 22.18% ; balls per file {0: 3187, 1: 11173, 2: 8}
   person boxes per ball box: 17.82
   coords outside [0,1]: 0 ; box edge outside [0,1] (centre+-half): 0 ; zero or negative w/h: 0
   ball width source px: n 11189 p10 10.28 median 16.67 p90 31.53 min 4.01 max 229.61
   ball width at 640: n 11189 p10 4.78 median 7.33 p90 13.90 min 2.01 max 114.81
   ball width at 960: n 11189 p10 7.16 median 10.99 p90 20.85 min 3.01 max 172.21
-- val: images 2726 matches 55
   image sizes, all images: {'1280x720': 1876, '1920x1080': 850}
   label files 2726 empty (no rows) 0 rows with != 5 fields 0 non-numeric rows 0 non-integer class ids 0 exact duplicate rows inside a file 0
   boxes per class id: {0: 2205, 1: 36834} class ids outside {0,1}: 0
   images with >=1 ball: 2202 of 2726 = 80.78% ; without ball 524 = 19.22% ; balls per file {0: 524, 1: 2199, 2: 3}
   person boxes per ball box: 16.70
   coords outside [0,1]: 0 ; box edge outside [0,1] (centre+-half): 0 ; zero or negative w/h: 0
   ball width source px: n 2205 p10 10.32 median 17.31 p90 31.86 min 4.93 max 138.98
   ball width at 640: n 2205 p10 4.84 median 7.56 p90 13.49 min 2.21 max 69.49
   ball width at 960: n 2205 p10 7.26 median 11.33 p90 20.24 min 3.31 max 104.23

test: image files 2692 label files 2692 matches from names 54
```
