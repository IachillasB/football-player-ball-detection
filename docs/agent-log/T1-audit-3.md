# T1 audit, round 3

_Edited after delivery, see `REDACTIONS.md`._

- **Date:** 28 December 2026
- **Role:** auditor, fresh context. Took no part in building T1 or in the changes made after
  rounds 1 and 2. Reports problems and does not fix them.
- **Round 1:** `docs/agent-log/T1-audit-1.md`, 40,154 bytes, SHA-256
  `0c52740a5138ee5540eb07a1edf013e05d02834c36546525960b8a3c2daf1683`. Equal to the hash
  recorded in round 2. Same at the start and at the end of this audit. Not edited.
- **Round 2:** `docs/agent-log/T1-audit-2.md`, 36,114 bytes, SHA-256
  `6194ad32900754ab771ea8a28400788f6d551fa56f595891b8bfef0575d6f04c`. Same at the start and
  at the end of this audit. Not edited. No earlier record of this hash exists to compare
  with; the file's modification time (20:55 UTC) is before this audit began.
- **Task audited:** T1, data. Acceptance line in the plan: "Licence checked; no match in two
  splits."

## Verdict: accepted

Both acceptance lines pass. Every number in `DATA.md` traces to a log line. No licence or
consent sentence is stronger than its source as known to the auditor.

The cause of the round 2 rejection is gone: `DATA.md` no longer says who signed the consent
agreements. `DATA.md` is the only audited file that changed since round 2, and it changed
in exactly the two places claimed. This was shown by reversing the two changes and getting
the round 2 file back, byte for byte (see "The two changes").

The notes below remain open and do not block. One of them matters before any clip frame is
published: the text of the Hugging Face access conditions is still unread on record.

## Acceptance lines

| Line | Result | Why |
|---|---|---|
| No match in two splits | **pass** | Data, manifest, scripts and logs are byte-identical to round 2, so the round 2 result carries over. Rechecked now: image digest equal to round 2; rerun of `check_splits.py` byte-identical to its log, exit code 0 |
| Licence checked | **pass** | Sources, licences, read date, access gate, challenge origin, both split listings, the owner's decision and the owner's statement on the access conditions are recorded. The consent sentence now matches the source text as known. The access conditions are reported as the owner's statement and as unread, not as a verified fact |

## File hashes against round 2

SHA-256 of each file as read. Modification times are UTC, 28 December 2026.
There is still no git repository, so no commit can be named.

| File | Bytes | Modified | SHA-256 | Against round 2 |
|---|---|---|---|---|
| `DATA.md` | 10,417 | 21:00 | `d610e931c7323dcdde69bad2debbb8585ab90545fa67f430eb640871e683cf87` | **changed** (round 2: 10,111 bytes, `48aeb08a…2e0f10`) |
| `.gitignore` | 641 | 20:43 | `af35cef6f4e1299ff566bc93d56dadf2ae513e2d76726c123b675eb6e10ba821` | identical |
| `configs/h250.yaml` | 554 | 20:41 | `25138c1b4100bf9e0796ff26d006f726f69b6b253cc5019fcad9145b49c10cd6` | identical |
| `data_manifest/manifest.csv` | 3,064,621 | 20:41 | `4bac97c2a492de00fe41b9edf7ef6cf22111ea459bbe3957f72231bd63e5e9ec` | identical |
| `data_manifest/prepare_data.txt` | 243 | 20:41 | `094bc4af33cfa993c587a1f363270897f80d761edfa95980a339acfeee2c3c90` | identical |
| `data_manifest/split_check.txt` | 874 | 20:44 | `39ca04dfe2391095d62ad80f090dec358918dbeacc24f2bfc9fadcb480431e32` | identical |
| `data_manifest/h250_inspection.txt` | 7,154 | 20:24 | `b4dffb18adf482682c925c5455b537d3f9c7c0244689741e4b009e453a17bdfc` | identical |
| `data_manifest/clip_117093_info.txt` | 354 | 20:24 | `df130e233400c3afb651f1dba8257f78f174e987e11ab149f601804f9bbc1afc` | identical |
| `data_manifest/download_check.txt` | 500 | 20:43 | `82892fe63284b676b9c49fefdcec28f7a8b44080404e9270f1387dfc7bb3c799` | identical |
| `scripts/prepare_data.py` | 4,346 | 20:41 | `b31202375a4492f640fe0249fc2757951e1a100088d258873ebfd2041fd7c608` | identical |
| `scripts/check_splits.py` | 7,981 | 20:44 | `79b075f2c00953fbb0b15a1fb6b01e4541ebe64bea6ff38c8c6fa1b8b4fe35f1` | identical |
| `scripts/inspect_h250.py` | 7,862 | 20:23 | `8c29e836b3961267aea15ac7bd186dc62553f2603b095f73af6e196bfabade44` | identical |
| `scripts/mp4_info.py` | 4,518 | 20:24 | `d8a9c6d7eb643954dc5688c8c7f57f2ed0ed45247ca421ab83a1041179646aff` | identical |
| `requirements-lock.txt` | 1,334 | 20:41 | `df67c295f2e9362683ed6e1dfacae3417ee08f75ab7504f903a7815899144fbd` | identical |
| `docs/agent-log/T1-audit-1.md` | 40,154 | 20:34 | `0c52740a5138ee5540eb07a1edf013e05d02834c36546525960b8a3c2daf1683` | identical |
| `docs/agent-log/T1-audit-2.md` | 36,114 | 20:55 | `6194ad32900754ab771ea8a28400788f6d551fa56f595891b8bfef0575d6f04c` | new as a file (the round 2 report); unchanged during this audit |

Everything else under the project root, outside `data/` and `.venv/`:

- `.ultralytics/Ultralytics/settings.json`: 466 bytes, modified 20:41:20, SHA-256
  `3271f028d08c64627200d54359d6b0b52c16349b62d803a42304d1e3edfcfd51`. Round 2 recorded its
  size (466 bytes) but not its hash. Same size, and a modification time before the round 2
  report was written, so there is no sign of a change. Not changed during this audit.
- No other file exists there. The full list is the 16 files in the table, `settings.json`
  and this report. No `.git`, `runs/`, `datasets/`, `weights/` or `__pycache__` folder.

Data, not part of the repo:

| Item | Now | Round 2 |
|---|---|---|
| `YOLO.zip` size | 2,544,758,991 bytes | equal (MD5 not recomputed in this round) |
| `117093.mp4` SHA-256 | `dfe2260aaed37dacc98204b76f6f8e0f31604f8e7342926b6586e677abc91e43` | equal (`dfe2260a…c91e43`) |
| `117093.txt` SHA-256 | `f081ed8f4c7feb76e0fb0982c645fe6ae2039cf69bf2ffeaa787896fa01e2331` | equal (`f081ed8f…1e2331`) |
| `data/raw/soccertrack_v2/README.md` SHA-256 | `9ec942c8d789ae5d4944de1a8c86399f4bda538bf53e5092f6e201c6da8c6f08` | equal |
| Images in train / valid / test folders | 14,368 / 2,726 / 2,692, total 19,786, 19,775 distinct by SHA-256 | equal |
| Image digest | `cd5c1b7be48b1d7ee9f5d5485c1c923f1ef4b5e76d973eae3235e872d3a366da` | equal |

The image digest was reproduced. Round 2 did not spell out its construction; this one gives
the same value: SHA-256 of every file in the three `images` folders; one text line per image,
`<sha256 hex> <path>` with one space, the path relative to the `YOLO` folder with forward
slashes (for example `train/images/<name>.jpg`, folder name `valid` as on disk); lines sorted
by hash, then path; each line ended by a line feed, the last one too; SHA-256 of the UTF-8
bytes of that text.

## The two changes

Method. The round 2 report quotes the old consent bullet in full, with its line breaks
(problem 1). The auditor took the current `DATA.md`, put that old bullet back in place of the
current one (lines 54 to 61) and removed the new bullet (lines 66 to 69). The result is
10,111 bytes with SHA-256 `48aeb08ac3967bf573bf8c7477ccd09623708cf34132699699557d72402e0f10`,
which is the round 2 file. So these two passages are the only differences, down to the byte.
No number, no other sentence and no line break changed anywhere else.

| # | Claim | Verified? | Evidence |
|---|---|---|---|
| 1 | The SoccerTrack consent bullet uses the paper's wording and states that the paper does not say who signed | yes | Current text below. "the players signed" is gone. The one quoted string lies inside a single verified piece of the source. "It does not state who signed" is present. The identifiability caveat is kept |
| 2 | The access conditions section records the owner's statement that the conditions do not restrict sharing frames, and that the conditions text was not read | yes | New bullet below. Attributed to the project owner by role, dated, worded as a statement. Says the text was not read and is not recorded. The older access bullet (lines 62 to 65) is unchanged |

### Change 1: consent bullet, `DATA.md` lines 54 to 61

Current text, exact:

> - **(b), consent:** the paper (arXiv 2508.01802 v2, section 4.11 "Ethics and
>   consent") states that the recordings "were carried out under informed written
>   consent agreements" approved by a university ethics committee, covering public
>   release and redistribution of the recordings. It does not state who signed. The
>   same section says the release is
>   pseudonymised (names replaced by jersey numbers) and that individuals may remain
>   identifiable to people who know the teams. No approval number is given. The
>   dataset card states the pseudonymisation and says nothing about consent.

What changed against round 2: "says the players signed informed written consent agreements
approved by a university ethics committee, and that the consent covers "public release and
redistribution of the recordings"." became "states that the recordings "were carried out
under informed written consent agreements" approved by a university ethics committee,
covering public release and redistribution of the recordings. It does not state who signed."
The rest of the bullet has the same words; one line is now broken after "the release is".

Source facts given to the auditor (stored copy of the PDF of v2, section 4.11, retrieved
13 October 2026, checked twice on 28 December 2026): "All recordings were carried out under
informed written consent agreements" "approved by the ethical committee at the University of
Tsukuba" "and the consent covers public release and redistribution of the recordings." The
first sentence contains none of the words players, participants, athletes, teams, guardians.
The second sentence says the release is pseudonymised (personal names replaced by jersey
numbers) and that individuals may remain identifiable to those who know the teams.

Comparison, phrase by phrase:

| `DATA.md` | Source as known | Finding |
|---|---|---|
| "were carried out under informed written consent agreements" (the only quoted string) | inside the first piece, word for word | pass. It does not run across two pieces, so no join is involved |
| the recordings | "All recordings" | weaker than the source. Fine |
| approved by a university ethics committee | "approved by the ethical committee at the University of Tsukuba" | weaker than the source (committee not named). Fine |
| covering public release and redistribution of the recordings (not in quotation marks) | "the consent covers public release and redistribution of the recordings" | same content, paraphrased. The round 2 quotation marks were dropped, which is the safer form |
| It does not state who signed | first sentence has none of the five words checked | consistent. See note A for the limit of this check |
| pseudonymised (names replaced by jersey numbers); individuals may remain identifiable to people who know the teams | second sentence | present. Caveat kept |
| No approval number is given | nothing in the facts given | consistent; an absence cannot be confirmed from excerpts (as in round 2) |

Result: **pass.** No clause is stronger than the source as known.

### Change 2: access conditions, `DATA.md` lines 62 to 69

Current text, exact. The first bullet is unchanged from round 2; the second is new.

> - **(b), access conditions:** the dataset is gated. Read without login, the page
>   says: "You need to agree to share your Hugging Face information to access this
>   dataset", and that the conditions must be accepted to access the files. The page
>   shows the conditions only after login; wording of the conditions not recorded.
> - **(b), owner's statement, 28 December 2026:** the project owner, who accepted the
>   access conditions on the Hugging Face page, states that they do not restrict
>   sharing frames. The text of the conditions was not read for this document and is
>   not recorded here.

| Test | Result | Why |
|---|---|---|
| (a) Attributed to the project owner, by role, with a date, as a statement and not as a verified fact | pass | "owner's statement, 28 December 2026"; "the project owner ... states that". No name. The date agrees with the coordinator's record given to the auditor (the owner said this on 28 December 2026) |
| (b) Says the conditions text was not read or recorded | pass | "The text of the conditions was not read for this document and is not recorded here." The bullet before it still says "wording of the conditions not recorded". The auditor has not read the conditions either |
| (c) Claims no more than that | pass | Nowhere does `DATA.md` say as a fact that the conditions permit publishing frames |

Consistency with the rest of the page:

- **Decision** (lines 74 to 78), unchanged: "frames may be shown only from the SoccerTrack v2
  clip, with attribution." This is the owner's decision, worded as a decision. Consistent.
- **What is published from each** (lines 80 to 88), unchanged: "Frames from the SoccerTrack
  v2 clip may be shown with attribution (CC BY 4.0)." It gives the licence tag as its basis
  and does not claim that the gate conditions were checked. It does not overstate. It also
  does not point to the owner's statement or to the identifiability caveat (note B).

Round 2 item "should fix before any clip frame is published": **partly closed.** The owner's
statement is now on record. The text of the conditions is still unread and unrecorded by
the implementer and by the auditor, and the auditor cannot verify it.

## Checks carried over from round 2

The round 2 checks tested the data, the manifest, the four scripts, the config, the lock file,
`.gitignore` and the five logs. All of these have the same SHA-256 as in round 2, the image
digest over all 19,786 images is the same, and the clip, its annotation file and the on-disk
README have the same hashes. The same inputs and the same code give the same results, so the
round 2 results stand without a rerun:

- Checks 1 to 17 and 19 of round 2 (manifest, zip, split, mutations m1 to m7 and m2b,
  pairing of images and labels, reproduction of the logs, `.gitignore` coverage, config load
  test, lock file, "How to reproduce" against the scripts).
- Appendices A to D of round 2.

Not carried over but done again in this round:

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | File hashes against round 2 | pass | Table above. Only `DATA.md` differs |
| 2 | Image digest | pass | Equal to round 2 |
| 3 | Rerun of `check_splits.py` equals its log | pass | `python scripts/check_splits.py --log <scratch>/rerun_split_check.txt`, exit code 0, byte-identical to `data_manifest/split_check.txt` (17 lines, last line `OK: manifest equals the folders on disk; no leakage found by match id, file name or exact image bytes`) |
| 4 | `DATA.md` differs from round 2 only in the two claimed passages | pass | Reconstruction gives the round 2 hash |
| 5 | Every number in `DATA.md` traces to a log line | pass | Table below |
| 6 | Licence and consent sentences against sources (round 2 check 21) | pass | "The two changes" |
| 7 | Hygiene of `DATA.md` (round 2 check 18, for the changed file) | pass | Below |

Round 2 check 20 (datasets and footage not committed) is still not checkable: no git
repository.

## Number trace

The numbers in `DATA.md` are the same as in round 2 (check 4), and the logs are the same
files. Each number was looked up again in the log; the round 2 line references still hold.
"Recomputed" values are those of round 2 and were not computed again, except where marked.

| `DATA.md` claim | Log source | Result |
|---|---|---|
| `YOLO.zip` 2,544,758,991 bytes | `download_check.txt` 4 and 7 | matches (file size read again now: equal) |
| MD5 `cdc2401a…c119` | `download_check.txt` 4 and 11 | matches |
| train 290 matches, 14,368 images | `prepare_data.txt` 3 | matches (image count read again now) |
| val 55 matches, 2,726 images | `prepare_data.txt` 4 | matches (image count read again now) |
| test 54 matches, 2,692 images | `prepare_data.txt` 5 | matches (image count read again now) |
| train player boxes 199,350, ball boxes 11,189 | `h250_inspection.txt` 84 | matches |
| No train image has more than 2 class-0 boxes | `h250_inspection.txt` 86 | matches |
| Match ids in more than one split: 0 | `split_check.txt` 4 | matches (rerun now) |
| Identical file names in more than one split: 0 | `split_check.txt` 5 | matches (rerun now) |
| Identical bytes across splits: 0, over 19,786 images | `split_check.txt` 14 to 15 | matches (rerun now) |
| Identical bytes inside a split: 11 groups, 10 train, 1 val | `split_check.txt` 16 | matches (rerun now; 19,786 − 19,775 = 11 also from the auditor's hashes) |
| All 19,786 names match the rule | `h250_inspection.txt` 64, 66, 68; `prepare_data.txt` 1 | matches |
| Ball width, source: 10.28 / 16.67 / 31.53 | `h250_inspection.txt` 89 | matches |
| Ball width at 640: 4.78 / 7.33 / 13.90 | `h250_inspection.txt` 91 | matches |
| Ball width at 960: 7.16 / 10.99 / 20.85 | `h250_inspection.txt` 92 | matches |
| Sample of 500 train images: 330 / 161 / 8 / 1 | `h250_inspection.txt` 82 | matches |
| About 18 player boxes per ball box | `h250_inspection.txt` 84 | matches (199,350 / 11,189 = 17.82) |
| 22.2% of train images have no ball (3,187 of 14,368) | `h250_inspection.txt` 85 to 86 | matches (22.18%) |
| Train: 0 zero-area boxes, 0 out of range | `h250_inspection.txt` 87 to 88 | matches (tolerance: round 2 note 9) |
| Clip 4096x1080, 25 fps, 5,976 frames | `clip_117093_info.txt` 3 | matches |
| 22 boxes per frame, 131,472 rows, frames 0 to 5975 | `clip_117093_info.txt` 6 to 9 | matches |

No measured number was added or changed. The one new figure on the page is the date in the
new bullet (28 December 2026), which is a citation of the owner's statement, not a
measurement. The citation numbers listed in round 2 (paper version and date, section
numbers, benchmark split, "release v1.2", "MMSports 2025", "4-minute clips", "at most 250
px", "8 px stride") still have no log (round 2 note 3).

## Hygiene of `DATA.md`

Pattern search over the current file: no user name, no home path, no drive letter or other
absolute path, no e-mail address, no key or token pattern, neither of the two private
project names. The file is plain ASCII with LF line ends. The four URLs are the Zenodo DOI,
the dataset page (twice) and the Zenodo download address. The only personal names are the
two surnames of the H250 dataset authors in the citation, which attribution requires; they
were there in round 2. The owner appears only as "the project owner".

## Problems

None that block. No "should fix" item is new. New notes from this round:

- **Note A. "It does not state who signed" was checked on one sentence only.** The auditor's
  facts cover the first sentence of section 4.11, read through excerpts of a stored copy.
  That sentence names no signer. Whether the paper says who signed in another place was not
  checked. The claim is an absence, so it cannot make the consent look stronger than it is.
- **Note B. The page does not tie "frames may be shown" to its basis.** "What is published"
  line (b) cites only CC BY 4.0. The full basis on record is: the licence tag, the paper's
  consent sentence with its identifiability caveat, and the owner's statement about
  conditions whose text is unread. See the partly closed item above.
- **Note C. Two small wording points in the new text.** "who accepted the access conditions"
  is written as a fact; it comes from the owner and cannot be seen in the files. The closing
  sentence of the Licence section (lines 71 to 72: statements "were read from the source
  pages and papers") does not fit the new bullet, which is a statement by a person and not a
  reading of a page.

## Open notes

All remain open; none blocks. Line numbers in `DATA.md` after line 61 are 5 higher than in
the round 2 report.

Round 2:

- **2, partly closed.** Access conditions: owner's statement recorded, text unread. To be
  settled before a clip frame is published.
- **3.** "Every number on this page comes from a file in `data_manifest/`" is not true for
  citation numbers.
- **4.** `download_check.txt` is a hand-made transcript.
- **5.** The decision section does not state that approval came before download.
- **6.** `prepare_data.py` and `configs/h250.yaml` changed before round 2 without being
  listed; version string in the yaml comment will go stale.
- **7.** `.gitignore` gaps; `*.png` and `*.jpg` ignored everywhere.
- **8.** `settings.json` holds an absolute path and must stay uncommitted.
- **9.** "0 out of range" depends on a tolerance of 1e-6 that the page does not state.
- **10.** `check_splits.py` sees only `.jpg`, `.jpeg`, `.png`.
- **11.** Source statements not verified by any auditor (data availability statement,
  section 4.6, release v1.2, upstream MIT licence, "at most 250 px", attribution
  identifiers).

Round 1:

- **6.** `prepare_data.py` stops when `--yaml` is on another drive than `--yolo-dir`.
- **8.** `data/split_check.txt` (839 bytes) and `data/raw/soccernet_v3_h250/inspection.txt`
  still exist under the ignored `data/` folder (seen again in this round).
- **9.** Image sizes come from a sample of 500; smallest train match has 1 image; the
  on-disk README holds an organisers' e-mail address and must stay uncommitted.
- **10.** Mixed line ends in some logs and in the lock file.

## Gaps and not checked

- **No git repository.** No commit can be named, "not committed" cannot be tested, and
  changes between rounds can only be shown by hashes.
- **No task sheet and no implementer handoff for T1.** `docs/agent-log/` holds the three
  audit reports only. The claims audited here came from the coordinator's brief.
- **Limits of the paper check.** The auditor did not open the paper or the live pages. The
  consent wording was compared with facts supplied to the auditor from a stored copy of the
  PDF of arXiv 2508.01802 v2 (retrieved 13 October 2026, checked twice on 28 December 2026).
  It was read through excerpts, not as one continuous block, so the join between the quoted
  pieces is not verified word for word. The one quotation in `DATA.md` lies inside a single
  piece, so this limit does not touch it. The live paper may differ from the stored copy.
- **The Hugging Face access conditions were read by nobody on record.** The auditor cannot
  verify the owner's statement, nor that the owner accepted the conditions.
- The gate sentence quoted in `DATA.md` (lines 63 to 64) was not checked word for word, as
  in round 2.
- The MD5 of `YOLO.zip` was not recomputed in this round (size only). Round 2 recomputed it.
- The mutation tests, the config load test, the reruns of `prepare_data.py`,
  `inspect_h250.py` and `mp4_info.py`, and the auditor's independent recomputation of the
  train statistics were not repeated. They carry over because their inputs are
  byte-identical.
- `settings.json` has no round 2 hash to compare with; unchanged by size and time only.
- Whether the decision preceded the downloads cannot be verified from files.
- Near-duplicate images across splits are still not measured; only exact bytes.
- Test labels and images were not opened, so box validity in test is unknown.

## What the auditor did and did not do

- System Python 3.12, standard library only. No GPU, no training, no installs, no downloads.
- Hashed every file under the project root outside `data/` and `.venv/`; hashed the bytes of
  all 19,786 images, the clip, its annotation file and the on-disk README; read file names
  and sizes. Nothing from the test split was decoded or parsed.
- Ran `scripts/check_splits.py` once, with `--log` pointed at a scratch folder under the
  system temp directory. No project log was overwritten: every file in the hash table has
  the same hash at the end as at the start.
- Rebuilt the round 2 `DATA.md` in memory from the current file and the round 2 quotation,
  to prove the extent of the change. Nothing was written to the project for this.
- The scratch folder was deleted at the end.
- Did not edit `T1-audit-1.md`, `T1-audit-2.md` or `DATA.md`. The only project file created
  or changed is this report.
