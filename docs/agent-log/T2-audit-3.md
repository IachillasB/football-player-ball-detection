# T2 audit, round 3 (the training commits after their rebase)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **accepted**. The nine commits are the accepted work, moved unchanged onto
public main, and are safe to publish. One addition is needed with the push: a table of
old and new commit hashes (point 3). It is a new file and changes none of the nine.

Range audited: `47b8f7d..3094343`, fetched from `T2-rebased.bundle` (SHA-256
d986b925...2350a2, as reported) into a clean clone, compared with the accepted
history ending at `a83f321` from `T2-training-2.bundle`. Role: auditor; nothing was
fixed here. The audits of rounds 1 and 2 were not repeated.

Limits kept: cloud only, no GPU, the training machine was not used, no real data, the
test split was not opened, nothing was pushed.

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Each rebased commit makes the same change as its original | pass | `git range-diff` of the eight originals against the first eight new commits: all eight marked equal. Messages and author dates equal. For every pair, the difference between the old and the new tree is exactly the difference between the old base `ddf5a58` and `47b8f7d` (same patch id), so every training file is byte-identical at every step |
| 1 | Nothing from public main is lost | pass | The range adds 59 files and modifies one, `.gitignore` (same change as in the original). No file that main changed since `ddf5a58` is touched |
| 1 | The ninth commit and the audit reports | pass | `3094343` adds only `docs/agent-log/T2-audit-2.md`, byte-identical to the delivered report. `T2-audit-1.md` also identical to its delivered file |
| 2 | Tests on the combined tree | pass | 196 passed, 1 skipped (pinned packages) |
| 2 | `configs/eval.json` against the recorded runs | pass | Loads through `evaluate.py`. R5 `runs/r5_1280` at 1280, R2 `runs/r2_960` at 960, R1 `runs/r1_baseline` at 640, R0 `weights/yolo26n.pt` at 640: equal to `imgsz` in `docs/runs/*/args.yaml` and `results.csv` (batch 4, 8, 16 there). The four weight hashes in its description equal those in `T2-handoff.md`, `T2-handoff-2.md` and `configs/runs/README.md`. R0's `ap_data`, `configs/coco_ids.yaml`, is now in the tree |
| 3 | Runs traceable to commits | **needs a table** | See below |
| 4 | Safe for a public repository | pass | All added lines of the nine commits (5,281) and the nine messages searched: no drive or home paths, user or personal names, e-mail addresses other than the noreply author lines, keys, or names of programs on the training machine. Links: Ultralytics release, NVIDIA documentation in error text, and the session link in the first message, which the owner chose to keep. The graphics card model appears in the logs; it is a fact of the project. No binary file |
| 5 | Step 4 of the test procedure | pass | See below |

## Point 3: old and new hashes

`results.csv`, the per-run `results_rows.csv` and `train_log.txt`, both hand-offs,
`configs/runs/README.md` and both audit reports name the commits as they were on the
training machine. None of those hashes will exist in the public repository, so a
reader cannot follow a run to its code. The recorded files should not be edited: they
are evidence, and the audit reports are fixed. A table is needed, in a new file
committed on top, for example `docs/runs/COMMITS.md`, linked from the README when it
is written. Verified content:

| Recorded (training machine) | Public commit | Runs recorded at it |
|---|---|---|
| `d060450` | `65d7d64` | R0 |
| `3d75914` | `ae54108` | none |
| `581380e` | `1efd159` | R1, R2, R3, R4 |
| `7ba59d2` | `ec8a587` | none |
| `ecac40a` | `3ffe4ca` | R5 |
| `8586d3d` | `323b074` | none |
| `14f92ad` | `e47cd84` | R1 seed repeat |
| `a83f321` | `aee1c60` | none |

The table may say: each public commit holds the same training files, byte for byte,
as the recorded one; they differ only in the files that public main already had
(evaluation, video, Docker). That sentence is what check 1 established. As the earlier
audit noted, the recorded commit is the one checked out when the row was written.

## Point 5: step 4, `scripts/make_coco_id_labels.py --split test`

Read in full and run on made-up files (three images, two label files, one with
Windows line endings) in a clone of `3094343`:

- It wrote only `data/coco_ids/test/labels/*.txt`, hard links under
  `data/coco_ids/test/images/`, and `configs/coco_ids.yaml`. Image names are equal and
  the links point at the same files; images are never opened.
- Labels: only the first field changes (1 to 0, 0 to 32); the other fields are kept as
  text. An unknown class id stops the script. For the test split it prints file counts
  only, no box counts.
- `configs/coco_ids.yaml` after the run has the same SHA-256 as the committed file and
  `git status` is empty, so the clean-tree check of `evaluate.py test` is not tripped.
- Windows, judged from the code: the file is written with `newline="\n"` and the paths
  with forward slashes, relative to the config folder, so the bytes do not depend on
  the system. `.gitattributes` has `* -text`, so git never converts line endings on
  checkout and the working copy is the same bytes. A rewrite with identical content
  changes only the file time, which `git status` does not report. It would differ only
  if the repository and its `data` folder were on different drives.
- Hard links need the same drive; otherwise the script copies. Either is fine.

One remark: because the script rewrites the yaml for any split, running it for the
validation split has already produced the `test` entry. The warning in the file and
the preflight of `evaluate.py` (round 6 of the T4 audit) cover that.

## Not checked, and why

- Anything on Windows or on a GPU; step 4 on the real data.
- The training results themselves (rounds 1 and 2).
- Whether the table, once written, is correct in the commit: a one-file check.
