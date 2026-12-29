# T4 audit, round 5 (scale reasoning, R1 in the test session)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **accepted** (`3f32df5` and `e579518`: the evaluation configs and the clip
scale). No evaluation exists yet, so no number is accepted by this.

Commit audited: `e579518` on top of `3f32df5`, fetched from the bundle into a clean
clone. Role: auditor; nothing was fixed here. `docs/agent-log/T4-audit-4.md` in the
commit is byte-identical to the report delivered in round 4.

Limits kept: cloud only, the training machine was not used, no real data, the test
split was not opened, nothing was pushed.

## Checks

| Check | Result | Evidence |
|---|---|---|
| The wrong sentence of round 4 is corrected | pass | `configs/clip_117093.json` now says 16 images per validation batch of about 960x544, 8.4 megapixels, one error in R2 with unknown cause, a second known from the session record only, and that memory at 4864x992 and 6464x1280 is not measured. 16 x 960 x 544 = 8.36 megapixels. The reported "batch 128 of 171" fits a batch of 16: 2,726 validation images give 171 batches |
| The reason for 1.5 times now rests on what is known | pass | Main reason: 6464x1280 is 8.27 megapixels against 4.83, 1.71 times the work per frame, for a ball already above the 10th percentile of the training sizes at 1.5 times. Memory is given as a weaker reason and called unmeasured. The value 4864 and the fallback are unchanged from round 4 |
| The rule for the scale from the labels | pass | Fixed before labels or detections exist; it uses the labelled box side only. Worked through: up to 7.3 px gives 1.5, above that up to 8.8 px gives 1.25, above that 1 |
| R1 in the test session | pass | `load_eval_config` accepts three models: R2 at 960, R1 and R0 at 640, batch 8. The description says R1 and R0 are for comparison, what each pair compares (R1 against R2 is named as 960 px with batch 8 against 640 px with batch 16, not as image size alone), and that the chosen model stays R2 whatever the test shows |
| Image size really used is in the clip result | pass | The one code change. End-to-end run on the synthetic clip of round 2: header reads "Detector image size 3232 on the analysed region [352, 96, 3232, 640]", result holds the size from the raw run and the one in the config. Broken on purpose (size taken from the config instead): 1 test failed; undone |
| Tests | pass | 146 passed, 1 skipped, system Python and pinned packages |
| Nothing else changed | pass | `infer.py`, `metrics.py`, `postprocess.py`, the tool and the scripts are identical to round 3 |
| Safe to publish, `3f32df5` and `e579518` | pass | Diffs and messages scanned for drive and home paths, names, e-mail addresses, keys and links: only the noreply author lines and the session link the owner chose to keep. Eight text files in the two commits. Weights paths are relative, hashes shortened. One author and committer identity, the GitHub noreply one |

## Problems

None.

## Notes for the runs (not required of this commit)

- The scale now depends on the box size the labeller sets. The tool starts at 8 px,
  and 8 px gives scale 1.25 under the rule, not 1.5. The owner should set the square
  with care so that it just holds the ball, as the guide says; a size left at the
  default decides the scale by accident.
- If both the label rule and a memory error ask for a smaller scale, the smaller one
  applies. The config implies this but does not say it in one sentence.
- "Nothing is chosen from the test result" is a statement; no code can enforce it. The
  README must report R2 as the model whatever the test shows, and the clip must be
  run with R2.
- Still to come from the training work: `configs/coco_ids.yaml` with a test entry.
  Until then `val` and `test` do not start for R0.
- Before the clip run: the blank-image memory check on the card, as the hand-off says.

## Not checked, and why

- What the training logs say about the out-of-memory errors, the 3.1 GB peak, and the
  paths and hashes of the R1 and R2 weights: the training commit is on the training
  machine only. The corrected text reports them as told by the training work and
  marks what cannot be checked; the training audit should confirm them from the logs.
- Memory and speed at 4864x992 on the 8 GB card.
- Everything listed as not checked in rounds 1 to 4.
