# T3 audit, round 2 (follow-up commit)

_Edited after delivery, see `REDACTIONS.md`._

Verdict: **accepted.**

Commit audited: `33dd536439e8ed27c027061e22b8f5c6ed4267ff` (parent `34e3472`, which is
the tip of the public `main`), fetched from the git bundle handed over by the
implementer. Nothing was changed, fixed or pushed by the auditor.

Role: auditor, the same one as in round 1, with no part in building either commit.
Read: `docs/agent-log/T3-handoff-2.md`, the full diff against `34e3472`, and the
coordinator's request (verify the handoff's claims, look closely at the workflow's
permissions, repeat the safety check). Not read: the implementer's conversation.

Environment: as in round 1. Linux, CPU only; pytest 8.3.4 alone on Python 3.13, and
Python 3.12.3 with torch 2.16.0, ultralytics 8.4.265 and numpy 2.6.0.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Tests pass as in CI (pytest only) | pass | 49 passed, 1 skipped, as the handoff says |
| Tests pass with the full environment | pass | 50 passed |
| Byte-compile, with the files CI now names | pass | `python -m compileall -q scripts tests infer.py postprocess.py conftest.py` |
| M14 (`max_gap_s` not converted with the frame rate) is caught | pass | 1 test fails: `test_settings_in_seconds_follow_the_frame_rate` |
| M19 (interpolation overwrites another track's frame) is caught | pass | 1 test fails: `test_interpolation_never_overwrites_frames_of_a_stronger_track` |
| M20 (one track takes two candidates in a frame) is caught | pass | 1 test fails: `test_two_boxes_on_one_object_in_a_frame_count_as_one_hit` |
| M24 (gap-end ownership check removed) is caught | pass | 1 test fails: `test_no_interpolation_towards_a_gap_end_lost_to_a_stronger_track` |
| Handoff claim "each fails exactly 1 test" | pass | Reproduced for all four |
| The 20 breaks caught in round 1 are still caught | pass | All 24 breaks of round 1 were repeated: 24 of 24 fail at least one test |
| `interpolate` without `track_filter` is a configuration error | pass | `postprocess.merged_config` raises; `infer.check_config` rejects it too; removing the check fails `test_bad_settings_are_rejected` (M25). Both shipped configs still load. `track_filter: false` with `interpolate: false` loads |
| No filter logic changed | pass | The diff of `postprocess.py` is the docstring and the one configuration check |
| Audit report added unchanged | pass | `docs/agent-log/T3-audit-1.md` in the commit is byte-identical to the auditor's copy (`cmp`) |
| CI fetches the whole history | pass by simulation | See "Workflow" |
| Handoff claim "CI passed on `34e3472`" | pass | GitHub check run "checks" on that commit: completed, success |
| README no stronger than the evidence | pass, one point to confirm | Two sentences changed. "CI runs the tests on every push, over the whole commit history" becomes true with this workflow; it has not run on GitHub yet |
| Safety of the commit before it becomes public | pass | See "Safety check" |

## Workflow

The changed file, in full, was read. What it grants and what it runs:

| Point | Finding |
|---|---|
| Token permissions | `permissions: contents: read` at the top level, unchanged. This is the minimum for a checkout. No job asks for more. No write scope, no `id-token`, no `pull-requests` scope |
| Triggers | `push` and `pull_request`, unchanged. Not `pull_request_target`, so a pull request from a fork runs with a read-only token and without repository secrets |
| Secrets | The workflow refers to none |
| The new `ref` expression | `github.event.pull_request.head.sha \|\| github.sha`. Both values are commit hashes set by GitHub, and the expression is used as an input of the checkout action, not inside a shell command, so it gives no way to inject a command |
| Running a pull request's own code | The tests of the pull request's newest commit are run. That was already so before the change, because the merge commit contains the same code. The exposure is unchanged: a read-only token and no secrets |
| Third-party actions | `actions/checkout@v4` and `actions/setup-python@v5`, both published by GitHub, unchanged |
| What is installed | `pytest==8.3.4`, pinned, unchanged |

The permissions are as tight as the job allows. Nothing in the change widens them.

Simulation of the effect of `fetch-depth: 0`, since the workflow cannot run before a
push: in a full clone checked out at the commit by hash (4 commits visible), the suite
gives 49 passed, 1 skipped. With a made-up older commit whose message holds an e-mail
address, followed by a clean newest commit, the full clone fails
`test_no_secrets_or_machine_details_in_commit_messages`, and a clone of depth 1 passes
all hygiene tests. So the whole history is what makes the test see the older commit.

## Problems and observations

None that fails a check. For the record:

1. **Low, new test gap (M26).** If the condition that one candidate joins only one
   track is removed (`not any(c is u for u in used)`), no test fails. No test has two
   live tracks within reach of the same candidate. The current code is correct here.
   This break was not in the round 1 list, so it is not a claim that was missed.
2. **Information: pull requests are tested at their newest commit, not merged with
   `main`.** A pull request that is behind `main` could pass CI and break after the
   merge. The push run on `main` after the merge would show it. For a repository with
   one contributor this is a fair price for testing real commits only.
3. **Information, optional hardening, both older than this commit:** the checkout
   action keeps the read-only token in the local git settings for the length of the
   job (`persist-credentials: false` would remove it), and the two actions are named by
   version tag, not by commit hash. With a read-only token and no secrets neither is a
   risk worth blocking for.
4. **Information:** once the whole history is checked on pull requests, a pull request
   from an outside contributor whose commits carry an ordinary e-mail address will fail
   the author test. That is the test doing its job, but the owner should know why such
   a run is red.

The open items of round 1 that this commit does not claim to fix remain as written
there: the loose distance gate on a wide frame (now also stated as a known limit in the
module docstring), the single box a losing track can leave (also stated there now), the
brightness-only cut test, the steady false positive, and the rounding of `max_gap_s`.

## Safety check before the commit becomes public

| Check | Result | Evidence |
|---|---|---|
| Files in the commit | pass | 2 added, 5 modified, all text: one workflow file, Markdown and Python. No binary, image, video, weights, archive or label file |
| Keys, tokens, passwords | pass | Auditor's own pattern search over every added line: no hit |
| IP and MAC addresses, host names | pass | None |
| Machine paths, user names | pass | None |
| Private names | pass | No private names. The handoff and the report name people by role |
| The audit report, now public | pass | Searched again as committed: no address, path, link or name. It was written for publication |
| Network use, environment variables | pass | No code path added that opens a connection or reads the environment |
| Third-party material | pass | None added |
| Commit message | pass | No path, address or name. Same two trailers as the commits already public |
| Commit metadata | pass | Author and committer use the same GitHub no-reply address as the public commits. Time zone +0000. SSH signature from the cloud environment, public key only |
| Repository's own hygiene tests on the full history (4 commits) | pass | Part of the passing suite |

Nothing in this commit exposes the training machine.

## Not checked, and why

- **The changed workflow on GitHub.** Nothing is pushed, so it has not run. The `ref`
  expression for pull requests, including from a fork, is untested until a pull request
  exists. Confirm that the first run after the push is green before T6 cites CI.
- **Whether the push of a workflow file will be allowed.** Changing files under
  `.github/workflows/` needs an extra permission on the pushing side. The handoff
  raises this. If the push is refused, the owner has to make the workflow change.
- **The repository's default workflow token setting.** The settings endpoint was not
  reachable from the audit environment. The workflow file sets its own permissions,
  which take precedence over the default.
- **Everything listed under "Not checked" in round 1** still holds: the match clip, a
  GPU, FP16, the fine-tuned model, Windows with the exact lock file, and whether any
  filter setting is good.
