# Redactions in these records

On 29 December 2026 the hand-offs, audit reports and logs in this folder, and a few
other files, were edited after delivery. It is stated here so that nobody mistakes the
edited text for the original. Every record that was edited says so in its second line.

**What was removed:** details of the training machine and its surroundings that no
result depends on. The records are public and the machine is a private one.

**What was not touched:** every measured result, every threshold, every count, every
hash of weights and data, the figures of this project's own processes (for example the
peak memory PyTorch reserved), the graphics card model and its size, the software
versions, and every verdict and finding of the audits. All times in the records are
UTC.

**How to recognise an edit:** where a sentence or a table entry was dropped, the text
usually says `[removed: a detail of the training machine]`. Short phrases were also
removed or replaced by neutral ones ("the training machine") without a mark, and four
tables lost a column or a row; the remaining cells are unchanged.

**Effect on the conclusions:** none of the conclusions rests on what was removed. The
account of the unexplained CUDA out-of-memory errors gives this project's own memory
figures and says that the card was far from full; the memory budget for the clip
(5,632 MB) is unchanged and is still decided by measurement of this project's own
process.

One script changed with the records: `scripts/blank_pass_memory.py` writes this
process's own figures only, and two other fields were removed from
`docs/clip-memory/imgsz_6464.json`. The measured peak and the verdict in that file are
as recorded.

**The history was rebuilt as well.** A new commit alone would have left the removed
text readable in earlier commits, so every commit was written again with the same
edits applied to each version of each file. Author, time, order and message of every
commit are kept, except that a link at the end of each message is gone, and all commit
hashes are new. Wherever a record names a commit of this repository, it now names the
new hash of the same commit; hashes recorded on the training machine (the left column
of `docs/runs/COMMITS.md`, `results.csv` and the run evidence) are unchanged. Some
commit messages and reports say that a report was added "unchanged", or mention the
link; that was true when written and is now subject to this note. Signatures that
earlier commits carried are not on the rebuilt ones.

File hashes and byte counts that audit reports give for files in this repository were
taken before these edits. For a file that was edited they describe the earlier text.
