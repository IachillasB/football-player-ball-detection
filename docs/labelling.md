# Labelling the clip by hand

The plan asks for before and after numbers of the filters on 100 to 200 consecutive
hand-labelled frames from a match used in neither training nor tuning. This page is how
those labels are made. The footage stays on the computer that holds it: the tool is one
HTML file that runs from the disk without network access.

## What exists and what is missing

SoccerTrack v2 clip 117093 comes with a box for each of the 22 players in every frame.
It has no ball and no referees. The detector's `player` class includes referees, so a
detected referee would count as a false positive unless referees are labelled too.

| Label | Source |
|---|---|
| 22 players | supplied with the dataset, used as they are |
| ball: visible with a box, hidden, or out of the picture | by hand, every frame |
| referees | by hand on keyframes, straight line between keyframes, every frame checked |
| other people (staff, ball boys) | hand-drawn ignore regions: boxes there count neither way |

No model output is shown or used at any point, neither of the model under test nor of
any other. The label file records this in its `method` block.

## Which frames

Frames 3000 to 3149 (150 frames, 6 seconds, the middle of the 5,976-frame clip). The
stretch was fixed before anyone looked at it, so that it is not picked to suit the
model. If play is stopped for the whole stretch (the ball is not in play in any frame),
use 3250 to 3399, then 3500 to 3649, and write the reason in the hand-off.

Only the region of interest is shown and labelled: x 352 to 3584, y 96 to 736, the
rectangle that the detector is given (see `configs/clip_117093.json`). A ball above or
below it is marked "out".

## Steps

1. Write the frames (CPU only, about a minute; `data/` is ignored by git):

       python scripts/extract_clip_frames.py data/raw/soccertrack_v2/117093.mp4 --players data/raw/soccertrack_v2/117093.txt --start 3000 --count 150 --roi 352,96,3232,640 --out data/clip_117093/frames_3000

2. Open `tools/label_clip.html` in Chrome or Edge (double click). Press
   "Open frames folder" and choose `data/clip_117093/frames_3000`. The browser asks
   "Upload 152 files to this site?". Say yes: the page is a file on the disk and has
   no network access, so nothing leaves the computer.

3. Ball, one pass. Click the centre of the ball; the next frame opens by itself and the
   view follows the ball. `H` if the ball is hidden behind a player, `O` if it is out of
   the picture. Set the box size once with the minus and plus buttons in the toolbar
   (or the `-` and `+` keys) so that the red square just holds the ball. The size
   matters: it is the tolerance of the headline ball rule. The red square shows only
   on a frame that has a ball label, so: click the ball on the first frame, press the
   left arrow to come back to it, press minus or plus until the square just holds the
   ball, then go on. The whole region is shown
   first; zoom in on the ball with the wheel, move with the right mouse button.
   - Visible means you can see at least part of the ball in THIS frame. Do not click
     where the ball must be because of the frames around it: that is "hidden".
   - A blurred streak counts as visible; click its middle.

4. Referees, second pass. Light blue boxes are the supplied players. Everyone on the pitch
   without a light blue box is a referee (or staff). Press `1`, drag a box around the first
   referee on the first frame, go on 10 frames (`Shift` + right arrow), drag again, and
   so on up to the last frame. The frames between are filled in a straight line and
   drawn dashed. Step through once and redraw wherever the dashed box has left the
   person. Repeat with `2`, `3` for the assistant referees if they are in the picture.

5. Ignore regions. Press `I` and drag a region over people who are neither players nor
   referees, such as the benches. One region covers all frames.

6. Tick "I looked at every frame and every referee has a box" and press
   "Save labels file". Move the downloaded `clip_117093_labels.json` to `data_manifest/`.

The work is saved in the browser after every click, and a saved file can be loaded
again with "Continue from a saved file".

Expected time for 150 frames: 5 to 10 minutes for the ball, 10 to 15 for the referees,
a few minutes for the check: about 25 to 30 minutes. This is an estimate; nobody has
labelled the real clip with the tool yet.

## How the labels are used

`evaluate.py clip` reads the label file, the supplied player boxes and the raw
detections of one `infer.py` run that covers the labelled frames plus 25 frames on
either side (so that a ball track is not cut short at the edge of the stretch):

    python scripts/run_limited.py --limit-s 600 -- python scripts/blank_pass_memory.py --weights WEIGHTS --width 3232 --height 640 --imgsz 6464 --budget-mb 5632 --out docs/clip-memory/imgsz_6464.json
    python scripts/run_limited.py --limit-s 1800 -- python infer.py data/raw/soccertrack_v2/117093.mp4 --weights WEIGHTS --config configs/clip_117093.json --start-frame 2975 --max-frames 200 --out runs/clip_117093
    python evaluate.py clip --raw runs/clip_117093 --config configs/clip_117093.json --labels data_manifest/clip_117093_labels.json --players data/raw/soccertrack_v2/117093.txt --out docs/clip-run

The first command measures whether the image size fits on the GPU; it reads no video
and keeps no detection. The image size of the clip config is used only if the measured
peak is within the budget; otherwise the next smaller size named in the config is
measured and the config is changed and committed before `infer.py` runs. An
out-of-memory error by itself does not change the size (the reasons are in
`configs/clip_117093.json`). `run_limited.py` stops a command that does not end;
`infer.py` may then simply be run again, it reads nothing that can be used up. Every
attempt is noted in the hand-off. The median side of the labelled ball box decides the
scale by the rule in the config, before any detection exists.

Counting rules, fixed before the run:

- The headline rule for the ball is "centre within one ball size": the centre of the
  predicted box is at most one labelled box side from the labelled centre. The label
  is one click and a square of fixed size, so box overlap would mostly measure the
  click. IoU 0.5 and IoU 0.3 are reported next to it.
- A box in a frame where the ball is hidden or out is a false positive. That includes
  an interpolated box that sits where the hidden ball probably is.
- "Out" covers two cases: the ball is out of the picture, or it is outside the region
  that the detector is given, for example a high ball above the players. Neither is in
  the recall. The result counts separately the frames that were labelled visible but
  lie outside the region; a ball that the labeller marked out because the tool does not
  show that part of the frame cannot be told apart from one that left the picture.
- The clip config must carry the thresholds that `evaluate.py val` chose for the model
  whose weights made the raw detections. `evaluate.py clip` compares the hash of the
  weights and the thresholds with `configs/eval_thresholds.json` and stops otherwise.
- A player or referee who is less than half inside the region becomes an ignore region.
- The filters see all 200 frames; only the 150 labelled ones are counted.

## Limits

- One labeller, one pass, no second opinion. Click error on a ball of about 6 px is
  1 to 2 px.
- 150 frames from one match and one camera show how the filters behave. They do not
  show how well they work in general.
- The clip is from a fixed panoramic camera, the training data from broadcast cameras.
