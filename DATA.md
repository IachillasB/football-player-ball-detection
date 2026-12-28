# Data

Every number on this page comes from a file in `data_manifest/`:

| File | Written by | Holds |
|---|---|---|
| `data_manifest/h250_inspection.txt` | `scripts/inspect_h250.py` | Train box counts, ball sizes, image sizes |
| `data_manifest/prepare_data.txt` | `scripts/prepare_data.py` | Images and matches per split |
| `data_manifest/split_check.txt` | `scripts/check_splits.py` | Leakage checks |
| `data_manifest/clip_117093_info.txt` | `scripts/mp4_info.py` | Clip and annotation facts |
| `data_manifest/download_check.txt` | size and `certutil` MD5 of the zip | Zip size and checksum |

Where a number was not measured, the page says so.

## Sources

**(a) SoccerNet_v3_H250**, used for training, validation and test.

- Authors: Moutselos and Maglogiannis
- Zenodo record 7808511, https://doi.org/10.5281/zenodo.7808511
- File: `YOLO.zip`, 2,544,758,991 bytes, MD5 `cdc2401a3275615da894a1b8edfec119`
  (checked after download, see `data_manifest/download_check.txt`)
- A subset of SoccerNet-v3: frames where the tallest person box is at most 250 px.
  Converted to YOLO format by its authors.

**(b) SoccerTrack v2**, used for one hand-labelled evaluation clip.

- https://huggingface.co/datasets/atomscott/soccertrack-v2, release v1.2
- Files: `mot/clips/117093.mp4` with `mot/117093.txt` (match 117093, labelled M2 in
  the paper; the dataset card maps 117093 to M2)
- Paper: "SoccerTrack v2: A Full-Pitch Panoramic Video Dataset for Game State
  Reconstruction and Ball Action Spotting", arXiv 2508.01802. Version read: v2
  (5 October 2026), which describes release v1.2.
- The `mot/` folder is the curated bounding-box subset used for the SoccerTrack
  Challenge at MMSports 2025: per-match ground-truth files and paired 4-minute clips
  (source: dataset card). The copy of `mot/README.md` on disk says the files were
  first distributed from the challenge organisers' public drive.
- Match 117093 (M2) is in that dataset's own validation split. The benchmark split
  is test M7 + M9, validation M2 + M10, train the other six (source: dataset card;
  the paper says the same in section 4.6). The challenge itself distributed 117093
  under "Training Dataset" (source: `mot/README.md` on disk). Nothing in this repo
  is trained on SoccerTrack v2, so this does not affect leakage here.

## Licence

Read on 28 December 2026.

- **(a)** The Zenodo record states CC BY 4.0. The upstream SoccerNet-v3 code
  repository is MIT and its paper says the dataset will be freely downloadable; neither states the rights of
  the broadcasters.
- **(b)** The Hugging Face page states CC BY 4.0 for the data, and the paper's data
  availability statement says the same.
- **(a), consent:** no consent is stated on the Zenodo record.
- **(b), consent:** the paper (arXiv 2508.01802 v2, section 4.11 "Ethics and
  consent") states that the recordings "were carried out under informed written
  consent agreements" approved by a university ethics committee, covering public
  release and redistribution of the recordings. It does not state who signed. The
  same section says the release is
  pseudonymised (names replaced by jersey numbers) and that individuals may remain
  identifiable to people who know the teams. No approval number is given. The
  dataset card states the pseudonymisation and says nothing about consent.
- **(b), access conditions:** the dataset is gated. Read without login, the page
  says: "You need to agree to share your Hugging Face information to access this
  dataset", and that the conditions must be accepted to access the files. The page
  shows the conditions only after login; wording of the conditions not recorded.
- **(b), owner's statement, 28 December 2026:** the project owner, who accepted the
  access conditions on the Hugging Face page, states that they do not restrict
  sharing frames. The text of the conditions was not read for this document and is
  not recorded here.

The licence and consent statements were read from the source pages and papers on
that date; they are not measurements.

## Decision

On 28 December 2026 the project owner approved both sources and their licences for
download. Agreed conditions: metrics only from SoccerNet_v3_H250, no frames; frames
may be shown only from the SoccerTrack v2 clip, with attribution.

## What is published from each

- **(a)** H250 frames are stills from professional TV broadcasts. The uploaders'
  licence may not cover the broadcasters' rights, and no consent is stated. This repo publishes metrics and charts from H250 and no frames, and
  commits no images or labels.
- **(b)** Frames from the SoccerTrack v2 clip may be shown with attribution
  (CC BY 4.0).
- Neither dataset nor the video is committed.
- Trained weights are not committed unless the owner decides otherwise.

## Attribution

- **SoccerNet_v3_H250:** Moutselos and Maglogiannis, IISA 2023,
  doi 10.1109/IISA59645.2023.10345947. Dataset: doi 10.5281/zenodo.7808511,
  CC BY 4.0.
- **SoccerTrack v2:** arXiv 2508.01802. Dataset:
  https://huggingface.co/datasets/atomscott/soccertrack-v2, CC BY 4.0.

## Class mapping

| Id | Name |
|---|---|
| 0 | ball |
| 1 | player |

Upstream merged all seven SoccerNet human classes into one, so "player" includes
goalkeepers and referees, and they cannot be separated.

The class names are not stated in the zip. They come from the Zenodo description
and were confirmed by counts: no train image has more than 2 class-0 boxes.

## Conversion and sampling

- Labels are used as downloaded and are not rewritten.
- The zip ships `labels.cache` pickle files for train and valid. They were deleted
  and are rebuilt locally by the training tool.
- No frame subsampling was done for this repo.
- Frames with no ball are kept.

## Split

The split is the upstream SoccerNet-v3 split, as shipped in the zip (the folder
`valid` is called `val` here). It is a split by match.

| Split | Matches | Images | Player boxes | Ball boxes |
|---|---|---|---|---|
| train | 290 | 14,368 | 199,350 | 11,189 |
| val | 55 | 2,726 | not counted | not counted |
| test | 54 | 2,692 | not counted | not counted |

Test images and labels are not opened before the final evaluation.

Checks, from `data_manifest/split_check.txt`:

- Match ids in more than one split: 0
- Identical file names in more than one split: 0
- Identical image bytes (sha256) in more than one split: 0, over all 19,786 images
- Identical image bytes inside one split: 11 groups (10 in train, 1 in val)

**How the match id is derived.** File names follow
`<league>_<season>_<date-time><Home><score><Away>_<n>.jpg`, with an optional second
number (`_<n>_<m>.jpg`). The match id is the file name without its extension and
without the trailing `_<n>` or `_<n>_<m>`: group 1 of the regex
`^(.*?)_\d+(?:_\d+)?$`. All 19,786 names match the rule. The result is in
`data_manifest/manifest.csv` (columns `image`, `match_id`, `split`).

**What the split does not separate.** The same leagues and seasons occur in all
three splits (six competitions, 2014-15 to 2016-17), so the same teams and stadiums
appear across splits. No match does.

## Ball size

Train split, all 11,189 ball boxes, width in pixels.

| Image scale | 10th percentile | Median | 90th percentile |
|---|---|---|---|
| Source | 10.28 | 16.67 | 31.53 |
| 640 on the longer side | 4.78 | 7.33 | 13.90 |
| 960 on the longer side | 7.16 | 10.99 | 20.85 |

At 640 the median ball is about 7 px wide, under the 8 px stride of the finest
detection grid.

## Hand-labelled clip

Match 117093 is not in H250 at all. The numbers below are from
`data_manifest/clip_117093_info.txt`.

- 4096x1080, 25 fps, 5,976 frames, panoramic fixed camera (per the dataset
  description)
- 22 player boxes per frame are provided (131,472 rows, frames 0 to 5975)
- No ball labels and no referee labels are provided
- The ball, and the referees (to match the training class), will be labelled by hand
  on 100 to 200 frames

This view differs a lot from broadcast footage, so results on it measure transfer
and are expected to be lower.

## Known problems

- **Mixed image sizes.** In a random sample of 500 train images: 1280x720: 330,
  1920x1080: 161, 854x480: 8, 704x576: 1.
- **Replay views.** The `_<n>_<m>` files are assumed to be replay views of the same
  action (from the SoccerNet-v3 description, not checked on the images). They sit in
  the same match, and so in the same split.
- **Class imbalance.** About 18 player boxes per ball box in train
  (199,350 to 11,189).
- **Frames with no ball.** 22.2% of train images have no ball (3,187 of 14,368).
- **Duplicate check is exact-bytes only.** Near-duplicates (re-encoded or
  consecutive frames) are not measured.
- **Box validity.** In train, 0 boxes have zero area and 0 have a coordinate or edge
  outside 0..1. Val and test: not measured.

## How to reproduce

Run from the project root. Python 3 standard library only.

1. Download and verify H250 (Windows commands shown):

   ```
   curl.exe -L -C - -o data/raw/soccernet_v3_h250/YOLO.zip https://zenodo.org/api/records/7808511/files/YOLO.zip/content
   certutil -hashfile data/raw/soccernet_v3_h250/YOLO.zip MD5
   ```

   The MD5 must be `cdc2401a3275615da894a1b8edfec119`.

2. Extract, then delete the shipped pickle caches:

   ```
   tar -xf data/raw/soccernet_v3_h250/YOLO.zip -C data/raw/soccernet_v3_h250
   del data\raw\soccernet_v3_h250\YOLO\train\labels.cache
   del data\raw\soccernet_v3_h250\YOLO\valid\labels.cache
   ```

3. Get the clip. Sign in to Hugging Face, accept the terms on the dataset page, and
   save `mot/clips/117093.mp4`, `mot/117093.txt` and `mot/README.md` to
   `data/raw/soccertrack_v2/`.

4. Build the manifest and dataset config, then check the split:

   ```
   python scripts/prepare_data.py
   python scripts/check_splits.py
   ```

   `prepare_data.py` writes `data_manifest/manifest.csv`, `configs/h250.yaml` and
   `data_manifest/prepare_data.txt`. `check_splits.py` writes
   `data_manifest/split_check.txt` and exits non-zero if a match or an identical
   image is in two splits, if the manifest and the folders on disk disagree, if an
   image or label file has no pair, or if a split is empty.

5. Train split statistics (does not open test images or labels) and clip facts:

   ```
   python scripts/inspect_h250.py
   python scripts/mp4_info.py
   ```

   These write `data_manifest/h250_inspection.txt` and
   `data_manifest/clip_117093_info.txt`.
