"""Check the split manifest for leakage between train, val and test.

Usage (from the project root):
    python scripts/check_splits.py
    python scripts/check_splits.py --manifest data_manifest/manifest.csv \
        --yolo-dir data/raw/soccernet_v3_h250/YOLO

Exits non-zero if
  * a split is empty,
  * a match id is in more than one split,
  * the manifest and the folders on disk disagree: an image on disk is not in the
    manifest, a manifest image is not on disk, a row's split differs from its folder,
    a row is duplicated, a match id does not follow from the file name, or an image
    path is absolute or leaves the dataset folder,
  * an image has no label file or a label file has no image (file names only),
  * identical image bytes (sha256) are in more than one split.
Training reads the folders through configs/h250.yaml, so the folders are the reference.
Images are hashed as raw bytes and never decoded. Use --no-hash to skip hashing.
The printed output is also written to data_manifest/split_check.txt (--log).
Standard library only.
"""
import argparse
import builtins
import csv
import hashlib
import os
import re
import sys
from collections import defaultdict

SPLITS = ["train", "val", "test"]
FOLDERS = {"train": "train", "valid": "val", "test": "test"}  # folder on disk -> split
IMG_EXT = {".jpg", ".jpeg", ".png"}
MATCH_RE = re.compile(r"^(.*?)_\d+(?:_\d+)?$")  # same rule as prepare_data.py


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default="data_manifest/manifest.csv")
    ap.add_argument("--yolo-dir", default="data/raw/soccernet_v3_h250/YOLO")
    ap.add_argument("--no-hash", action="store_true")
    ap.add_argument("--log", default="data_manifest/split_check.txt",
                    help="copy of the printed output")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    log = open(args.log, "w", encoding="utf-8", newline="\n")

    def print(*a):
        text = " ".join(str(x) for x in a)
        builtins.print(text)
        log.write(text + "\n")
        log.flush()

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    errors = []

    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    unknown = sorted(set(by_split) - set(SPLITS))
    if unknown:
        errors.append("unknown split names: %s" % unknown)
    for s in SPLITS:
        matches = {r["match_id"] for r in by_split[s]}
        print("%-5s images %6d  distinct matches %4d" % (s, len(by_split[s]), len(matches)))
        if not by_split[s]:
            errors.append("split %s is empty" % s)

    match_splits = defaultdict(set)
    for r in rows:
        match_splits[r["match_id"]].add(r["split"])
    shared = sorted(m for m, s in match_splits.items() if len(s) > 1)
    print("match ids in more than one split:", len(shared))
    for m in shared:
        print("   ", m, sorted(match_splits[m]))
    if shared:
        errors.append("%d match ids are in more than one split" % len(shared))

    name_splits = defaultdict(set)
    for r in rows:
        name_splits[os.path.basename(r["image"])].add(r["split"])
    same_name = sorted(n for n, s in name_splits.items() if len(s) > 1)
    print("identical file names in more than one split:", len(same_name))
    if same_name:
        errors.append("%d file names are in more than one split" % len(same_name))

    # Manifest against the folders on disk (file names only, nothing is opened).
    seen = set()
    dup_rows = bad_path = bad_split = bad_match = 0
    for r in rows:
        img = r["image"]
        if img in seen:
            dup_rows += 1
        seen.add(img)
        parts = img.split("/")
        if (os.path.isabs(img) or "\\" in img or ":" in img or ".." in parts
                or len(parts) != 3 or parts[1] != "images" or parts[0] not in FOLDERS):
            bad_path += 1
            continue
        if FOLDERS[parts[0]] != r["split"]:
            bad_split += 1
        m = MATCH_RE.match(os.path.splitext(parts[2])[0])
        if not m or m.group(1) != r["match_id"]:
            bad_match += 1
    on_disk = set()
    unpaired_images = unpaired_labels = 0
    for folder in FOLDERS:
        img_dir = os.path.join(args.yolo_dir, folder, "images")
        lbl_dir = os.path.join(args.yolo_dir, folder, "labels")
        imgs = [f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in IMG_EXT]
        lbls = [f for f in os.listdir(lbl_dir) if f.endswith(".txt")]
        on_disk.update(folder + "/images/" + f for f in imgs)
        istems = {os.path.splitext(f)[0] for f in imgs}
        lstems = {os.path.splitext(f)[0] for f in lbls}
        unpaired_images += len(istems - lstems)
        unpaired_labels += len(lstems - istems)
    not_in_manifest = sorted(on_disk - seen)
    not_on_disk = sorted(seen - on_disk)
    print("images on disk:", len(on_disk), "manifest rows:", len(rows))
    print("on disk, not in manifest:", len(not_in_manifest))
    print("in manifest, not on disk:", len(not_on_disk))
    for x in (not_in_manifest + not_on_disk)[:10]:
        print("   ", x)
    print("duplicate manifest rows:", dup_rows)
    print("rows with an absolute or unexpected image path:", bad_path)
    print("rows whose split differs from the folder on disk:", bad_split)
    print("rows whose match_id does not follow from the file name:", bad_match)
    print("images without a label file:", unpaired_images, "label files without an image:", unpaired_labels)
    for count, text in ((len(not_in_manifest), "images on disk are not in the manifest"),
                        (len(not_on_disk), "manifest images are not on disk"),
                        (dup_rows, "manifest rows are duplicates"),
                        (bad_path, "rows have an absolute or unexpected image path"),
                        (bad_split, "rows have a split that differs from the folder on disk"),
                        (bad_match, "rows have a match_id that does not follow from the file name"),
                        (unpaired_images, "images have no label file"),
                        (unpaired_labels, "label files have no image")):
        if count:
            errors.append("%d %s" % (count, text))

    if args.no_hash:
        print("sha256 check: skipped (--no-hash)")
    else:
        hash_rows = defaultdict(list)
        missing = 0
        for r in rows:
            p = os.path.join(args.yolo_dir, *r["image"].split("/"))
            if not os.path.isfile(p):
                missing += 1
                continue
            hash_rows[sha256(p)].append(r)
        print("images hashed (sha256 of file bytes):", len(rows) - missing, "missing files:", missing)
        if missing:
            errors.append("%d images in the manifest are missing on disk" % missing)
        cross = [g for g in hash_rows.values() if len({r["split"] for r in g}) > 1]
        within = [g for g in hash_rows.values() if len(g) > 1 and len({r["split"] for r in g}) == 1]
        print("groups of identical bytes across splits:", len(cross))
        for g in cross[:20]:
            print("   ", [r["image"] for r in g])
        print("groups of identical bytes inside one split (not an error):", len(within),
              "by split:", {s: sum(1 for g in within if g[0]["split"] == s) for s in SPLITS})
        if cross:
            errors.append("%d groups of identical image bytes span more than one split" % len(cross))

    if errors:
        for e in errors:
            print("FAIL:", e)
        sys.exit(1)
    print("OK: manifest equals the folders on disk; no leakage found by match id, file name"
          " or exact image bytes")


if __name__ == "__main__":
    main()
