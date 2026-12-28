"""Build the split manifest and the Ultralytics dataset config for SoccerNet_v3_H250.

Usage (from the project root):
    python scripts/prepare_data.py
    python scripts/prepare_data.py --yolo-dir data/raw/soccernet_v3_h250/YOLO \
        --manifest data_manifest/manifest.csv --yaml configs/h250.yaml \
        --log data_manifest/prepare_data.txt

Only file names are read. No image or label is opened and no label is rewritten.
Standard library only.
"""
import argparse
import csv
import os
import re
import sys
from collections import OrderedDict

# folder name in the download -> split name used in this project
SPLIT_DIRS = OrderedDict([("train", "train"), ("valid", "val"), ("test", "test")])
IMG_EXT = {".jpg", ".jpeg", ".png"}
# <league>_<season>_<date-time><Home><score><Away>_<n>[_<m>]  ->  everything before _<n>
MATCH_RE = re.compile(r"^(.*?)_\d+(?:_\d+)?$")
NAMES = {0: "ball", 1: "player"}


def posix_rel(path, start):
    return os.path.relpath(path, start).replace(os.sep, "/")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--yolo-dir", default="data/raw/soccernet_v3_h250/YOLO")
    ap.add_argument("--manifest", default="data_manifest/manifest.csv")
    ap.add_argument("--yaml", default="configs/h250.yaml")
    ap.add_argument("--log", default="data_manifest/prepare_data.txt",
                    help="copy of the printed summary")
    args = ap.parse_args()

    rows = []
    bad = []
    for folder, split in SPLIT_DIRS.items():
        img_dir = os.path.join(args.yolo_dir, folder, "images")
        if not os.path.isdir(img_dir):
            sys.exit("missing folder: " + posix_rel(img_dir, "."))
        for name in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in IMG_EXT:
                continue
            m = MATCH_RE.match(stem)
            if not m:
                bad.append(folder + "/images/" + name)
                continue
            rows.append((folder + "/images/" + name, m.group(1), split))
    if bad:
        for b in bad[:20]:
            print("name does not match the match-id rule:", b, file=sys.stderr)
        sys.exit("%d file names do not match the match-id rule; manifest not written" % len(bad))

    os.makedirs(os.path.dirname(args.manifest) or ".", exist_ok=True)
    with open(args.manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image", "match_id", "split"])
        w.writerows(rows)

    # Ultralytics resolves train/val/test against the folder of the yaml when no
    # `path` key is given, so the entries are written relative to the yaml folder.
    yaml_dir = os.path.dirname(args.yaml) or "."
    os.makedirs(yaml_dir, exist_ok=True)
    rel = posix_rel(args.yolo_dir, yaml_dir)
    with open(args.yaml, "w", newline="\n", encoding="utf-8") as f:
        f.write("# SoccerNet_v3_H250 (Zenodo record 7808511), labels used as downloaded.\n")
        f.write("# Written by scripts/prepare_data.py. Do not edit by hand.\n")
        f.write("# No `path` key: entries are relative to the folder of this file.\n")
        f.write("# Checked with ultralytics 8.4.265 (check_det_dataset): resolves when given as an\n")
        f.write("# absolute path, or as configs/h250.yaml with the project root as working directory.\n")
        f.write("train: %s/train/images\n" % rel)
        f.write("val: %s/valid/images\n" % rel)
        f.write("test: %s/test/images\n" % rel)
        f.write("names:\n")
        for k, v in NAMES.items():
            f.write("  %d: %s\n" % (k, v))

    lines = []

    def say(text):
        print(text)
        lines.append(text)

    say("manifest: %s rows: %d" % (args.manifest.replace(os.sep, "/"), len(rows)))
    say("yaml: %s" % args.yaml.replace(os.sep, "/"))
    for split in SPLIT_DIRS.values():
        imgs = [r for r in rows if r[2] == split]
        say("%-5s images %6d  distinct matches %4d" % (split, len(imgs), len({r[1] for r in imgs})))
    say("total images %d  distinct matches %d" % (len(rows), len({r[1] for r in rows})))
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    with open(args.log, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
