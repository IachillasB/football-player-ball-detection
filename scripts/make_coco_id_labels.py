"""Make a COCO-id copy of the labels of one split, for scoring a COCO-pretrained model (R0).

A COCO model has 80 classes (person 0, sports ball 32). The project labels are 0 ball,
1 player, so validating a COCO model against configs/h250.yaml would compare the wrong
classes. For the chosen split this script writes, under data/coco_ids/ (outside git):

    <split>/images/   hard links to the images of the split (copies if links fail)
    <split>/labels/   the labels with player (1) -> 0 and ball (0) -> 32

and it rewrites configs/coco_ids.yaml (in git): `val` and `test` entries relative to the
folder of that file, like configs/h250.yaml, and the 80 COCO names.

The change is mechanical: only the class id at the start of each label line is replaced.
Only the folder of the chosen split is read. Image files are linked, never opened. For
the test split nothing about the labels is printed except the number of files.
Standard library only.

Usage (from the project root):
    python scripts/make_coco_id_labels.py                # validation split
    python scripts/make_coco_id_labels.py --split test   # only for the final evaluation
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "soccernet_v3_h250" / "YOLO"
DST = ROOT / "data" / "coco_ids"
YAML_PATH = ROOT / "configs" / "coco_ids.yaml"
SPLITS = ("valid", "test")
REMAP = {"1": "0", "0": "32"}  # player -> person, ball -> sports ball
IMG_EXT = {".jpg", ".jpeg", ".png"}

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]
assert len(COCO_NAMES) == 80 and COCO_NAMES[0] == "person" and COCO_NAMES[32] == "sports ball"


def convert(src, dst, count_boxes):
    """Link the images of `src` into `dst` and write the remapped labels.

    Returns (images, new links, new copies, label files, boxes per new id or None).
    """
    img_dst, lab_dst = dst / "images", dst / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lab_dst.mkdir(parents=True, exist_ok=True)
    n_img = n_link = n_copy = n_lab = 0
    boxes = {"0": 0, "32": 0}
    for name in sorted(os.listdir(src / "images")):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMG_EXT:
            continue
        n_img += 1
        target = img_dst / name
        if not target.exists():
            try:
                os.link(src / "images" / name, target)
                n_link += 1
            except OSError:
                shutil.copy2(src / "images" / name, target)
                n_copy += 1
        src_label = src / "labels" / (stem + ".txt")
        if not src_label.exists():
            continue  # an image with no label file is a background image
        out = []
        with open(src_label, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] not in REMAP:
                    sys.exit("unexpected class id in " + src_label.name)
                parts[0] = REMAP[parts[0]]
                boxes[parts[0]] += 1
                out.append(" ".join(parts))
        with open(lab_dst / (stem + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(out) + ("\n" if out else ""))
        n_lab += 1
    return n_img, n_link, n_copy, n_lab, (boxes if count_boxes else None)


def write_yaml(path, data_dir):
    """Dataset config for the COCO-id copies; entries relative to the folder of the file."""
    rel = Path(os.path.relpath(data_dir, Path(path).parent)).as_posix()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# COCO-id copies of the SoccerNet_v3_H250 labels (player -> 0 person, ball -> 32\n")
        f.write("# sports ball), for scoring a COCO-pretrained model. Written by\n")
        f.write("# scripts/make_coco_id_labels.py. Do not edit by hand.\n")
        f.write("# No `path` key: entries are relative to the folder of this file.\n")
        f.write("# `train` points at the validation images because the loader needs the key;\n")
        f.write("# nothing is trained with this file.\n")
        f.write("# WARNING: the `test` entry is valid only after `make_coco_id_labels.py --split test`\n")
        f.write("# has been run (first step of the final evaluation). Until the folder\n")
        f.write("# data/coco_ids/test/images exists, Ultralytics resolves this entry to a wrong\n")
        f.write("# folder (it drops the leading ../ when the target is missing). Code that uses\n")
        f.write("# it must call require_split(\"test\") from make_coco_id_labels.py first.\n")
        f.write("train: %s/valid/images\n" % rel)
        f.write("val: %s/valid/images\n" % rel)
        f.write("test: %s/test/images\n" % rel)
        f.write("names:\n")
        for i, n in enumerate(COCO_NAMES):
            f.write("  %d: %s\n" % (i, n))


def require_split(split, data_dir=None):
    """Stop with a clear message unless the COCO-id copy of `split` exists.

    Call this before using configs/coco_ids.yaml: for a missing folder Ultralytics does
    not fail, it silently resolves the yaml entry to another path.
    """
    if split not in SPLITS:
        sys.exit("unknown split %r; expected one of %s" % (split, ", ".join(SPLITS)))
    folder = (DST if data_dir is None else Path(data_dir)) / split
    if not (folder / "images").is_dir() or not (folder / "labels").is_dir():
        sys.exit("data/coco_ids/%s is missing: run `python scripts/make_coco_id_labels.py "
                 "--split %s` first" % (split, split))
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=SPLITS, default="valid",
                    help="folder name of the split in the download (valid or test)")
    args = ap.parse_args()
    src = RAW / args.split
    if not (src / "images").is_dir() or not (src / "labels").is_dir():
        sys.exit("missing folder: data/raw/soccernet_v3_h250/YOLO/" + args.split)
    n_img, n_link, n_copy, n_lab, boxes = convert(src, DST / args.split,
                                                  count_boxes=args.split != "test")
    write_yaml(YAML_PATH, DST)
    print("%s images: %d (new links %d, new copies %d)" % (args.split, n_img, n_link, n_copy))
    print("label files written: %d" % n_lab)
    if boxes is not None:
        print("boxes: person (was player) %d, sports ball (was ball) %d"
              % (boxes["0"], boxes["32"]))
    print("yaml: configs/coco_ids.yaml")


if __name__ == "__main__":
    main()
