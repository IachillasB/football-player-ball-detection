"""Make a COCO-id copy of the VALIDATION labels, for scoring a COCO-pretrained model (R0).

A COCO model has 80 classes (person 0, sports ball 32). The project labels are 0 ball,
1 player, so validating a COCO model against configs/h250.yaml would compare the wrong
classes. This script writes, under data/coco_ids/ (outside git):

    valid/images/   hard links to the validation images (copies if links fail)
    valid/labels/   the validation labels with player (1) -> 0 and ball (0) -> 32
    coco_ids.yaml   dataset config with the 80 COCO names

Only the validation folder is read. The train and test folders are not opened.
Standard library only.

Usage (from the project root):
    python scripts/make_coco_id_labels.py
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "soccernet_v3_h250" / "YOLO" / "valid"
DST = ROOT / "data" / "coco_ids"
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


def main():
    if not (SRC / "images").is_dir() or not (SRC / "labels").is_dir():
        sys.exit("missing validation folder: data/raw/soccernet_v3_h250/YOLO/valid")
    img_dst, lab_dst = DST / "valid" / "images", DST / "valid" / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lab_dst.mkdir(parents=True, exist_ok=True)

    n_img = n_link = n_copy = n_lab = 0
    boxes = {"0": 0, "32": 0}
    for name in sorted(os.listdir(SRC / "images")):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMG_EXT:
            continue
        n_img += 1
        target = img_dst / name
        if not target.exists():
            try:
                os.link(SRC / "images" / name, target)
                n_link += 1
            except OSError:
                shutil.copy2(SRC / "images" / name, target)
                n_copy += 1
        src_label = SRC / "labels" / (stem + ".txt")
        if not src_label.exists():
            continue  # an image with no label file is a background image
        out = []
        with open(src_label, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] not in REMAP:
                    sys.exit("unexpected class %r in %s" % (parts[0], src_label.name))
                parts[0] = REMAP[parts[0]]
                boxes[parts[0]] += 1
                out.append(" ".join(parts))
        with open(lab_dst / (stem + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(out) + ("\n" if out else ""))
        n_lab += 1

    with open(DST / "coco_ids.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write("# Written by scripts/make_coco_id_labels.py. Validation images only, COCO ids.\n")
        f.write("# `train` points at the same validation images because the loader needs the\n")
        f.write("# key; nothing is trained with this file.\n")
        f.write("train: valid/images\nval: valid/images\nnames:\n")
        for i, n in enumerate(COCO_NAMES):
            f.write("  %d: %s\n" % (i, n))

    print("validation images: %d (new links %d, new copies %d)" % (n_img, n_link, n_copy))
    print("label files written: %d" % n_lab)
    print("boxes: person (was player) %d, sports ball (was ball) %d" % (boxes["0"], boxes["32"]))
    print("yaml: data/coco_ids/coco_ids.yaml")


if __name__ == "__main__":
    main()
