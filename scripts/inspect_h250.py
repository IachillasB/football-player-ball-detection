"""Inspect the SoccerNet v3 H250 YOLO export without touching test contents.

Usage (from the project root):
    python scripts/inspect_h250.py
    python scripts/inspect_h250.py <path to YOLO folder> <output txt> [match id regex]
Defaults: data/raw/soccernet_v3_h250/YOLO and data_manifest/h250_inspection.txt

Test split: file names are listed only. Images and labels are opened for TRAIN only.
Standard library only (JPEG/PNG sizes are read from the file headers).
"""
import os
import random
import re
import struct
import sys
from collections import Counter

SPLITS = ["train", "valid", "test"]
IMG_EXT = {".jpg", ".jpeg", ".png"}


def image_size(path):
    with open(path, "rb") as f:
        head = f.read(26)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            return w, h
        if head[:2] != b"\xff\xd8":
            raise ValueError("not a JPEG or PNG: " + path)
        f.seek(2)
        while True:
            b = f.read(1)
            if not b:
                raise ValueError("no SOF marker: " + path)
            if b != b"\xff":
                continue
            m = f.read(1)
            while m == b"\xff":
                m = f.read(1)
            code = m[0]
            if code in (0xD8, 0x01) or 0xD0 <= code <= 0xD7:
                continue
            (seglen,) = struct.unpack(">H", f.read(2))
            if 0xC0 <= code <= 0xCF and code not in (0xC4, 0xC8, 0xCC):
                _prec, h, w = struct.unpack(">BHH", f.read(5))
                return w, h
            f.seek(seglen - 2, 1)


# Rule for the match id, see report: the file stem is
#   <league>_<season>_<date-time><Home><score><Away>_<n>[_<m>]
# and everything before the trailing _<n> or _<n>_<m> identifies one match.
MATCH_RE = None  # set in main(); an optional third argument overrides the regex


def match_id(stem):
    m = MATCH_RE.match(stem)
    return m.group(1) if m else None


def pct(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def main():
    global MATCH_RE
    root = sys.argv[1] if len(sys.argv) > 1 else "data/raw/soccernet_v3_h250/YOLO"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "data_manifest/h250_inspection.txt"
    pattern = sys.argv[3] if len(sys.argv) > 3 else r"^(.*?)_\d+(?:_\d+)?$"
    MATCH_RE = re.compile(pattern)
    out = open(out_path, "w", encoding="utf-8")

    def p(*a):
        line = " ".join(str(x) for x in a)
        print(line)
        out.write(line + "\n")

    p("match id regex (group 1 of file stem):", pattern)
    names = {}
    for s in SPLITS:
        imgs = sorted(f for f in os.listdir(os.path.join(root, s, "images"))
                      if os.path.splitext(f)[1].lower() in IMG_EXT)
        lbls = sorted(f for f in os.listdir(os.path.join(root, s, "labels")) if f.endswith(".txt"))
        names[s] = (imgs, lbls)
        istems = {os.path.splitext(f)[0] for f in imgs}
        lstems = {os.path.splitext(f)[0] for f in lbls}
        p(f"\n== {s} ==")
        p("images:", len(imgs), "labels:", len(lbls),
          "images without label:", len(istems - lstems), "labels without image:", len(lstems - istems))
        p("extensions:", dict(Counter(os.path.splitext(f)[1].lower() for f in imgs)))
        step = max(1, len(imgs) // 15)
        p("15 sample names (evenly spaced in sorted order):")
        for f in imgs[::step][:15]:
            p("   ", f)

    p("\n== matches ==")
    matches = {}
    for s in SPLITS:
        ids = Counter()
        bad = []
        for f in names[s][0]:
            mid = match_id(os.path.splitext(f)[0])
            if mid is None:
                bad.append(f)
            else:
                ids[mid] += 1
        matches[s] = ids
        p(f"{s}: distinct matches {len(ids)}, names not matching the rule {len(bad)}")
        for f in bad[:10]:
            p("    unmatched:", f)
        c = sorted(ids.values())
        if c:
            p(f"    images per match: min {c[0]} median {pct(c, 50):.0f} max {c[-1]}")
    for a in range(3):
        for b in range(a + 1, 3):
            sa, sb = SPLITS[a], SPLITS[b]
            shared = sorted(set(matches[sa]) & set(matches[sb]))
            p(f"matches in both {sa} and {sb}: {len(shared)}")
            for m in shared:
                p(f"    {m}  ({sa} {matches[sa][m]} imgs, {sb} {matches[sb][m]} imgs)")
            same = set(names[sa][0]) & set(names[sb][0])
            p(f"identical image file names in {sa} and {sb}: {len(same)}")
    p("leagues/seasons per split (first two '_' fields of the match id):")
    for s in SPLITS:
        p("   ", s, dict(sorted(Counter("_".join(m.split("_")[:3]) for m in matches[s]).items())))

    p("\n== train only: sizes and boxes ==")
    timgs, tlbls = names["train"]
    tdir = os.path.join(root, "train")
    random.seed(0)
    sample = random.sample(timgs, min(500, len(timgs)))
    p("size distribution, random sample of", len(sample), "(seed 0):",
      dict(Counter("%dx%d" % image_size(os.path.join(tdir, "images", f)) for f in sample)))
    img_by_stem = {os.path.splitext(f)[0]: f for f in timgs}
    cls = Counter()
    files_with_ball = 0
    empty_files = 0
    zero_area = 0
    out_of_range = 0
    malformed = 0
    ball_w, ball_h, ball_w640, ball_w960 = [], [], [], []
    balls_per_file = Counter()
    for lf in tlbls:
        stem = os.path.splitext(lf)[0]
        with open(os.path.join(tdir, "labels", lf), "r", encoding="utf-8", errors="replace") as f:
            rows = [r.split() for r in f.read().splitlines() if r.strip()]
        if not rows:
            empty_files += 1
        nball = 0
        size = None
        for r in rows:
            if len(r) != 5:
                malformed += 1
                continue
            c = int(float(r[0]))
            x, y, w, h = (float(v) for v in r[1:])
            cls[c] += 1
            if w <= 0 or h <= 0:
                zero_area += 1
            if (min(x, y, w, h) < 0 or max(x, y, w, h) > 1
                    or x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6
                    or y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6):
                out_of_range += 1
            if c == 0:
                nball += 1
                if size is None and stem in img_by_stem:
                    size = image_size(os.path.join(tdir, "images", img_by_stem[stem]))
                if size:
                    iw, ih = size
                    ball_w.append(w * iw)
                    ball_h.append(h * ih)
                    ball_w640.append(w * iw * 640.0 / max(iw, ih))
                    ball_w960.append(w * iw * 960.0 / max(iw, ih))
        balls_per_file[nball] += 1
        if nball:
            files_with_ball += 1
    p("label files:", len(tlbls), "empty label files:", empty_files, "malformed rows:", malformed)
    p("boxes per class id:", dict(sorted(cls.items())))
    p("label files with >=1 class-0 (ball) box:", files_with_ball,
      "(%.1f%%)" % (100.0 * files_with_ball / max(1, len(tlbls))))
    p("class-0 boxes per file:", dict(sorted(balls_per_file.items())))
    p("boxes with zero or negative width/height:", zero_area)
    p("boxes with a coordinate or edge outside 0..1:", out_of_range)
    for label, vals in (("ball width, source px", ball_w), ("ball height, source px", ball_h),
                        ("ball width px at 640 long side", ball_w640),
                        ("ball width px at 960 long side", ball_w960)):
        v = sorted(vals)
        p(f"{label}: n {len(v)} p10 {pct(v, 10):.2f} median {pct(v, 50):.2f} p90 {pct(v, 90):.2f}"
          f" min {v[0]:.2f} max {v[-1]:.2f}" if v else f"{label}: no boxes")
    out.close()


if __name__ == "__main__":
    main()
