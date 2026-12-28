"""Read resolution, fps, duration and frame count from an MP4 container (no ffprobe needed).

Usage (from the project root):
    python scripts/mp4_info.py
    python scripts/mp4_info.py <file.mp4> --mot <file.txt> --out <output txt>
Defaults: the SoccerTrack v2 clip 117093 and data_manifest/clip_117093_info.txt.
Parses moov/trak boxes only: tkhd (size), mdhd (timescale, duration), hdlr (type), stts (frames).
Also summarises the paired MOT annotation file. Standard library only.
"""
import argparse
import os
import struct
from collections import Counter

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def boxes(f, start, end):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, typ = struct.unpack(">I4s", f.read(8))
        hdr = 8
        if size == 1:
            (size,) = struct.unpack(">Q", f.read(8))
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr:
            return
        yield typ, pos + hdr, pos + size
        pos += size


def walk(f, start, end, track, tracks):
    for typ, s, e in boxes(f, start, end):
        if typ == b"trak":
            track = {}
            tracks.append(track)
        if typ in CONTAINERS:
            walk(f, s, e, track, tracks)
            continue
        if track is None:
            continue
        f.seek(s)
        data = f.read(min(e - s, 1 << 20))
        ver = data[0]
        if typ == b"tkhd":
            w, h = struct.unpack(">II", data[-8:])
            track["width"], track["height"] = w / 65536.0, h / 65536.0
        elif typ == b"mdhd":
            if ver == 1:
                ts, dur = struct.unpack(">IQ", data[20:32])
            else:
                ts, dur = struct.unpack(">II", data[12:20])
            track["timescale"], track["duration"] = ts, dur
        elif typ == b"hdlr":
            track["handler"] = data[8:12].decode("ascii", "replace")
        elif typ == b"stts":
            (n,) = struct.unpack(">I", data[4:8])
            entries = [struct.unpack(">II", data[8 + 8 * i:16 + 8 * i]) for i in range(n)]
            track["frames"] = sum(c for c, _ in entries)
            track["stts"] = entries[:5]
        elif typ == b"stsd":
            track["codec"] = data[12:16].decode("ascii", "replace")


def mot_summary(path):
    """Row count, frame range and boxes per frame of a MOT file (frame,id,x,y,w,h,...)."""
    per_frame = Counter()
    ids = set()
    rows = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split(",")
            per_frame[int(parts[0])] += 1
            ids.add(parts[1])
            rows += 1
    counts = sorted(set(per_frame.values()))
    return ["annotation rows: %d" % rows,
            "annotated frames: %d, frame range %d..%d" % (len(per_frame), min(per_frame), max(per_frame)),
            "distinct track ids: %d" % len(ids),
            "boxes per frame (distinct values): %s" % counts]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mp4", nargs="?", default="data/raw/soccertrack_v2/117093.mp4")
    ap.add_argument("--mot", default="data/raw/soccertrack_v2/117093.txt",
                    help="MOT annotation file to summarise; pass an empty string to skip")
    ap.add_argument("--out", default="data_manifest/clip_117093_info.txt")
    args = ap.parse_args()

    with open(args.mp4, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        tracks = []
        walk(f, 0, size, None, tracks)
    lines = ["video file: %s" % os.path.basename(args.mp4), "file bytes: %d" % size]
    for t in tracks:
        secs = t["duration"] / t["timescale"] if t.get("timescale") else float("nan")
        line = f"track {t.get('handler')}: codec {t.get('codec')} duration {secs:.3f} s"
        if t.get("handler") == "vide":
            line += (f" size {t['width']:.0f}x{t['height']:.0f} frames {t.get('frames')}"
                     f" fps {t.get('frames', 0) / secs:.4f} stts(first) {t.get('stts')}")
        lines.append(line)
    if args.mot:
        lines.append("annotation file: %s" % os.path.basename(args.mot))
        lines += mot_summary(args.mot)
    print("\n".join(lines))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
