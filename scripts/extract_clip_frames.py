"""Write the frames to be labelled as PNG files, for tools/label_clip.html.

    python scripts/extract_clip_frames.py VIDEO --players PLAYERS.txt --start 3000 \\
        --count 150 --roi 352,96,3232,640 --out data/clip_117093/frames_3000

Frames before --start are decoded and thrown away, exactly as infer.py --start-frame
does, so frame N here is frame N there. A seek could land on another frame.

Output (all inside --out, which must be under a folder that git ignores):
    frame_003000.png ...   the region of interest of each frame, lossless
    frames.json            video name and size, first frame, count, region, fps
    players.json           the supplied player boxes of these frames, for display

Needs OpenCV only. Uses the CPU, no GPU and no model.
"""
import argparse
import json
import os
import sys


def parse_roi(text):
    parts = [int(v) for v in text.split(",")]
    if len(parts) != 4 or min(parts) < 0 or parts[2] == 0 or parts[3] == 0:
        raise argparse.ArgumentTypeError("region must be x,y,width,height")
    return parts


def read_players(path, first, count):
    """MOT text (frame,id,x,y,w,h,...) -> {frame: [[id, x1, y1, x2, y2], ...]}."""
    out = {str(f): [] for f in range(first, first + count)}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6 or parts[0] not in out:
                continue
            x, y, w, h = (float(v) for v in parts[2:6])
            out[parts[0]].append([int(parts[1]), round(x, 1), round(y, 1),
                                  round(x + w, 1), round(y + h, 1)])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--players", required=True, help="supplied player boxes (MOT text)")
    ap.add_argument("--start", type=int, required=True, help="first frame, counted from 0")
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--roi", type=parse_roi, default=None, help="x,y,width,height")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import cv2

    if os.path.exists(args.out) and os.listdir(args.out):
        raise SystemExit("the output folder is not empty")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit("cannot open the video")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    roi = args.roi or [0, 0, width, height]
    if roi[0] + roi[2] > width or roi[1] + roi[3] > height:
        raise SystemExit("the region does not fit in the %dx%d video" % (width, height))
    os.makedirs(args.out, exist_ok=True)
    index = written = 0
    while written < args.count:
        ok, image = cap.read()
        if not ok:
            break
        if index >= args.start:
            crop = image[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
            if not cv2.imwrite(os.path.join(args.out, "frame_%06d.png" % index), crop):
                raise SystemExit("cannot write frame %d" % index)
            written += 1
        index += 1
    cap.release()
    if written < args.count:
        raise SystemExit("the video ended after %d of %d frames" % (written, args.count))
    info = {"format": "clip-frames-1", "video": os.path.basename(args.video),
            "width": width, "height": height, "fps": fps, "first_frame": args.start,
            "frames": written, "roi": roi}
    with open(os.path.join(args.out, "frames.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    with open(os.path.join(args.out, "players.json"), "w", encoding="utf-8") as f:
        json.dump(read_players(args.players, args.start, written), f)
    print("wrote %d frames (%d to %d)" % (written, args.start, args.start + written - 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
