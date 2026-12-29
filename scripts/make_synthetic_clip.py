"""Draw a short synthetic clip for trying the pipeline without any real footage.

Usage:
    python scripts/make_synthetic_clip.py OUT.mp4 [--frames 150] [--width 1280]
        [--height 720] [--fps 25]

Green field, a few moving figures made of rectangles and circles, and a white ball that
moves in a straight line and is not drawn for a few frames in the middle (a gap for the
interpolation to bridge). Everything is drawn by this script, so the clip shows no person
and has no licence question. It is a smoke test for the code path only: a detector
trained on real images finds little or nothing in it, and no accuracy figure may be
taken from it. Needs OpenCV and numpy. The output is not committed (*.mp4 is ignored).
"""
import argparse

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=25.0)
    args = ap.parse_args()

    w, h = args.width, args.height
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    if not writer.isOpened():
        raise SystemExit("cannot write " + args.out)
    figures = [(0.15, 0.55, 0.9, (40, 40, 200)), (0.45, 0.40, -0.6, (200, 60, 40)),
               (0.70, 0.65, 0.4, (40, 40, 200)), (0.85, 0.35, -1.1, (200, 60, 40))]
    hidden = range(args.frames // 2, args.frames // 2 + 4)
    for n in range(args.frames):
        img = np.full((h, w, 3), (60, 140, 60), dtype=np.uint8)
        cv2.line(img, (w // 2, 0), (w // 2, h), (235, 235, 235), 3)
        cv2.circle(img, (w // 2, h // 2), h // 6, (235, 235, 235), 3)
        for fx, fy, speed, colour in figures:
            x = int(fx * w + speed * n) % w
            y = int(fy * h)
            cv2.rectangle(img, (x - 9, y - 22), (x + 9, y + 12), colour, -1)      # shirt
            cv2.rectangle(img, (x - 8, y + 12), (x + 8, y + 40), (30, 30, 30), -1)  # legs
            cv2.circle(img, (x, y - 31), 8, (150, 180, 220), -1)                  # head
        if n not in hidden:
            bx = int(0.1 * w + (0.8 * w) * n / max(1, args.frames - 1))
            by = int(0.8 * h - (0.3 * h) * n / max(1, args.frames - 1))
            cv2.circle(img, (bx, by), 6, (255, 255, 255), -1)
        writer.write(img)
    writer.release()
    print("wrote %d frames, %dx%d, %.2f fps" % (args.frames, w, h, args.fps))


if __name__ == "__main__":
    main()
