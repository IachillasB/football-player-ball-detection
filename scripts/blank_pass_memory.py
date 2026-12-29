"""Measure the GPU memory of the detector at one image size, before the clip run.

    python scripts/blank_pass_memory.py --weights W --width 3232 --height 640 \
        --imgsz 6464 --out docs/clip-run/memory_6464.json

Sends a plain grey frame of the given size through the model three times, as infer.py
does (one frame per call, same imgsz and precision), and writes the peak memory that
PyTorch reserved. No video is read and no detection is looked at or saved, so this can
run before the clip run without touching its result.

Why it exists: on this project's GPU, CUDA out-of-memory errors have occurred while
total memory use was flat and far below the card's size. An out-of-memory error is
therefore NOT evidence that an image size does not fit. Whether a size fits is decided
by this measurement against a budget fixed beforehand (configs/clip_117093.json), and
by nothing else.

Limit of the measurement: a grey frame gives the network's own memory. A real frame
adds the boxes before NMS, which is small beside it but not zero.

The record holds this process's own figures only.

Exit code 0: within the budget. 3: above the budget. 2: no GPU.
"""
import argparse
import hashlib
import json
import os
import sys


def verdict(peak_reserved_mb, budget_mb):
    return "within the budget" if peak_reserved_mb <= budget_mb else "above the budget"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--width", type=int, required=True, help="width of the analysed region")
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--precision", type=int, default=32, choices=(16, 32))
    ap.add_argument("--budget-mb", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        print("blank_pass_memory: no GPU here, nothing measured", file=sys.stderr)
        return 2
    with open(args.weights, "rb") as f:
        weights_hash = hashlib.sha256(f.read()).hexdigest()
    model = YOLO(args.weights)
    frame = np.full((args.height, args.width, 3), 114, dtype=np.uint8)
    torch.cuda.reset_peak_memory_stats()
    shape = None
    for _ in range(3):
        result = model.predict(frame, imgsz=args.imgsz, conf=0.05, iou=0.7, max_det=300,
                               quantize=args.precision, device=0, verbose=False)[0]
        result.boxes.data.cpu()
        shape = [int(v) for v in getattr(result, "orig_shape", (args.height, args.width))]
    peak = round(torch.cuda.max_memory_reserved() / 2**20)
    record = {
        "what": "three passes of a plain grey frame, one frame per call",
        "weights_sha256": weights_hash, "frame": [args.width, args.height], "frame_shape": shape,
        "imgsz": args.imgsz, "precision": args.precision,
        "peak_reserved_mb": peak,
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "budget_mb": args.budget_mb, "verdict": verdict(peak, args.budget_mb),
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "ultralytics": ultralytics.__version__}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(json.dumps(record, indent=2))
    return 0 if peak <= args.budget_mb else 3


if __name__ == "__main__":
    sys.exit(main())
