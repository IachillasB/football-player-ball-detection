"""Run the detector on a video file and filter the detections between frames.

Usage:
    python infer.py VIDEO --weights WEIGHTS --config configs/infer_finetuned.json --out OUT
    python infer.py --from-raw OUT --config OTHER.json --out OUT2      # no GPU, no video

Stages, kept separate so that each can be tested and switched off:

    decode -> detect -> player tracker -> raw.jsonl -> class thresholds -> filters
           -> detections.jsonl -> optional drawing

The detector runs once, at the low confidence `detect.conf`, and every detection of a
mapped class is saved to OUT/raw.jsonl. Thresholds and filters (postprocess.py) are then
applied to that file. `--from-raw` repeats only this second part with another
configuration, so settings can be compared on identical detections without the GPU.

Output, one JSON line per frame in raw.jsonl and detections.jsonl:
    {"frame": 0, "time_s": 0.0, "objects": [
        {"cls": "ball", "conf": 0.41, "xyxy": [x1, y1, x2, y2],
         "track_id": null, "interpolated": false}]}
`xyxy` is in pixels of the source video. Interpolated ball boxes have `conf` 0.0 and
`interpolated` true. OUT/run.json records the video properties, versions, device,
configuration and counts. It stores file names only, never folders.

The filtering is offline: it reads the whole clip before it writes detections.jsonl.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import postprocess as pp

TRACKER_DEFAULTS = {
    "tracker_type": "bytetrack", "track_high_thresh": 0.25, "track_low_thresh": 0.1,
    "new_track_thresh": 0.25, "track_buffer": 30, "match_thresh": 0.8, "fuse_score": True,
}
DETECT_DEFAULTS = {"imgsz": 640, "conf": 0.05, "iou": 0.7, "agnostic_nms": False,
                   "max_det": 300, "precision": 32, "roi": None}
TOP_LEVEL_KEYS = {"description", "class_map", "detect", "tracker", "cut_threshold",
                  "thresholds", "player", "ball"}
COLOURS = {"player": (255, 160, 0), "ball": (0, 0, 255), "interpolated": (0, 255, 255)}


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    return check_config(config)


def check_config(config):
    """Fill defaults and reject settings that cannot work. Returns the full config."""
    unknown = set(config) - TOP_LEVEL_KEYS
    if unknown:
        raise pp.ConfigError("unknown top-level key(s): %s" % sorted(unknown))
    if "class_map" not in config:
        raise pp.ConfigError("class_map is required: model class id -> player or ball")
    pp.parse_class_map(config["class_map"])
    full = dict(config)
    for section, defaults in (("detect", DETECT_DEFAULTS), ("tracker", TRACKER_DEFAULTS)):
        given = config.get(section, {})
        extra = set(given) - set(defaults)
        if extra:
            raise pp.ConfigError("unknown key(s) in %r: %s" % (section, sorted(extra)))
        full[section] = {**defaults, **given}
    full.update(pp.merged_config(config))
    full.setdefault("cut_threshold", None)
    if full["detect"]["precision"] not in (16, 32):
        raise pp.ConfigError("detect.precision must be 16 or 32")
    roi = full["detect"]["roi"]
    if roi is not None and not (
            isinstance(roi, list) and len(roi) == 4
            and all(isinstance(v, int) and not isinstance(v, bool) for v in roi)
            and roi[0] >= 0 and roi[1] >= 0 and roi[2] > 0 and roi[3] > 0):
        raise pp.ConfigError("detect.roi must be null or [x, y, width, height] in whole "
                             "pixels of the source video")
    if full["tracker"]["tracker_type"] != "bytetrack":
        raise pp.ConfigError("only the bytetrack tracker is supported")
    lowest = min(full["thresholds"].values())
    if full["detect"]["conf"] > lowest:
        raise pp.ConfigError(
            "detect.conf (%s) is above the lowest class threshold (%s): detections "
            "between the two would be lost before the thresholds are applied"
            % (full["detect"]["conf"], lowest))
    return full


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, frames):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for fr in frames:
            f.write(json.dumps(fr, separators=(",", ":")) + "\n")


def write_json(path, data):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def is_cut(previous, current, threshold):
    """Scene cut test on two small grey thumbnails (numpy arrays, 0..255).

    True when the mean absolute difference reaches `threshold`. A fixed camera never
    cuts, so `cut_threshold` is null by default. Set it for broadcast footage and check
    the reported cuts by eye: a fast pan can look like a cut.
    """
    if previous is None or threshold is None:
        return False
    diff = abs(current.astype("int16") - previous.astype("int16")).mean()
    return bool(diff >= threshold)


def file_sha256(path):
    """Hash of the weights file, so that a run can be traced to one model: every
    training run calls its file best.pt. None if the path is not a file."""
    if not os.path.isfile(str(path)):
        return None
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def loaded_precision(model):
    """Precision the loaded model really runs at: "fp16", "fp32" or "unknown".

    Read from the Ultralytics backend after the first prediction, not from the request,
    so that a silent fall-back to FP32 cannot be reported as FP16.
    """
    backend = getattr(getattr(model, "predictor", None), "model", None)
    flag = getattr(backend, "fp16", None)
    if flag is None:
        return "unknown"
    return "fp16" if flag else "fp32"


def detect_video(video, weights, config, device=None, max_frames=None, timings=None,
                 start_frame=0):
    """Decode, detect and track players. Returns (meta, raw frames, cut frame numbers).

    `start_frame` skips that many frames first. They are decoded and thrown away, not
    jumped over: a seek in a compressed video may land on another frame, and the frame
    numbers must be those of the labels. Frame numbers in the output are always those
    of the source video.

    With `detect.roi` only that rectangle of each frame is given to the detector. Boxes
    are written in pixels of the whole frame all the same.

    If `timings` is a list, one dict of stage times in milliseconds is appended to it
    per frame (see benchmark.py, which is the only user).
    """
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    det = config["detect"]
    class_map = pp.parse_class_map(config["class_map"])
    player_ids = [i for i, name in class_map.items() if name == "player"]
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    on_gpu = device != "cpu"
    precision = det["precision"] if on_gpu else 32   # FP16 needs a GPU

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("cannot open video: %s" % os.path.basename(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise SystemExit("the video reports no frame rate")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi = det["roi"]
    if roi is not None and (roi[0] + roi[2] > width or roi[1] + roi[3] > height):
        raise SystemExit("detect.roi %s does not fit in the %dx%d video" % (roi, width, height))
    off_x, off_y = (roi[0], roi[1]) if roi is not None else (0, 0)

    model = YOLO(weights)
    names = model.names
    missing = sorted(i for i in class_map if i not in names)
    if missing:
        raise SystemExit("class_map names class id(s) %s, which the model does not have "
                         "(model classes: %s)" % (missing, dict(list(names.items())[:5])))
    for i, name in sorted(class_map.items()):
        print("model class %d %r -> %s" % (i, names[i], name))
    device_name = torch.cuda.get_device_name(0) if on_gpu else (platform.processor() or "cpu")
    print("device: %s, precision asked: fp%d, imgsz: %d"
          % (device_name, precision, det["imgsz"]))

    tracker_args = IterableSimpleNamespace(**config["tracker"])
    tracker = BYTETracker(tracker_args)   # track_buffer counts frames
    id_offset = highest_id = 0

    frames, cuts, thumb_before = [], [], None
    started = time.perf_counter()
    index = 0
    while max_frames is None or len(frames) < max_frames:
        t_start = time.perf_counter()
        ok, image = cap.read()
        if not ok:
            break
        if index < start_frame:
            index += 1
            continue
        t_decoded = time.perf_counter()
        if config["cut_threshold"] is not None:
            thumb = cv2.cvtColor(cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY)
            if is_cut(thumb_before, thumb, config["cut_threshold"]):
                cuts.append(index)
                tracker.reset()            # ids restart at 1, so shift them
                id_offset = highest_id
            thumb_before = thumb

        t_detect = time.perf_counter()
        if roi is not None:
            image = image[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
        result = model.predict(
            image, imgsz=det["imgsz"], conf=det["conf"], iou=det["iou"],
            agnostic_nms=det["agnostic_nms"], max_det=det["max_det"],
            classes=sorted(class_map), quantize=precision, device=device, verbose=False)[0]
        # Copying the boxes to the CPU waits for the GPU, so the clock below is honest.
        boxes = result.boxes.cpu().numpy()
        t_detected = time.perf_counter()
        objects = pp.map_classes(
            ((c, s, b[0] + off_x, b[1] + off_y, b[2] + off_x, b[3] + off_y)
             for c, s, b in zip(boxes.cls, boxes.conf, boxes.xyxy)), class_map)

        # Players go through the tracker. The ball does not: trackers match on box
        # overlap, which is often zero between frames for a small fast ball.
        is_player = [int(c) in player_ids for c in boxes.cls]
        player_rows = [k for k, flag in enumerate(is_player) if flag]
        if player_rows:
            tracks = tracker.update(boxes[player_rows], image)
            for row in tracks:
                track_id = int(row[4]) + id_offset
                highest_id = max(highest_id, track_id)
                objects[player_rows[int(row[7])]]["track_id"] = track_id
        else:
            tracker.update(boxes[player_rows], image)

        frames.append({"frame": index, "time_s": round(index / fps, 4), "objects": objects})
        if timings is not None:
            t_end = time.perf_counter()
            timings.append({
                "decode_ms": (t_decoded - t_start) * 1000,
                # resize and normalise, forward pass, NMS, copy to CPU
                "detect_ms": (t_detected - t_detect) * 1000,
                # forward pass only, as timed by Ultralytics (it waits for the GPU)
                "model_ms": result.speed["inference"],
                "track_ms": (t_end - t_detected) * 1000,
                "total_ms": (t_end - t_start) * 1000,
            })
        index += 1
    cap.release()
    elapsed = time.perf_counter() - started
    if not frames:
        raise SystemExit("no frame could be decoded")
    used = loaded_precision(model)
    if used != "fp%d" % precision:
        print("WARNING: precision fp%d was asked, the loaded model runs at %s"
              % (precision, used))

    meta = {
        "video": os.path.basename(video), "width": width, "height": height,
        "fps": fps, "frames": len(frames), "start_frame": start_frame, "roi": roi,
        # Width that the detector saw. The ball filter measures speed in these widths.
        "analysed_width": roi[2] if roi is not None else width,
        "weights": os.path.basename(str(weights)), "weights_sha256": file_sha256(weights),
        "model_classes_used": {str(i): names[i] for i in sorted(class_map)},
        # `precision` is read back from the loaded model; `precision_asked` is the request
        # after the CPU fallback. They differ if the backend refused FP16.
        "device": device_name, "precision": used, "precision_asked": "fp%d" % precision,
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "python": platform.python_version(), "cuts": cuts,
        # Not a benchmark: includes decoding, detection and tracking, no warm-up.
        "detect_stage_seconds": round(elapsed, 2),
    }
    return meta, frames, cuts


def draw_video(video, frames, out_path):
    """Second pass over the video: draw the filtered boxes. Needs OpenCV only."""
    import cv2

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise SystemExit("cannot write the annotated video")
    for _ in range(frames[0]["frame"] if frames else 0):   # frames before --start-frame
        cap.read()
    for fr in frames:
        ok, image = cap.read()
        if not ok:
            break
        for o in fr["objects"]:
            x1, y1, x2, y2 = (int(round(v)) for v in o["xyxy"])
            colour = COLOURS["interpolated" if o["interpolated"] else o["cls"]]
            if o["cls"] == "ball":
                centre = ((x1 + x2) // 2, (y1 + y2) // 2)
                cv2.circle(image, centre, max(8, (x2 - x1)), colour, 2)
                label = "ball (interpolated)" if o["interpolated"] else "ball %.2f" % o["conf"]
            else:
                cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
                label = "" if o["track_id"] is None else str(o["track_id"])
            if label:
                cv2.putText(image, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, colour, 1, cv2.LINE_AA)
        writer.write(image)
    writer.release()
    cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", nargs="?", help="video file")
    ap.add_argument("--weights", help="model weights (.pt)")
    ap.add_argument("--config", required=True, help="JSON configuration, see configs/")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--from-raw", metavar="DIR",
                    help="reuse raw.jsonl and run.json of an earlier run; no detection")
    ap.add_argument("--device", default=None, help="for example 0 or cpu (default: GPU if any)")
    ap.add_argument("--max-frames", type=int, default=None, help="stop after N frames")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="skip this many frames first; frame numbers stay those of the video")
    ap.add_argument("--draw", action="store_true", help="also write OUT/annotated.mp4")
    args = ap.parse_args(argv)

    try:
        config = load_config(args.config)
    except pp.ConfigError as e:
        raise SystemExit("configuration error: %s" % e)

    if args.from_raw:
        if args.video and not args.draw:
            ap.error("with --from-raw, a video is only used together with --draw")
        if os.path.abspath(args.from_raw) == os.path.abspath(args.out):
            ap.error("--out must differ from --from-raw, or the earlier run is overwritten")
        with open(os.path.join(args.from_raw, "run.json"), encoding="utf-8") as f:
            meta = json.load(f)["video_and_model"]
        raw = read_jsonl(os.path.join(args.from_raw, "raw.jsonl"))
        cuts = meta["cuts"]
        if meta["detect_config"]["conf"] > min(config["thresholds"].values()):
            raise SystemExit("the raw detections were saved at conf %s, above the lowest "
                             "class threshold of this configuration"
                             % meta["detect_config"]["conf"])
        # Detection and tracking settings are those of the earlier run, not this config.
        config = {**config, "class_map": meta["class_map"], "detect": meta["detect_config"],
                  "tracker": meta["tracker_config"]}
    else:
        if not args.video or not args.weights:
            ap.error("VIDEO and --weights are required unless --from-raw is given")
        device = args.device
        if device is not None and device != "cpu":
            device = int(device)
        meta, raw, cuts = detect_video(args.video, args.weights, config, device,
                                       args.max_frames, start_frame=args.start_frame)
        meta["class_map"] = config["class_map"]
        meta["detect_config"] = config["detect"]
        meta["tracker_config"] = config["tracker"]

    os.makedirs(args.out, exist_ok=True)
    write_jsonl(os.path.join(args.out, "raw.jsonl"), raw)
    filtered = pp.postprocess(raw, config, meta.get("analysed_width", meta["width"]),
                              meta["fps"], cuts)
    write_jsonl(os.path.join(args.out, "detections.jsonl"), filtered)

    run = {
        "video_and_model": meta,
        "postprocess_config": {k: config[k] for k in ("thresholds", "player", "ball")},
        "config_file": os.path.basename(args.config),
        "from_raw": bool(args.from_raw),
        "filtering": "offline (whole clip read before output)",
        "raw": pp.summary(raw),
        "filtered": pp.summary(filtered),
    }
    write_json(os.path.join(args.out, "run.json"), run)
    print("raw:     ", json.dumps(run["raw"]))
    print("filtered:", json.dumps(run["filtered"]))

    if args.draw:
        if not args.video:
            ap.error("--draw needs the video")
        draw_video(args.video, filtered, os.path.join(args.out, "annotated.mp4"))
        print("wrote annotated.mp4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
