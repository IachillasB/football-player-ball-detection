"""Measure the speed of the video pipeline: the model alone and the full pipeline.

Usage:
    python benchmark.py VIDEO --weights WEIGHTS --config configs/infer_finetuned.json
        [--imgsz 640] [--precision 16|32] [--frames 500] [--warmup 20] [--repeats 3]
        [--device 0|cpu] [--out results/benchmark/NAME.json]

It runs the same code as infer.py (`infer.detect_video`, then `postprocess.postprocess`)
and reads the clock around each stage of every frame. Two figures are reported and they
must not be mixed up:

    model only     the forward pass of the network, as timed by Ultralytics. Leaves out
                   decoding, resizing, non-maximum suppression and everything after.
    end to end     decode -> resize and normalise -> forward pass -> non-maximum
                   suppression -> copy to CPU -> class mapping -> player tracker
                   -> filters between frames (their time for the whole run, shared out
                   over the frames).

The end-to-end figure is the one to quote. It still leaves out: loading the model, the
first `--warmup` frames, writing the JSON files, and drawing and encoding an annotated
video. The filters between frames are offline (they read the whole clip first), so the
end-to-end figure is a throughput, not a latency: a live filter would also delay its
output by `ball.max_gap_s` and by the frames needed to confirm a track.

Every figure belongs to one device, one image size (`imgsz`), one precision (fp16 or
fp32), batch size 1 and one source resolution; all of them are in the output. `--imgsz`
and `--precision` replace the values of the configuration for this measurement. FP16
needs a GPU: on a CPU the run falls back to fp32. `precision` in the output is read back
from the loaded model, `precision_asked` is the request, and a difference is a warning.

The run is repeated `--repeats` times (the model is loaded again each time) and the
median of the repeats is the headline; every repeat is in the output. Fewer than 100
timed frames is refused unless `--smoke` is given, and a smoke run is marked as not
being a result. Nothing else should be using the GPU while this runs.

Imports nothing beyond the standard library until a run starts, so `summarise` and
`combine` are tested in CI without torch.
"""
import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time

import infer
import postprocess as pp

MIN_TIMED_FRAMES = 100
STAGES = ("decode_ms", "detect_ms", "model_ms", "track_ms")
INCLUDED = ["decode", "resize and normalise", "forward pass", "non-maximum suppression",
            "copy to CPU", "class mapping", "player tracker",
            "filters between frames (offline, time shared out over the frames)"]
EXCLUDED = ["model loading", "warm-up frames", "writing JSON", "drawing and video encoding"]


class TooFewFrames(ValueError):
    pass


def _p95(values):
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[18]


def summarise(timings, filter_seconds, warmup, min_frames=MIN_TIMED_FRAMES):
    """Figures of one repeat.

    timings:        one dict per decoded frame, as filled by infer.detect_video.
    filter_seconds: time postprocess.postprocess took for all those frames together.
    warmup:         frames at the start that are not counted.
    """
    if warmup < 0:
        raise ValueError("warmup cannot be negative")
    timed = timings[warmup:]
    if len(timed) < max(1, min_frames):
        raise TooFewFrames("only %d timed frame(s) after %d warm-up frame(s); at least "
                           "%d are needed" % (len(timed), warmup, max(1, min_frames)))
    n = len(timed)
    # The filters ran over every frame, warm-up included, so each frame gets an equal share.
    filter_ms = filter_seconds * 1000 / len(timings)
    total = [t["total_ms"] + filter_ms for t in timed]
    model = [t["model_ms"] for t in timed]
    out = {
        "timed_frames": n,
        "end_to_end_fps": round(1000 * n / sum(total), 2),
        "end_to_end_median_ms": round(statistics.median(total), 3),
        "end_to_end_p95_ms": round(_p95(total), 3),
        "model_only_fps": round(1000 * n / sum(model), 2),
        "model_only_median_ms": round(statistics.median(model), 3),
        "model_only_p95_ms": round(_p95(model), 3),
        "stage_median_ms": {s: round(statistics.median(t[s] for t in timed), 3)
                            for s in STAGES},
    }
    out["stage_median_ms"]["filter_ms"] = round(filter_ms, 4)
    return out


def combine(repeats):
    """Headline of several repeats: the median of each figure."""
    keys = ("end_to_end_fps", "end_to_end_median_ms", "end_to_end_p95_ms",
            "model_only_fps", "model_only_median_ms", "model_only_p95_ms")
    return {k: round(statistics.median(r[k] for r in repeats), 3) for k in keys}


def run(args):
    import torch

    config = infer.load_config(args.config)
    if args.imgsz is not None:
        config["detect"]["imgsz"] = args.imgsz
    if args.precision is not None:
        config["detect"]["precision"] = args.precision
    config = infer.check_config(config)   # the replaced values are checked too
    device = args.device
    if device is not None and device != "cpu":
        device = int(device)
    on_gpu = torch.cuda.is_available() and device != "cpu"

    repeats, meta = [], None
    for number in range(args.repeats):
        if on_gpu:
            # The model of the previous repeat is gone by now (detect_video returned);
            # hand its memory back so that this repeat's peak counts this repeat only.
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        timings = []
        meta, raw, cuts = infer.detect_video(args.video, args.weights, config, device,
                                             args.frames + args.warmup, timings)
        started = time.perf_counter()
        pp.postprocess(raw, config, meta["width"], meta["fps"], cuts)
        filter_seconds = time.perf_counter() - started
        try:
            one = summarise(timings, filter_seconds, args.warmup,
                            1 if args.smoke else MIN_TIMED_FRAMES)
        except TooFewFrames as e:
            raise SystemExit("%s. Use a longer clip, or --smoke for a check of the "
                             "script that is not a result." % e)
        # allocated: what tensors used; reserved: what PyTorch took from the card.
        one["peak_gpu_memory_mb"] = (round(torch.cuda.max_memory_reserved() / 2 ** 20)
                                     if on_gpu else None)
        one["peak_gpu_memory_allocated_mb"] = (
            round(torch.cuda.max_memory_allocated() / 2 ** 20) if on_gpu else None)
        one["precision"] = meta["precision"]
        repeats.append(one)
        print("repeat %d: end to end %.1f fps, model only %.1f fps"
              % (number + 1, one["end_to_end_fps"], one["model_only_fps"]))

    return build_result(meta, config, repeats, on_gpu, os.path.basename(args.config),
                        args.warmup, args.frames, args.smoke)


def build_result(meta, config, repeats, on_gpu, config_file, warmup, frames_asked, smoke):
    """The output document. `meta` is the first value infer.detect_video returns."""
    asked = "fp%d" % config["detect"]["precision"]
    result = {
        "what": "speed benchmark of infer.py; see the docstring of benchmark.py",
        "is_a_result": not smoke,
        # On a CPU only "cpu" is recorded, not the processor model of the machine.
        "device": meta["device"] if on_gpu else "cpu",
        "gpu": on_gpu,
        "imgsz": config["detect"]["imgsz"],
        "precision": meta["precision"],          # read back from the loaded model
        "precision_asked": asked,
        "batch": 1,
        "source": {"video": meta["video"], "width": meta["width"],
                   "height": meta["height"], "fps": meta["fps"]},
        "weights": meta["weights"],
        "config_file": config_file,
        # Every setting of the run, so that the file explains itself if the config
        # file changes later.
        "config": {k: config[k] for k in ("class_map", "detect", "tracker",
                                          "cut_threshold", "thresholds", "player", "ball")},
        "warmup_frames": warmup,
        "timed_frames_asked": frames_asked,
        "repeats": len(repeats),
        "median_of_repeats": combine(repeats),
        "each_repeat": repeats,
        "end_to_end_includes": INCLUDED,
        "end_to_end_excludes": EXCLUDED,
        "filtering": "offline (whole clip read before output): throughput, not latency",
        "in_container": os.path.exists("/.dockerenv"),
        "system": platform.system(),
        "python": meta["python"], "torch": meta["torch"],
        "ultralytics": meta["ultralytics"],
    }
    warnings = []
    if smoke:
        warnings.append("smoke run: checks that the script works, not a speed figure")
    if meta["precision"] != asked:
        warnings.append("precision %s was asked, the model ran at %s"
                        % (asked, meta["precision"]))
    if warnings:
        result["warnings"] = warnings
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", help="video file")
    ap.add_argument("--weights", required=True, help="model weights (.pt)")
    ap.add_argument("--config", required=True, help="JSON configuration, see configs/")
    ap.add_argument("--imgsz", type=int, default=None, help="replaces detect.imgsz")
    ap.add_argument("--precision", type=int, choices=(16, 32), default=None,
                    help="replaces detect.precision")
    ap.add_argument("--frames", type=int, default=500, help="timed frames per repeat")
    ap.add_argument("--warmup", type=int, default=20, help="untimed frames at the start")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default=None, help="for example 0 or cpu (default: GPU if any)")
    ap.add_argument("--out", default=None, help="also write the JSON to this file")
    ap.add_argument("--smoke", action="store_true",
                    help="allow fewer than %d timed frames; the output is marked as "
                         "not being a result" % MIN_TIMED_FRAMES)
    args = ap.parse_args(argv)
    if args.frames < 1 or args.warmup < 0 or args.repeats < 1:
        ap.error("--frames and --repeats must be at least 1, --warmup at least 0")

    try:
        result = run(args)
    except pp.ConfigError as e:
        raise SystemExit("configuration error: %s" % e)
    print(json.dumps(result, indent=2))
    if args.out:
        folder = os.path.dirname(args.out)
        if folder:
            os.makedirs(folder, exist_ok=True)
        infer.write_json(args.out, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
