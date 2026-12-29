"""Filtering of detections between frames. Standard library only.

This module takes plain Python data and imports neither torch nor OpenCV, so its tests
run in CI without a GPU, weights or video. infer.py feeds it the raw detections.

A frame is a dict as written to the JSON lines output:

    {"frame": 12, "time_s": 0.48, "objects": [
        {"cls": "ball", "conf": 0.41, "xyxy": [x1, y1, x2, y2],
         "track_id": None, "interpolated": False}, ...]}

Steps, each of which can be switched off in the configuration so that it can be measured
on its own:

  1. class thresholds        a separate confidence threshold for player and ball
  2. player track length     drop player tracks seen in fewer than N frames
  3. ball track filter       link ball candidates by distance, keep one ball per frame,
                             drop tracks with fewer than `min_hits` detections
  4. ball interpolation      fill short gaps inside a ball track, marked `interpolated`

THE BALL FILTER IS OFFLINE: it reads the whole clip before it decides. A live version
would have to delay its output by `min_hits - 1` detections to confirm a track and by up
to `max_gap_s` to fill a gap.

Known limits: a real ball seen in fewer than `min_hits` frames is rejected; a steady
false positive (for example a penalty spot) can form a track and win; interpolation is a
straight line, which is wrong for a bounce or a deflection; an interpolated box over a
hidden ball is still a box; `min_hits` counts the detections of a track, not the frames
it wins, so a track that loses most of its frames to a stronger one can still leave a
single box; the allowed distance grows with the length of a gap, so on a wide frame a
generous `max_speed` lets unrelated candidates chain into a track.
"""
from dataclasses import dataclass

CLASSES = ("player", "ball")

DEFAULTS = {
    "thresholds": {"player": 0.25, "ball": 0.25},
    "player": {"min_track_frames": 3, "keep_untracked": False},
    "ball": {"track_filter": True, "max_speed": 0.75, "min_hits": 3, "max_gap_s": 0.2,
             "interpolate": True},
}


class ConfigError(ValueError):
    pass


def make_object(cls, conf, xyxy, track_id=None, interpolated=False):
    return {"cls": cls, "conf": float(conf), "xyxy": [float(v) for v in xyxy],
            "track_id": track_id, "interpolated": bool(interpolated)}


def parse_class_map(class_map):
    """{"0": "ball", "1": "player"} (JSON keys are strings) -> {0: "ball", 1: "player"}.

    The keys are the class ids of the model. Several ids may map to one name. Ids that
    are not listed are dropped by map_classes.
    """
    out = {}
    for key, name in class_map.items():
        if name not in CLASSES:
            raise ConfigError("class_map value %r is not one of %s" % (name, CLASSES))
        out[int(key)] = name
    if not out:
        raise ConfigError("class_map is empty")
    return out


def map_classes(raw, class_map):
    """raw: iterable of (model_class_id, conf, x1, y1, x2, y2). Returns objects.

    class_map: output of parse_class_map. Detections of other classes are dropped.
    """
    objects = []
    for det in raw:
        name = class_map.get(int(det[0]))
        if name is not None:
            objects.append(make_object(name, round(float(det[1]), 4),
                                       [round(float(v), 2) for v in det[2:6]]))
    return objects


def apply_thresholds(objects, thresholds):
    """Keep objects whose confidence reaches the threshold of their class."""
    return [o for o in objects if o["interpolated"] or o["conf"] >= thresholds[o["cls"]]]


def drop_short_player_tracks(frames, min_track_frames, keep_untracked=False):
    """Drop player boxes whose track id is seen in fewer than `min_track_frames` frames.

    A player box without a track id was never confirmed by the tracker. It is dropped
    unless `keep_untracked` is set. Other classes pass through unchanged.
    """
    seen = {}
    for fr in frames:
        ids = {o["track_id"] for o in fr["objects"]
               if o["cls"] == "player" and o["track_id"] is not None}
        for i in ids:
            seen[i] = seen.get(i, 0) + 1
    out = []
    for fr in frames:
        kept = []
        for o in fr["objects"]:
            if o["cls"] != "player":
                kept.append(o)
            elif o["track_id"] is None:
                if keep_untracked:
                    kept.append(o)
            elif seen[o["track_id"]] >= min_track_frames:
                kept.append(o)
        out.append({**fr, "objects": kept})
    return out


@dataclass(frozen=True)
class BallBox:
    frame: int
    conf: float          # 0.0 when interpolated
    xyxy: tuple
    interpolated: bool = False


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def filter_ball(candidates, frame_width, max_step=0.03, min_hits=3, max_gap=5,
                interpolate=True):
    """candidates: {frame: [(conf, x1, y1, x2, y2), ...]}. Returns {frame: BallBox}.

    max_step: furthest the ball centre may move per frame, as a fraction of frame width.
    min_hits: a track needs this many real detections, otherwise it is dropped.
    max_gap:  most consecutive missing frames that one track may bridge.
    interpolate: fill the bridged gaps with straight-line boxes marked `interpolated`.

    Candidates are linked into tracks by centre distance, nearest pair first. There is
    one ball in play, so where tracks overlap in time the track with the highest total
    confidence wins each frame it covers.
    """
    tracks = []
    for f in sorted(candidates):
        free = list(candidates[f])
        live = [t for t in tracks if f - t[-1].frame <= max_gap + 1]
        pairs = []
        for t in live:
            for c in free:
                (ax, ay), (bx, by) = _centre(t[-1].xyxy), _centre(c[1:5])
                dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                if dist <= max_step * frame_width * (f - t[-1].frame):
                    pairs.append((dist, t, c))
        used = []
        for _, t, c in sorted(pairs, key=lambda p: p[0]):
            if t[-1].frame != f and not any(c is u for u in used):
                t.append(BallBox(f, c[0], tuple(c[1:5])))
                used.append(c)
        tracks += [[BallBox(f, c[0], tuple(c[1:5]))] for c in free
                   if not any(c is u for u in used)]

    out = {}
    for t in sorted(tracks, key=lambda t: -sum(b.conf for b in t)):
        if len(t) < min_hits:
            continue
        for b in t:
            out.setdefault(b.frame, b)
        if not interpolate:
            continue
        for a, b in zip(t, t[1:]):
            if out.get(a.frame) is not a or out.get(b.frame) is not b:
                continue
            for f in range(a.frame + 1, b.frame):
                w = (f - a.frame) / (b.frame - a.frame)
                box = tuple(p + (q - p) * w for p, q in zip(a.xyxy, b.xyxy))
                out.setdefault(f, BallBox(f, 0.0, box, interpolated=True))
    return out


def split_segments(frames, cuts):
    """Split a list of frames at scene cuts. `cuts` holds the first frame number of each
    new shot. Tracks must not join across a cut, so every segment is filtered alone."""
    cuts = set(cuts)
    segments, current = [], []
    for fr in frames:
        if fr["frame"] in cuts and current:
            segments.append(current)
            current = []
        current.append(fr)
    if current:
        segments.append(current)
    return segments


def merged_config(config):
    """Fill missing post-processing keys with DEFAULTS and check the values."""
    out = {}
    for section, defaults in DEFAULTS.items():
        given = config.get(section, {})
        unknown = set(given) - set(defaults)
        if unknown:
            raise ConfigError("unknown key(s) in %r: %s" % (section, sorted(unknown)))
        out[section] = {**defaults, **given}
    for name in CLASSES:
        if not 0.0 <= out["thresholds"][name] <= 1.0:
            raise ConfigError("threshold for %s must be between 0 and 1" % name)
    ball = out["ball"]
    if ball["min_hits"] < 1 or ball["max_gap_s"] < 0 or ball["max_speed"] <= 0:
        raise ConfigError("ball: min_hits >= 1, max_gap_s >= 0 and max_speed > 0 required")
    if ball["interpolate"] and not ball["track_filter"]:
        raise ConfigError("ball: interpolate needs track_filter, because gaps are filled "
                          "inside ball tracks; set interpolate to false as well")
    if out["player"]["min_track_frames"] < 0:
        raise ConfigError("player: min_track_frames must not be negative")
    return out


def postprocess(frames, config, frame_width, fps, cuts=()):
    """Run the configured steps on raw frames and return new frames.

    `frames` must be in frame order. `max_speed` is in frame widths per second and
    `max_gap_s` in seconds; both are converted with `fps`, so the settings keep their
    meaning when the frame rate changes.
    """
    cfg = merged_config(config)
    if fps <= 0 or frame_width <= 0:
        raise ConfigError("fps and frame_width must be positive")
    ball = cfg["ball"]
    max_step = ball["max_speed"] / fps
    max_gap = int(round(ball["max_gap_s"] * fps))

    out = []
    for segment in split_segments(frames, cuts):
        segment = [{**fr, "objects": apply_thresholds(fr["objects"], cfg["thresholds"])}
                   for fr in segment]
        if cfg["player"]["min_track_frames"] > 0:
            segment = drop_short_player_tracks(segment, cfg["player"]["min_track_frames"],
                                               cfg["player"]["keep_untracked"])
        if ball["track_filter"]:
            candidates = {
                fr["frame"]: [(o["conf"], *o["xyxy"]) for o in fr["objects"]
                              if o["cls"] == "ball"]
                for fr in segment}
            kept = filter_ball(candidates, frame_width, max_step=max_step,
                               min_hits=ball["min_hits"], max_gap=max_gap,
                               interpolate=ball["interpolate"])
            filtered = []
            for fr in segment:
                objects = [o for o in fr["objects"] if o["cls"] != "ball"]
                b = kept.get(fr["frame"])
                if b is not None:
                    objects.append(make_object("ball", b.conf, b.xyxy,
                                               interpolated=b.interpolated))
                filtered.append({**fr, "objects": objects})
            segment = filtered
        out.extend(segment)
    return out


def summary(frames):
    """Counts for the run log: frames, boxes per class, interpolated balls."""
    players = sum(1 for fr in frames for o in fr["objects"] if o["cls"] == "player")
    balls = [o for fr in frames for o in fr["objects"] if o["cls"] == "ball"]
    with_ball = sum(1 for fr in frames if any(o["cls"] == "ball" for o in fr["objects"]))
    return {"frames": len(frames), "player_boxes": players,
            "ball_boxes_detected": sum(1 for o in balls if not o["interpolated"]),
            "ball_boxes_interpolated": sum(1 for o in balls if o["interpolated"]),
            "frames_with_ball": with_ball}
