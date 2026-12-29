"""Counting detections against labels. Standard library only.

Used by evaluate.py. Like postprocess.py it takes plain Python data, so its tests run in
CI without a GPU, weights, images or video.

    preds: {key: [(cls, conf, x1, y1, x2, y2), ...]}
    gts:   {key: [(cls, x1, y1, x2, y2), ...]}

`key` is an image name or a frame number, `cls` is "player" or "ball", boxes are in
pixels. `gts` must have a key for every evaluated image, with an empty list where
nothing is labelled: predictions on keys that `gts` lacks are an error, not silence.

Matching is greedy, most confident prediction first, each label used once. Because a
prediction's match depends only on more confident predictions, the matching made once at
a low confidence is also the matching at every higher threshold. `match_class` therefore
runs once, and `counts_from` reads any threshold off its result.

Three match rules, named in every table that uses them:

    ("iou", 0.5)   box overlap of at least 0.5 (the usual rule)
    ("iou", 0.3)   looser overlap; for a ball of about 8 px an error of 2 px across
                   and 2 px down already gives an IoU near 0.4
    ("centre",)    the centre of the predicted box is at most one object size (the
                   longer side of the labelled box) from the centre of the label; for
                   a ball labelled with one click, where a click that is 1 or 2 px
                   off would otherwise decide the IoU of a 6 px box

Ignore regions (clip only): an unmatched prediction whose centre lies in an ignore
region counts as neither true nor false positive. Used for people who are neither
labelled nor certainly absent, for example staff at the touchline.
"""

GRID = tuple(i / 100 for i in range(5, 96))   # thresholds tried by choose_conf


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area_a + area_b - w * h)


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def centre_inside(box, region):
    x, y = centre(box)
    return region[0] <= x <= region[2] and region[1] <= y <= region[3]


def check_rule(rule):
    rule = tuple(rule)
    if rule == ("centre",):
        return rule
    if len(rule) == 2 and rule[0] == "iou" and 0.0 < rule[1] <= 1.0:
        return rule
    raise ValueError("match rule must be ('iou', threshold) or ('centre',): %r" % (rule,))


def rule_name(rule):
    return "centre within one ball size" if rule[0] == "centre" else "IoU %.2g" % rule[1]


def _best(box, free, rule):
    """Index in `free` of the label that `box` matches, or None."""
    if not free:
        return None
    if rule[0] == "centre":
        cx, cy = centre(box)

        def distance(g):
            gx, gy = centre(g)
            return ((gx - cx) ** 2 + (gy - cy) ** 2) ** 0.5

        k = min(range(len(free)), key=lambda k: distance(free[k]))
        g = free[k]
        return k if distance(g) <= max(g[2] - g[0], g[3] - g[1]) else None
    k = max(range(len(free)), key=lambda k: iou(box, free[k]))
    return k if iou(box, free[k]) >= rule[1] else None


def match_class(preds, gts, cls, rule=("iou", 0.5), ignore=None):
    """Match every prediction of one class. Returns a dict:

        rows:    [(key, conf, outcome, extra)], outcome "tp", "fp" or "ignored";
                 `extra` is whatever the prediction tuple carries after the box
        labels:  number of labelled boxes of the class
        missed:  {key: number of labels left without a prediction} at the lowest
                 confidence present (use counts_from for a threshold)
        matched: [(key, conf)] one entry per label that found a prediction
    """
    rule = check_rule(rule)
    unknown = sorted(str(k) for k in preds if k not in gts)
    if unknown:
        raise ValueError("predictions for %d key(s) without labels, e.g. %s"
                         % (len(unknown), unknown[:3]))
    ignore = ignore or {}
    rows, matched, labels = [], [], 0
    for key, truth in gts.items():
        free = [tuple(g[1:5]) for g in truth if g[0] == cls]
        labels += len(free)
        mine = sorted((p for p in preds.get(key, ()) if p[0] == cls), key=lambda p: -p[1])
        for p in mine:
            box = tuple(p[2:6])
            k = _best(box, free, rule)
            if k is not None:
                free.pop(k)
                rows.append((key, p[1], "tp", tuple(p[6:])))
                matched.append((key, p[1]))
            elif any(centre_inside(box, r) for r in ignore.get(key, ())):
                rows.append((key, p[1], "ignored", tuple(p[6:])))
            else:
                rows.append((key, p[1], "fp", tuple(p[6:])))
    return {"rows": rows, "labels": labels, "matched": matched}


def counts_from(matching, conf):
    """TP, FP, FN, precision, recall and F1 of a `match_class` result at `conf`."""
    tp = sum(1 for r in matching["rows"] if r[2] == "tp" and r[1] >= conf)
    fp = sum(1 for r in matching["rows"] if r[2] == "fp" and r[1] >= conf)
    ignored = sum(1 for r in matching["rows"] if r[2] == "ignored" and r[1] >= conf)
    fn = matching["labels"] - tp
    return {"tp": tp, "fp": fp, "fn": fn, "ignored": ignored,
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0}


def counts_at(preds, gts, cls, conf, rule=("iou", 0.5), ignore=None):
    return counts_from(match_class(preds, gts, cls, rule, ignore), conf)


def choose_conf(matching, grid=GRID):
    """Confidence with the best F1 on the grid; the lowest one if several tie.

    CALL ON VALIDATION ONLY. The grid starts at 0.05 because infer.py saves its raw
    detections at 0.05, so a lower threshold could not be applied to video.
    Returns (conf, counts at conf, [(conf, f1), ...] for the whole grid).
    """
    curve = [(c, counts_from(matching, c)["f1"]) for c in grid]
    best = max(curve, key=lambda cf: (cf[1], -cf[0]))[0]
    return best, counts_from(matching, best), curve


def per_group(preds, gts, cls, conf, group_of, rule=("iou", 0.5)):
    """Counts per group of keys (for example per match). `group_of(key)` names the group."""
    groups = {}
    for key in gts:
        groups.setdefault(group_of(key), []).append(key)
    out = {}
    for name in sorted(groups):
        keys = groups[name]
        sub_gts = {k: gts[k] for k in keys}
        sub_preds = {k: preds[k] for k in keys if k in preds}
        out[name] = {"images": len(keys), **counts_at(sub_preds, sub_gts, cls, conf, rule)}
    return out


# ---------------------------------------------------------------------------
# Labelled clip: false positives and missed balls for each filter step
# ---------------------------------------------------------------------------

BALL_STATES = ("visible", "hidden", "out")


def ball_step_counts(frames, labels, rule=("iou", 0.5)):
    """Ball counts of one filter step on the labelled clip.

    frames: output of postprocess.postprocess (dicts with "frame" and "objects").
    labels: {frame: {"ball_state": "visible" | "hidden" | "out", "ball": box or None}}

    Only labelled frames are counted; every labelled frame must be in `frames`.
    A box on a frame whose ball is hidden or out of view is a false positive, also when
    it is an interpolated box that happens to sit where the hidden ball is: the labels
    cannot tell where a hidden ball is. Interpolated boxes are counted on their own as
    well, so that a table can show what interpolation added.
    """
    rule = check_rule(rule)
    by_frame = {fr["frame"]: fr for fr in frames}
    missing = sorted(f for f in labels if f not in by_frame)
    if missing:
        raise ValueError("labelled frame(s) missing from the detections, e.g. %s"
                         % missing[:3])
    c = {"frames": len(labels), "visible": 0, "hidden": 0, "out": 0,
         "tp": 0, "fp": 0, "missed": 0,
         "fp_wrong_place": 0, "fp_extra_box": 0, "fp_ball_hidden": 0, "fp_ball_out": 0,
         "tp_interpolated": 0, "fp_interpolated": 0, "boxes": 0}
    for f in sorted(labels):
        lab = labels[f]
        state = lab["ball_state"]
        if state not in BALL_STATES:
            raise ValueError("frame %s: unknown ball_state %r" % (f, state))
        if (state == "visible") != (lab.get("ball") is not None):
            raise ValueError("frame %s: a box is needed exactly when the ball is visible" % f)
        c[state] += 1
        balls = sorted((o for o in by_frame[f]["objects"] if o["cls"] == "ball"),
                       key=lambda o: (o["interpolated"], -o["conf"]))
        c["boxes"] += len(balls)
        free = [tuple(lab["ball"])] if state == "visible" else []
        hit, wrong = False, 0
        for o in balls:
            k = _best(tuple(o["xyxy"]), free, rule)
            if k is not None:
                free.pop(k)
                hit = True
                c["tp"] += 1
                c["tp_interpolated"] += o["interpolated"]
            else:
                wrong += 1
                c["fp"] += 1
                c["fp_interpolated"] += o["interpolated"]
        if state == "hidden":
            c["fp_ball_hidden"] += wrong
        elif state == "out":
            c["fp_ball_out"] += wrong
        elif hit:
            c["fp_extra_box"] += wrong      # the ball was found; these are further boxes
        else:
            c["fp_wrong_place"] += wrong
            c["missed"] += 1
    c["precision"] = round(c["tp"] / (c["tp"] + c["fp"]), 4) if c["tp"] + c["fp"] else 0.0
    c["recall"] = round(c["tp"] / c["visible"], 4) if c["visible"] else 0.0
    return c


def player_step_counts(frames, gts, ignore=None, rule=("iou", 0.5)):
    """Player counts of one filter step on the labelled clip (threshold already applied)."""
    preds = {fr["frame"]: [("player", o["conf"], *o["xyxy"]) for o in fr["objects"]
                           if o["cls"] == "player"]
             for fr in frames if fr["frame"] in gts}
    return counts_at(preds, gts, "player", 0.0, rule, ignore)
