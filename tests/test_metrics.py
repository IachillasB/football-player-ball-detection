"""Tests of the counting in metrics.py. Standard library only."""
import random

import pytest

import metrics as mt


def box(x, y, size=10):
    return (x, y, x + size, y + size)


def test_iou_of_known_boxes():
    assert mt.iou(box(0, 0), box(0, 0)) == 1.0
    assert mt.iou(box(0, 0), box(10, 0)) == 0.0            # touching edges do not overlap
    assert mt.iou(box(0, 0), box(5, 0)) == pytest.approx(50 / 150)
    assert mt.iou((0, 0, 0, 0), box(0, 0)) == 0.0


def test_a_small_shift_of_a_small_ball_fails_iou_05_but_passes_the_looser_rules():
    truth = {"a": [("ball", 100, 100, 108, 108)]}
    preds = {"a": [("ball", 0.9, 102, 102, 110, 110)]}     # 2 px across and 2 px down
    assert mt.counts_at(preds, truth, "ball", 0.5, ("iou", 0.5))["tp"] == 0
    assert mt.counts_at(preds, truth, "ball", 0.5, ("iou", 0.3))["tp"] == 1
    assert mt.counts_at(preds, truth, "ball", 0.5, ("centre",))["tp"] == 1


def test_counts_precision_recall_and_f1():
    truth = {"a": [("ball", *box(0, 0)), ("player", *box(50, 50, 40))],
             "b": [("ball", *box(0, 0))],
             "c": []}
    preds = {"a": [("ball", 0.9, *box(0, 0)), ("ball", 0.8, *box(200, 200)),
                   ("player", 0.9, *box(50, 50, 40))],
             "c": [("ball", 0.7, *box(5, 5))]}
    c = mt.counts_at(preds, truth, "ball", 0.5)
    assert (c["tp"], c["fp"], c["fn"]) == (1, 2, 1)
    assert c["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert c["recall"] == 0.5
    assert c["f1"] == pytest.approx(2 / 5)
    # the threshold removes the weaker false positives
    assert mt.counts_at(preds, truth, "ball", 0.85)["fp"] == 0
    # classes are counted apart
    assert mt.counts_at(preds, truth, "player", 0.5)["tp"] == 1


def test_one_label_is_matched_once_and_by_the_most_confident_box():
    truth = {"a": [("ball", *box(0, 0))]}
    preds = {"a": [("ball", 0.6, *box(0, 0)), ("ball", 0.9, *box(1, 0))]}
    m = mt.match_class(preds, truth, "ball")
    assert sorted((r[1], r[2]) for r in m["rows"]) == [(0.6, "fp"), (0.9, "tp")]


def test_an_image_without_labels_must_still_be_listed():
    with pytest.raises(ValueError):
        mt.match_class({"x": [("ball", 0.9, *box(0, 0))]}, {}, "ball")


def test_ignore_regions_remove_unmatched_boxes_from_both_counts():
    truth = {"a": [("player", *box(0, 0, 40))]}
    preds = {"a": [("player", 0.9, *box(0, 0, 40)), ("player", 0.8, *box(100, 100, 40)),
                   ("player", 0.7, *box(300, 300, 40))]}
    c = mt.counts_at(preds, truth, "player", 0.5, ignore={"a": [(90, 90, 160, 160)]})
    assert (c["tp"], c["fp"], c["ignored"]) == (1, 1, 1)


def direct_counts(preds, gts, cls, conf, min_iou=0.5):
    """The plain version: filter by confidence first, then match. Reference for the
    one-pass matching that metrics.py reads all thresholds from."""
    tp = fp = fn = 0
    for key, truth in gts.items():
        free = [g[1:] for g in truth if g[0] == cls]
        boxes = sorted((p for p in preds.get(key, []) if p[0] == cls and p[1] >= conf),
                       key=lambda p: -p[1])
        for p in boxes:
            best = max(free, key=lambda g: mt.iou(p[2:6], g), default=None)
            if best is not None and mt.iou(p[2:6], best) >= min_iou:
                free.remove(best)
                tp += 1
            else:
                fp += 1
        fn += len(free)
    return tp, fp, fn


def random_case(seed):
    rng = random.Random(seed)
    gts, preds = {}, {}
    for key in range(30):
        gts[key] = [(rng.choice(["ball", "player"]), *box(rng.randint(0, 80), rng.randint(0, 80)))
                    for _ in range(rng.randint(0, 4))]
        preds[key] = [(rng.choice(["ball", "player"]), round(rng.random(), 2),
                       *box(rng.randint(0, 80), rng.randint(0, 80)))
                      for _ in range(rng.randint(0, 6))]
    return preds, gts


def test_one_matching_gives_the_same_counts_as_matching_again_at_every_threshold():
    for seed in range(5):
        preds, gts = random_case(seed)
        for cls in ("ball", "player"):
            matching = mt.match_class(preds, gts, cls)
            for conf in (0.0, 0.05, 0.3, 0.5, 0.77, 0.95):
                c = mt.counts_from(matching, conf)
                assert (c["tp"], c["fp"], c["fn"]) == direct_counts(preds, gts, cls, conf)


def test_choose_conf_finds_the_threshold_that_separates_true_from_false():
    truth = {k: [("ball", *box(0, 0))] for k in range(10)}
    preds = {k: [("ball", 0.60 + k / 100, *box(0, 0)), ("ball", 0.20 + k / 100, *box(50, 50))]
             for k in range(10)}
    conf, counts, curve = mt.choose_conf(mt.match_class(preds, truth, "ball"))
    assert 0.29 < conf <= 0.60 and counts["f1"] == 1.0
    assert conf == 0.3                       # the lowest of the tied thresholds
    assert len(curve) == len(mt.GRID) and min(mt.GRID) == 0.05


def test_per_group_splits_the_counts_by_match():
    truth = {"m1_0": [("ball", *box(0, 0))], "m1_1": [("ball", *box(0, 0))],
             "m2_0": [("ball", *box(0, 0))]}
    preds = {"m1_0": [("ball", 0.9, *box(0, 0))], "m2_0": [("ball", 0.9, *box(60, 60))]}
    out = mt.per_group(preds, truth, "ball", 0.5, lambda key: key.split("_")[0])
    assert (out["m1"]["images"], out["m1"]["tp"], out["m1"]["fn"]) == (2, 1, 1)
    assert (out["m2"]["tp"], out["m2"]["fp"], out["m2"]["fn"]) == (0, 1, 1)


def bad_rule():
    mt.check_rule(("iou", 0))


def test_unknown_match_rules_are_rejected():
    with pytest.raises(ValueError):
        bad_rule()
    with pytest.raises(ValueError):
        mt.check_rule(("distance", 5))


# --- the labelled clip -------------------------------------------------------

def ball_obj(x, y, conf=0.8, interpolated=False):
    return {"cls": "ball", "conf": 0.0 if interpolated else conf, "xyxy": list(box(x, y)),
            "track_id": None, "interpolated": interpolated}


def frame(n, *objects):
    return {"frame": n, "time_s": n / 25, "objects": list(objects)}


def test_ball_counts_on_a_clip_split_false_positives_by_cause():
    labels = {
        0: {"ball_state": "visible", "ball": box(100, 100)},
        1: {"ball_state": "visible", "ball": box(110, 100)},
        2: {"ball_state": "visible", "ball": box(120, 100)},
        3: {"ball_state": "hidden", "ball": None},
        4: {"ball_state": "out", "ball": None},
        5: {"ball_state": "visible", "ball": box(150, 100)},
    }
    frames = [
        frame(0, ball_obj(100, 100)),                              # found
        frame(1, ball_obj(110, 100), ball_obj(400, 400, 0.3)),     # found, plus a second box
        frame(2, ball_obj(400, 400)),                              # wrong place, ball missed
        frame(3, ball_obj(130, 100, interpolated=True)),           # box while the ball is hidden
        frame(4, ball_obj(140, 100)),                              # box while the ball is out
        frame(5),                                                  # missed, no box
        frame(6, ball_obj(0, 0)),                                  # not labelled: not counted
    ]
    c = mt.ball_step_counts(frames, labels)
    assert (c["frames"], c["visible"], c["hidden"], c["out"]) == (6, 4, 1, 1)
    assert (c["tp"], c["fp"], c["missed"]) == (2, 4, 2)
    assert (c["fp_extra_box"], c["fp_wrong_place"], c["fp_ball_hidden"], c["fp_ball_out"]) \
        == (1, 1, 1, 1)
    assert (c["tp_interpolated"], c["fp_interpolated"]) == (0, 1)
    assert c["precision"] == pytest.approx(2 / 6, abs=1e-4) and c["recall"] == 0.5


def test_an_interpolated_box_on_a_visible_ball_counts_as_found_and_is_marked():
    labels = {0: {"ball_state": "visible", "ball": box(100, 100)}}
    c = mt.ball_step_counts([frame(0, ball_obj(101, 100, interpolated=True))], labels)
    assert (c["tp"], c["tp_interpolated"], c["missed"]) == (1, 1, 0)


def test_clip_labels_must_be_consistent_and_covered():
    with pytest.raises(ValueError):       # visible without a box
        mt.ball_step_counts([frame(0)], {0: {"ball_state": "visible", "ball": None}})
    with pytest.raises(ValueError):       # hidden with a box
        mt.ball_step_counts([frame(0)], {0: {"ball_state": "hidden", "ball": box(0, 0)}})
    with pytest.raises(ValueError):       # labelled frame without detections record
        mt.ball_step_counts([frame(0)], {1: {"ball_state": "out", "ball": None}})
    with pytest.raises(ValueError):
        mt.ball_step_counts([frame(0)], {0: {"ball_state": "maybe", "ball": None}})


def test_player_counts_on_a_clip_use_only_labelled_frames():
    gts = {0: [("player", 0, 0, 40, 80)]}
    frames = [frame(0, {"cls": "player", "conf": 0.9, "xyxy": [0, 0, 40, 80],
                        "track_id": 1, "interpolated": False}),
              frame(1, {"cls": "player", "conf": 0.9, "xyxy": [0, 0, 40, 80],
                        "track_id": 1, "interpolated": False})]
    c = mt.player_step_counts(frames, gts)
    assert (c["tp"], c["fp"], c["fn"]) == (1, 0, 0)


def test_the_centre_rule_allows_one_ball_size_and_no_more():
    truth = {"a": [("ball", 100, 100, 106, 106)]}                 # 6 px ball, centre 103
    near = {"a": [("ball", 0.9, 104, 98, 114, 108)]}             # centre 109: 6 px away
    far = {"a": [("ball", 0.9, 105, 98, 115, 108)]}              # centre 110: 7 px away
    assert mt.counts_at(near, truth, "ball", 0.5, ("centre",))["tp"] == 1
    assert mt.counts_at(far, truth, "ball", 0.5, ("centre",))["tp"] == 0
