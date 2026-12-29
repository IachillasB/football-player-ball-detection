"""Tests for postprocess.py. Standard library only: no GPU, weights or video needed."""
import pytest

import postprocess as pp

W = 1000  # frame width in pixels; max_step 0.03 allows 30 px per frame


def box(x, y, size=10):
    return (x, y, x + size, y + size)


def steady(frames, x0=100, y=100, step=10, conf=0.5):
    return {f: [(conf, *box(x0 + step * f, y))] for f in frames}


def obj(cls, conf, x=0, y=0, track_id=None):
    return pp.make_object(cls, conf, box(x, y), track_id)


def frame(n, objects, fps=25):
    return {"frame": n, "time_s": n / fps, "objects": objects}


# --- ball track filter ---------------------------------------------------------------

def test_steady_ball_is_kept():
    out = pp.filter_ball(steady(range(6)), W)
    assert sorted(out) == list(range(6))
    assert all(not b.interpolated and b.conf == 0.5 for b in out.values())
    assert out[3].xyxy == box(130, 100)


def test_single_frame_false_positive_is_dropped_even_if_more_confident():
    cands = steady(range(6))
    cands[3].append((0.99, *box(800, 600)))
    out = pp.filter_ball(cands, W)
    assert sorted(out) == list(range(6))
    assert out[3].xyxy == box(130, 100)


def test_false_positive_alone_gives_no_ball():
    assert pp.filter_ball({4: [(0.9, *box(500, 500))]}, W) == {}


def test_min_hits_boundary():
    assert pp.filter_ball(steady(range(2)), W, min_hits=3) == {}
    assert sorted(pp.filter_ball(steady(range(3)), W, min_hits=3)) == [0, 1, 2]
    assert sorted(pp.filter_ball(steady(range(2)), W, min_hits=2)) == [0, 1]


def test_short_gap_is_filled_and_marked():
    out = pp.filter_ball(steady([0, 1, 2, 5, 6, 7]), W, max_gap=5)
    assert sorted(out) == list(range(8))
    assert [f for f, b in out.items() if b.interpolated] == [3, 4]
    assert out[3].conf == 0.0 and out[4].conf == 0.0
    assert out[3].xyxy == pytest.approx(box(130, 100))
    assert out[4].xyxy == pytest.approx(box(140, 100))


def test_gap_is_linked_but_not_filled_when_interpolation_is_off():
    out = pp.filter_ball(steady([0, 1, 5, 6]), W, min_hits=4, max_gap=5, interpolate=False)
    assert sorted(out) == [0, 1, 5, 6]   # one track of 4 hits, or min_hits would drop it
    assert not any(b.interpolated for b in out.values())


def test_gap_of_exactly_max_gap_is_filled_and_one_more_is_not():
    filled = pp.filter_ball(steady([0, 1, 2, 6, 7, 8]), W, max_gap=3)
    assert sorted(filled) == list(range(9))
    not_filled = pp.filter_ball(steady([0, 1, 2, 7, 8, 9]), W, max_gap=3)
    assert sorted(not_filled) == [0, 1, 2, 7, 8, 9]
    assert not any(b.interpolated for b in not_filled.values())


def test_impossible_jump_does_not_join_two_tracks():
    cands = steady(range(3))
    cands.update({f: [(0.5, *box(700 + 10 * f, 400))] for f in range(3, 5)})
    out = pp.filter_ball(cands, W, min_hits=3)
    assert sorted(out) == [0, 1, 2]       # the second piece has 2 hits and stays alone
    joined = pp.filter_ball(cands, W, min_hits=3, max_step=1.0)
    assert sorted(joined) == [0, 1, 2, 3, 4]


def test_allowed_step_grows_with_the_gap():
    # 50 px over 2 frames is 25 px per frame: allowed at 30 px per frame.
    cands = {0: [(0.5, *box(100, 100))], 1: [(0.5, *box(110, 100))],
             3: [(0.5, *box(160, 100))]}
    assert sorted(pp.filter_ball(cands, W, min_hits=3)) == [0, 1, 2, 3]


def test_one_ball_per_frame_and_the_stronger_track_wins():
    cands = steady(range(5), conf=0.4)
    for f in range(5):
        cands[f].append((0.8, *box(600 + 10 * f, 500)))
    out = pp.filter_ball(cands, W)
    assert sorted(out) == list(range(5))
    assert all(b.conf == 0.8 for b in out.values())


def test_no_interpolation_into_a_frame_owned_by_another_track():
    # Weak track at frames 0, 1, 2 and 4; strong track covers 2..6 elsewhere.
    cands = {f: [(0.3, *box(100 + 10 * f, 100))] for f in (0, 1, 2, 4)}
    for f in range(2, 7):
        cands.setdefault(f, []).append((0.9, *box(600, 500)))
    out = pp.filter_ball(cands, W)
    assert out[3].xyxy == box(600, 500) and not out[3].interpolated
    assert out[0].conf == 0.3 and out[4].conf == 0.9


def test_interpolation_never_overwrites_frames_of_a_stronger_track():
    # Weak track at 0, 1, 2 and 6, 7, 8: it owns both ends of the gap 2..6. A stronger
    # track elsewhere owns frames 3, 4 and 5, and must keep them.
    cands = {f: [(0.3, *box(100 + 10 * f, 100))] for f in (0, 1, 2, 6, 7, 8)}
    for f in (3, 4, 5):
        cands[f] = [(0.9, *box(600, 500))]
    out = pp.filter_ball(cands, W)
    assert sorted(out) == list(range(9))
    assert [out[f].xyxy for f in (3, 4, 5)] == [box(600, 500)] * 3
    assert not any(b.interpolated for b in out.values())


def test_no_interpolation_towards_a_gap_end_lost_to_a_stronger_track():
    # Weak track at 0, 1, 2 and 5. A stronger track elsewhere owns 5, 6 and 7, so the
    # weak box of frame 5 is not output. Frames 3 and 4 are free, but filling them would
    # draw a line towards a box that was rejected.
    cands = {f: [(0.3, *box(100 + 10 * f, 100))] for f in (0, 1, 2, 5)}
    for f in (5, 6, 7):
        cands.setdefault(f, []).append((0.9, *box(600, 500)))
    out = pp.filter_ball(cands, W)
    assert sorted(out) == [0, 1, 2, 5, 6, 7]
    assert out[5].xyxy == box(600, 500)
    assert not any(b.interpolated for b in out.values())


def test_two_boxes_on_one_object_in_a_frame_count_as_one_hit():
    # A false positive seen in 2 frames, with a doubled box each time. One track may
    # take one candidate per frame, so no track reaches 3 hits.
    cands = {f: [(0.6, *box(500, 500)), (0.5, *box(502, 501))] for f in (0, 1)}
    assert pp.filter_ball(cands, W, min_hits=3) == {}
    single_then_double = {0: [(0.6, *box(500, 500))],
                          1: [(0.6, *box(500, 500)), (0.5, *box(502, 501))]}
    assert pp.filter_ball(single_then_double, W, min_hits=3) == {}
    # Seen in 3 frames it is a track, and still only one ball per frame comes out.
    cands[2] = [(0.6, *box(500, 500)), (0.5, *box(502, 501))]
    out = pp.filter_ball(cands, W, min_hits=3)
    assert sorted(out) == [0, 1, 2] and all(b.conf == 0.6 for b in out.values())


def test_empty_input():
    assert pp.filter_ball({}, W) == {}
    assert pp.filter_ball({0: [], 1: []}, W) == {}
    assert pp.postprocess([], {}, W, 25) == []


def test_input_is_not_modified():
    cands = steady(range(4))
    before = {f: list(v) for f, v in cands.items()}
    pp.filter_ball(cands, W)
    assert cands == before


# --- classes and thresholds ----------------------------------------------------------

def test_class_map_is_configurable_and_unlisted_classes_are_dropped():
    coco = pp.parse_class_map({"0": "player", "32": "ball"})
    raw = [(0, 0.9, 1, 2, 3, 4), (32, 0.4, 5, 6, 7, 8), (56, 0.8, 0, 0, 9, 9)]
    assert [o["cls"] for o in pp.map_classes(raw, coco)] == ["player", "ball"]
    trained = pp.parse_class_map({"0": "ball", "1": "player"})
    assert [o["cls"] for o in pp.map_classes(raw, trained)] == ["ball"]
    first = pp.map_classes(raw, coco)[0]
    assert first == {"cls": "player", "conf": 0.9, "xyxy": [1.0, 2.0, 3.0, 4.0],
                     "track_id": None, "interpolated": False}


def test_class_map_rejects_unknown_names_and_empty_maps():
    with pytest.raises(pp.ConfigError):
        pp.parse_class_map({"0": "referee"})
    with pytest.raises(pp.ConfigError):
        pp.parse_class_map({})


def test_thresholds_are_separate_per_class():
    objects = [obj("player", 0.30), obj("player", 0.50), obj("ball", 0.10), obj("ball", 0.30)]
    kept = pp.apply_thresholds(objects, {"player": 0.4, "ball": 0.2})
    assert [(o["cls"], o["conf"]) for o in kept] == [("player", 0.5), ("ball", 0.3)]
    kept = pp.apply_thresholds(objects, {"player": 0.3, "ball": 0.3})   # equal is kept
    assert len(kept) == 3


# --- players -------------------------------------------------------------------------

def test_short_player_tracks_and_untracked_boxes_are_dropped():
    frames = [frame(n, [obj("player", 0.9, track_id=1)]) for n in range(3)]
    frames[1]["objects"] += [obj("player", 0.9, 300, track_id=2), obj("player", 0.9, 500),
                             obj("ball", 0.9, 700)]
    out = pp.drop_short_player_tracks(frames, 3)
    assert [[o["track_id"] for o in fr["objects"]] for fr in out] == [[1], [1, None], [1]]
    assert out[1]["objects"][1]["cls"] == "ball"       # other classes pass through
    kept = pp.drop_short_player_tracks(frames, 3, keep_untracked=True)
    assert len(kept[1]["objects"]) == 3
    assert len(frames[1]["objects"]) == 4              # input is not modified


# --- whole chain ---------------------------------------------------------------------

def clip():
    """8 frames at 25 fps: a ball missing in frames 3 and 4, a one-frame false ball,
    a weak ball below threshold, a long player track and a 2-frame player track."""
    frames = []
    for n in range(8):
        objects = [obj("player", 0.9, 400, 400, track_id=1)]
        if n not in (3, 4):
            objects.append(obj("ball", 0.5, 100 + 10 * n, 100))
        frames.append(frame(n, objects))
    frames[2]["objects"].append(obj("ball", 0.95, 800, 600))
    frames[5]["objects"].append(obj("ball", 0.10, 105, 300))
    frames[5]["objects"].append(obj("player", 0.6, 600, 400, track_id=2))
    frames[6]["objects"].append(obj("player", 0.6, 600, 400, track_id=2))
    return frames


CONFIG = {"thresholds": {"player": 0.25, "ball": 0.2},
          "player": {"min_track_frames": 3},
          "ball": {"max_speed": 0.75, "min_hits": 3, "max_gap_s": 0.2}}


def test_chain_removes_false_positives_and_fills_the_gap():
    out = pp.postprocess(clip(), CONFIG, W, 25)
    assert [fr["frame"] for fr in out] == list(range(8))
    balls = [[o for o in fr["objects"] if o["cls"] == "ball"] for fr in out]
    assert [len(b) for b in balls] == [1] * 8
    assert [b[0]["interpolated"] for b in balls] == [False] * 3 + [True] * 2 + [False] * 3
    assert balls[2][0]["xyxy"] == [120.0, 100.0, 130.0, 110.0]
    players = [[o["track_id"] for o in fr["objects"] if o["cls"] == "player"] for fr in out]
    assert players == [[1]] * 8
    assert pp.summary(out) == {"frames": 8, "player_boxes": 8, "ball_boxes_detected": 6,
                               "ball_boxes_interpolated": 2, "frames_with_ball": 8}


def test_each_step_can_be_switched_off():
    thresholds_only = {**CONFIG, "player": {"min_track_frames": 0},
                       "ball": {"track_filter": False, "interpolate": False}}
    out = pp.postprocess(clip(), thresholds_only, W, 25)
    assert pp.summary(out)["ball_boxes_detected"] == 7      # only the 0.10 ball is gone
    assert pp.summary(out)["player_boxes"] == 10

    no_fill = {**CONFIG, "ball": {**CONFIG["ball"], "interpolate": False}}
    out = pp.postprocess(clip(), no_fill, W, 25)
    assert pp.summary(out)["ball_boxes_interpolated"] == 0
    assert pp.summary(out)["ball_boxes_detected"] == 6


def test_settings_in_seconds_follow_the_frame_rate():
    # 10 px per frame is 0.25 widths/s at 25 fps and 0.5 widths/s at 50 fps.
    slow = {**CONFIG, "ball": {"max_speed": 0.3, "min_hits": 3, "max_gap_s": 0.2}}
    assert pp.summary(pp.postprocess(clip(), slow, W, 25))["ball_boxes_detected"] == 6
    assert pp.summary(pp.postprocess(clip(), slow, W, 50))["ball_boxes_detected"] == 0
    # 0.04 s is one frame at 25 fps: the two-frame gap is no longer bridged.
    short = {**CONFIG, "ball": {"max_speed": 0.75, "min_hits": 3, "max_gap_s": 0.04}}
    assert pp.summary(pp.postprocess(clip(), short, W, 25))["ball_boxes_interpolated"] == 0
    # The clip has a gap of 2 frames. 0.1 s is 5 frames at 50 fps and 1 frame at 10 fps.
    # (max_speed 5 keeps the distance gate open at every frame rate used here.)
    gap = {**CONFIG, "ball": {"max_speed": 5, "min_hits": 3, "max_gap_s": 0.1}}
    assert pp.summary(pp.postprocess(clip(), gap, W, 50))["ball_boxes_interpolated"] == 2
    assert pp.summary(pp.postprocess(clip(), gap, W, 10))["ball_boxes_interpolated"] == 0
    assert pp.summary(pp.postprocess(clip(), gap, W, 10))["ball_boxes_detected"] == 6


def test_tracks_do_not_join_across_a_scene_cut():
    frames = [frame(n, [obj("ball", 0.5, 100 + 10 * n, 100)]) for n in range(4)]
    cfg = {"ball": {"min_hits": 3}, "player": {"min_track_frames": 0}}
    assert pp.summary(pp.postprocess(frames, cfg, W, 25))["ball_boxes_detected"] == 4
    assert pp.summary(pp.postprocess(frames, cfg, W, 25, cuts=[2]))["ball_boxes_detected"] == 0
    segments = pp.split_segments(frames, [0, 2])
    assert [[fr["frame"] for fr in s] for s in segments] == [[0, 1], [2, 3]]


def test_bad_settings_are_rejected():
    # Interpolation is part of the track filter: asking for it alone is an error and
    # not a silent no-op, so a before/after row cannot be mislabelled.
    with pytest.raises(pp.ConfigError, match="interpolate needs track_filter"):
        pp.postprocess([], {"ball": {"track_filter": False}}, W, 25)
    for bad in ({"ball": {"min_hits": 0}}, {"thresholds": {"ball": 1.5}},
                {"ball": {"max_sped": 1}}, {"player": {"min_track_frames": -1}}):
        with pytest.raises(pp.ConfigError):
            pp.postprocess([], bad, W, 25)
    with pytest.raises(pp.ConfigError):
        pp.postprocess([], {}, W, 0)
