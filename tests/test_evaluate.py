"""Tests of evaluate.py that need no GPU, weights, images or video.

Everything that touches Ultralytics is replaced by a stand-in, so what is tested is the
part that must not go wrong: which split is read when, the one-time guard on the test
set, and the counting on the labelled clip.
"""
import json
import os
from pathlib import Path

import pytest

import evaluate as ev
import postprocess as pp

DETECT = {"imgsz": 640, "iou": 0.7, "max_det": 300, "agnostic_nms": False, "precision": 32}


def eval_config(tmp_path, **extra):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights-v1")
    return ev.check_eval_config({
        "data": "configs/h250.yaml", "detect": dict(DETECT),
        "thresholds_file": str(tmp_path / "thresholds.json"),
        "val_out": str(tmp_path / "val-run"), "test_out": str(tmp_path / "test-run"),
        "models": {"final": {"weights": str(weights), "class_map": {"0": "ball", "1": "player"},
                             "ap_data": "configs/h250.yaml"}},
        **extra})


# --- configuration -----------------------------------------------------------

def test_the_shipped_config_loads_and_leaves_nothing_to_defaults():
    cfg = ev.load_eval_config(Path(ev.ROOT) / "configs" / "eval.json")
    for m in cfg["models"].values():
        assert set(m["detect"]) == set(ev.DETECT_KEYS)
    assert cfg["predict_conf"] <= 0.05 and cfg["ap_conf"] == 0.001


def test_detection_settings_must_all_be_given():
    for missing in ev.DETECT_KEYS:
        detect = {k: v for k, v in DETECT.items() if k != missing}
        with pytest.raises(ev.EvalError):
            ev.check_eval_config({"data": "d.yaml", "detect": detect, "models": {
                "m": {"weights": "w.pt", "class_map": {"0": "ball", "1": "player"}}}})


def test_bad_configs_are_rejected():
    model = {"weights": "w.pt", "class_map": {"0": "ball", "1": "player"}}
    good = {"data": "d.yaml", "detect": dict(DETECT), "models": {"m": model}}
    ev.check_eval_config(good)
    bad = [
        {**good, "treshold": 1},
        {**good, "models": {}},
        {**good, "models": {"m": {"weights": "w.pt"}}},
        {**good, "models": {"m": {**model, "class_map": {"0": "ball"}}}},      # no player
        {**good, "models": {"m": {**model, "detect": {"conf": 0.3}}}},
        {**good, "models": {"a b": model}},
        {**good, "predict_conf": 0.2},          # above the lowest threshold that is tried
        {**good, "detect": {**DETECT, "nms": True}},
    ]
    for config in bad:
        with pytest.raises(ev.EvalError):
            ev.check_eval_config(config)


def test_a_model_can_override_the_image_size_only_for_itself():
    cfg = ev.check_eval_config({"data": "d.yaml", "detect": dict(DETECT), "models": {
        "a": {"weights": "a.pt", "class_map": {"0": "ball", "1": "player"}},
        "b": {"weights": "b.pt", "class_map": {"0": "ball", "1": "player"},
              "detect": {"imgsz": 960}}}})
    assert cfg["models"]["a"]["detect"]["imgsz"] == 640
    assert cfg["models"]["b"]["detect"] == {**DETECT, "imgsz": 960}


# --- labels ------------------------------------------------------------------

def test_yolo_labels_become_pixel_boxes(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("%d %s %s %s %s\n%d %s %s %s %s\n" % (0, 0.5, 0.5, 0.1, 0.2, 1, 0.25, 0.25, 0.5, 0.5))
    boxes = ev.read_yolo_labels(str(f), 200, 100, {0: "ball", 1: "player"})
    assert boxes[0] == ("ball", pytest.approx(90), pytest.approx(40), pytest.approx(110),
                        pytest.approx(60))
    assert boxes[1] == ("player", 0.0, 0.0, 100.0, 50.0)
    assert ev.read_yolo_labels(str(tmp_path / "none.txt"), 200, 100, {0: "ball"}) == []


def test_a_label_class_outside_the_data_config_is_an_error(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("%d %s %s %s %s\n" % (7, 0.5, 0.5, 0.1, 0.2))
    with pytest.raises(ev.EvalError):
        ev.read_yolo_labels(str(f), 200, 100, {0: "ball", 1: "player"})


def test_label_folder_and_match_id():
    assert ev.labels_dir_of(os.path.join("x", "images", "valid", "images")) \
        == os.path.join("x", "images", "valid", "labels")
    with pytest.raises(ev.EvalError):
        ev.labels_dir_of(os.path.join("x", "pictures"))
    assert ev.match_id("league_2015_A1-1B_12") == "league_2015_A1-1B"
    assert ev.match_id("league_2015_A1-1B_12_3") == "league_2015_A1-1B"


def test_outputs_never_hold_a_machine_path():
    assert ev.rel(os.path.join(ev.ROOT, "runs", "r1", "best.pt")) == "runs/r1/best.pt"
    assert ev.rel(os.path.join(os.path.dirname(ev.ROOT), "elsewhere", "best.pt")) == "best.pt"


# --- the test set is used once -----------------------------------------------

def thresholds_for(cfg):
    m = cfg["models"]["final"]
    return {"final": {"player": 0.3, "ball": 0.2, "weights_sha256": ev.sha256(m["weights"]),
                      "detect": m["detect"], "end2end": False}}


def test_ready_check_catches_changed_weights_settings_and_missing_thresholds(tmp_path):
    cfg = eval_config(tmp_path)
    good = thresholds_for(cfg)
    assert ev.check_ready_for_test(cfg, good) == []
    assert ev.check_ready_for_test(cfg, {})                              # no thresholds
    Path(cfg["models"]["final"]["weights"]).write_bytes(b"weights-v2")   # retrained
    assert "hash differs" in ev.check_ready_for_test(cfg, good)[0]
    Path(cfg["models"]["final"]["weights"]).write_bytes(b"weights-v1")
    other = eval_config(tmp_path, detect={**DETECT, "iou": 0.5})         # other NMS setting
    assert "settings differ" in ev.check_ready_for_test(other, good)[0]
    broken = {"final": {**good["final"], "ball": None}}
    assert "no ball threshold" in ev.check_ready_for_test(cfg, broken)[0]


def test_a_second_test_run_is_refused_and_a_justified_one_keeps_the_first(tmp_path):
    base = str(tmp_path / "test-run")
    first = ev.claim_test_run(base, {"git_commit": "abc"})
    assert first == base
    started = json.loads((tmp_path / "test-run" / "STARTED.json").read_text())
    assert started["run_number"] == 1 and started["rerun_reason"] is None
    with pytest.raises(ev.EvalError):
        ev.claim_test_run(base, {"git_commit": "abc"})
    with pytest.raises(ev.EvalError):
        ev.claim_test_run(base, {"git_commit": "abc"}, rerun_reason="   ")
    second = ev.claim_test_run(base, {"git_commit": "def"}, rerun_reason="crash in run 1")
    assert second == base + "-2"
    again = json.loads((tmp_path / "test-run-2" / "STARTED.json").read_text())
    assert again["earlier_runs"] == ["test-run"] and again["rerun_reason"] == "crash in run 1"
    assert (tmp_path / "test-run" / "STARTED.json").exists()             # first one kept
    third = ev.claim_test_run(base, {}, rerun_reason="again")
    assert third == base + "-3"


class Recorder:
    """Stand-ins for everything in evaluate.py that needs Ultralytics or git."""
    def __init__(self, monkeypatch, tmp_path, dirty=(), committed=True):
        self.calls = []
        self.tmp = tmp_path
        val = tmp_path / "data" / "valid" / "images"
        test = tmp_path / "data" / "test" / "images"
        monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", list(dirty)))
        monkeypatch.setattr(ev, "git", lambda *a, **k: "thresholds.json" if committed else "")
        monkeypatch.setattr(ev, "split_folders", lambda data: (
            {"val": str(val), "test": str(test)}, {0: "ball", 1: "player"}))
        monkeypatch.setattr(ev, "load_model", lambda w: (
            "model", {"end2end": False, "head": "ordinary head followed by NMS"}))
        monkeypatch.setattr(ev, "environment", lambda device: {"device": "cpu"})
        monkeypatch.setattr(ev, "predict_folder", self.predict)
        monkeypatch.setattr(ev, "load_split_labels", self.labels)
        monkeypatch.setattr(ev, "average_precision", self.ap)

    def predict(self, model, folder, class_map, detect, conf, batch, device):
        split = {"valid": "val"}.get(Path(folder).parent.name, Path(folder).parent.name)
        started = (self.tmp / "test-run" / "STARTED.json").exists()
        self.calls.append(("predict", split, started))
        preds = {"m1_%d" % k: [("ball", 0.60 + k / 100, 0, 0, 10, 10),
                               ("ball", 0.20, 50, 50, 60, 60),
                               ("player", 0.9, 100, 100, 140, 180)] for k in range(4)}
        return preds, {k: (640, 360) for k in preds}

    def labels(self, folder, sizes, names):
        return {k: [("ball", 0, 0, 10, 10), ("player", 100, 100, 140, 180)] for k in sizes}

    def ap(self, model, data, split, detect, conf, batch, device, classes, workdir):
        self.calls.append(("ap", split, conf, detect["iou"], detect["max_det"]))
        return {"0": {"label_name": "ball", "ap50": 0.5, "ap50_95": 0.2}}


def test_val_reads_only_validation_and_writes_thresholds_with_the_weights_hash(
        monkeypatch, tmp_path):
    rec = Recorder(monkeypatch, tmp_path)
    cfg = eval_config(tmp_path)
    report = ev.run_val(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    assert {c[1] for c in rec.calls} == {"val"}
    t = json.loads((tmp_path / "thresholds.json").read_text())["final"]
    assert 0.2 < t["ball"] <= 0.6 and t["weights_sha256"] == ev.sha256(cfg["models"]["final"]["weights"])
    assert t["detect"] == DETECT and t["end2end"] is False
    counts = report["models"]["final"]["counts_at_chosen_thresholds"]
    assert counts["ball"]["IoU 0.5"]["f1"] == 1.0 and counts["ball"]["labels"] == 4
    assert counts["ball"]["per_match_IoU_0.5"]["m1"]["images"] == 4
    assert ("ap", "val", 0.001, 0.7, 300) in rec.calls
    assert (tmp_path / "val-run" / "val_result.json").exists()


def ready(monkeypatch, tmp_path, **kwargs):
    rec = Recorder(monkeypatch, tmp_path, **kwargs)
    cfg = eval_config(tmp_path)
    ev.write_json(cfg["thresholds_file"], thresholds_for(cfg))
    return rec, cfg


def test_the_test_run_records_itself_before_reading_and_cannot_be_repeated(
        monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)
    report = ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    assert rec.calls[0] == ("predict", "test", True)        # STARTED.json was already there
    assert {c[1] for c in rec.calls} == {"test"}
    out = tmp_path / "test-run"
    result = json.loads((out / "test_result.json").read_text())
    final = result["models"]["final"]
    assert result["git_commit"] == "c0ffee" and "finished_utc" in result
    assert final["counts_at_validation_thresholds"]["ball"]["threshold"] == 0.2
    assert final["counts_at_validation_thresholds"]["ball"]["IoU 0.5"]["fp"] == 4
    assert final["ap"]["0"]["ap50"] == 0.5
    lines = (out / final["prediction_files"][0]).read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["image"] == "m1_0"
    assert report["thresholds"]["final"]["player"] == 0.3

    before = len(rec.calls)
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    assert "already been used" in str(e.value) and len(rec.calls) == before
    ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"), rerun_reason="bug X")
    assert (tmp_path / "test-run-2" / "test_result.json").exists()
    assert (out / "test_result.json").exists()


def test_a_crashed_test_run_still_counts_as_the_one_run(monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)

    def crash(*args):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(ev, "predict_folder", crash)
    with pytest.raises(RuntimeError):
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    assert (tmp_path / "test-run" / "STARTED.json").exists()
    with pytest.raises(ev.EvalError):
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))


@pytest.mark.parametrize("case", ["dirty", "uncommitted", "no_thresholds", "weights_changed"])
def test_the_test_run_does_not_start_unless_everything_is_fixed(monkeypatch, tmp_path, case):
    rec, cfg = ready(monkeypatch, tmp_path, dirty=["evaluate.py"] if case == "dirty" else (),
                     committed=case != "uncommitted")
    if case == "no_thresholds":
        os.remove(cfg["thresholds_file"])
    if case == "weights_changed":
        Path(cfg["models"]["final"]["weights"]).write_bytes(b"other")
    with pytest.raises(ev.EvalError):
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    assert rec.calls == [] and not (tmp_path / "test-run").exists()


def test_only_the_test_command_can_reach_the_test_folder():
    """run_val and the clip code never name the test split."""
    import inspect
    for fn in (ev.run_val, ev.run_clip, ev.score_clip, ev.sensitivity):
        assert '"test"' not in inspect.getsource(fn)


# --- the labelled clip -------------------------------------------------------

def obj(cls, conf, xyxy, track_id=None):
    return pp.make_object(cls, conf, xyxy, track_id=track_id)


def synthetic_clip():
    """12 frames. The ball moves 10 px per frame and is undetected in frames 5 and 6
    (hidden in 6). One strong false ball in frame 3, a weak steady one all along.
    One tracked player in every frame and a one-frame false player in frame 2."""
    raw, labels = [], []
    for n in range(12):
        objects = [obj("player", 0.9, (400, 100, 440, 200), track_id=1),
                   obj("ball", 0.12, (900, 300, 910, 310))]
        if n not in (5, 6):
            objects.append(obj("ball", 0.6, (100 + 10 * n, 100, 110 + 10 * n, 110)))
        if n == 3:
            objects.append(obj("ball", 0.9, (700, 250, 710, 260)))
        if n == 2:
            objects.append(obj("player", 0.5, (600, 100, 640, 200), track_id=7))
        raw.append({"frame": 50 + n, "time_s": (50 + n) / 25, "objects": objects})
        state = "hidden" if n == 6 else "visible"
        labels.append({"frame": 50 + n, "ball_state": state, "referees_done": True,
                       "ball": [100 + 10 * n, 100, 110 + 10 * n, 110] if state == "visible" else None,
                       "referees": [], "ignore": []})
    meta = {"width": 1280, "analysed_width": 1280, "fps": 25.0, "cuts": [], "roi": None}
    return raw, labels, meta


CLIP_CONFIG = {"thresholds": {"player": 0.3, "ball": 0.1},
               "ball": {"track_filter": True, "max_speed": 0.3, "min_hits": 3,
                        "max_gap_s": 0.2, "interpolate": True}}


def test_each_filter_step_changes_the_counts_as_designed():
    raw, labels, meta = synthetic_clip()
    by_frame = {e["frame"]: e for e in labels}
    players = {f: [(400, 100, 440, 200)] for f in by_frame}
    ball, gts, ignore = ev.clip_truth(by_frame, players, None)
    rows = ev.score_clip(raw, meta, ev.clip_steps(CLIP_CONFIG), ball, gts, ignore)
    assert [r["step"][0] for r in rows] == ["1", "2", "3", "4", "5"]
    b = [r["ball"]["IoU 0.5"] for r in rows]
    p = [r["player_IoU_0.5"] for r in rows]
    # 1: threshold 0.25 hides the weak false ball; the strong one in frame 3 stays
    assert (b[0]["tp"], b[0]["fp"], b[0]["missed"]) == (10, 1, 1)
    # 2: the ball threshold 0.1 from "validation" lets the weak false ball in, 12 times
    assert (b[1]["tp"], b[1]["fp"], b[1]["missed"]) == (10, 13, 1)
    assert (p[1]["tp"], p[1]["fp"]) == (12, 1)
    # 3: the one-frame player is gone; the ball is untouched
    assert (p[2]["tp"], p[2]["fp"]) == (12, 0) and b[2] == b[1]
    # 4: one ball per frame and the one-frame false ball is gone. The weak steady false
    #    ball is a track of its own and shows in the two frames the real track lacks
    #    (a known limit of the filter): one wrong place, one while the ball is hidden.
    assert (b[3]["tp"], b[3]["fp"], b[3]["missed"]) == (10, 2, 1)
    assert (b[3]["fp_wrong_place"], b[3]["fp_ball_hidden"]) == (1, 1)
    # 5: the gap is filled: frame 5 is found, frame 6 (ball hidden) is a false positive
    assert (b[4]["tp"], b[4]["fp"], b[4]["missed"]) == (11, 1, 0)
    assert (b[4]["tp_interpolated"], b[4]["fp_interpolated"], b[4]["fp_ball_hidden"]) == (1, 1, 1)
    # every rule is reported for the ball
    assert set(rows[0]["ball"]) == {"centre within one ball size", "IoU 0.5", "IoU 0.3"}


def test_steps_follow_the_final_config():
    off = {**CLIP_CONFIG, "ball": {"track_filter": False, "interpolate": False}}
    assert len(ev.clip_steps(off)) == 3
    no_fill = {**CLIP_CONFIG, "ball": {**CLIP_CONFIG["ball"], "interpolate": False}}
    assert len(ev.clip_steps(no_fill)) == 4
    for name, settings in ev.clip_steps(CLIP_CONFIG):
        pp.merged_config(settings)          # every row is a valid configuration


def test_sensitivity_rows_are_marked_and_include_the_reported_setting():
    raw, labels, meta = synthetic_clip()
    ball, _, _ = ev.clip_truth({e["frame"]: e for e in labels},
                               {e["frame"]: [(400, 100, 440, 200)] for e in labels}, None)
    rows = ev.sensitivity(raw, meta, CLIP_CONFIG, ball)
    assert {r["changed"] for r in rows} == {"max_speed", "min_hits", "max_gap_s"}
    assert sum(r["is_the_reported_setting"] for r in rows) == 3


def test_people_and_ball_outside_the_analysed_region():
    roi = [100, 0, 400, 300]
    by_frame = {0: {"frame": 0, "ball_state": "visible", "ball": [600, 50, 610, 60],
                    "referees": [{"xyxy": [150, 100, 190, 200]}], "ignore": [[0, 0, 5, 5]]}}
    players = {0: [(200, 100, 240, 200),      # inside
                   (90, 100, 130, 200),       # three quarters inside: kept, cut at the edge
                   (70, 100, 110, 200),       # one quarter inside: ignore region
                   (900, 100, 940, 200)]}     # outside: dropped
    ball, gts, ignore = ev.clip_truth(by_frame, players, roi)
    assert ball[0] == {"ball_state": "out", "ball": None}
    assert sorted(g[1:] for g in gts[0]) == [(100, 100, 130, 200), (150, 100, 190, 200),
                                             (200, 100, 240, 200)]
    assert ignore[0] == [(0, 0, 5, 5), (100, 100, 110, 200)]


def write_labels(tmp_path, labels, **extra):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"format": "clip-labels-1", "labels": labels, **extra}))
    return str(path)


def test_label_files_are_checked(tmp_path):
    _, labels, _ = synthetic_clip()
    doc, by_frame = ev.load_clip_labels(write_labels(tmp_path, labels))
    assert sorted(by_frame) == list(range(50, 62))
    gap = [e for e in labels if e["frame"] != 55]
    unlabelled = [dict(e, ball_state=None) if e["frame"] == 55 else e for e in labels]
    no_referees = [dict(e, referees_done=False) if e["frame"] == 55 else e for e in labels]
    for bad in (gap, unlabelled, no_referees, labels + [labels[0]], []):
        with pytest.raises(ev.EvalError):
            ev.load_clip_labels(write_labels(tmp_path, bad))
    with pytest.raises(ev.EvalError):
        path = tmp_path / "other.json"
        path.write_text(json.dumps({"format": "something", "labels": labels}))
        ev.load_clip_labels(str(path))


def test_supplied_player_boxes_are_read_for_the_labelled_frames(tmp_path):
    path = tmp_path / "players.txt"
    path.write_text("".join("%d,%d,%s,%s,%s,%s,-1,-1,-1,-1\n" % (f, i, 10.5 * i, 20, 30, 60)
                            for f in range(3) for i in (1, 2)))
    out = ev.read_mot_players(str(path), [1, 2])
    assert sorted(out) == [1, 2] and out[1] == [(10.5, 20.0, 40.5, 80.0), (21.0, 20.0, 51.0, 80.0)]
    with pytest.raises(ev.EvalError):
        ev.read_mot_players(str(path), [2, 3])


def test_clip_command_end_to_end_and_refuses_a_second_run(monkeypatch, tmp_path, capsys):
    raw, labels, meta = synthetic_clip()
    run_dir = tmp_path / "raw"
    run_dir.mkdir()
    (run_dir / "raw.jsonl").write_text("\n".join(json.dumps(fr) for fr in raw) + "\n")
    (run_dir / "run.json").write_text(json.dumps({"video_and_model": {
        **meta, "detect_config": {"conf": 0.05}}}))
    config = tmp_path / "infer_clip.json"
    config.write_text(json.dumps({"class_map": {"0": "ball", "1": "player"}, **CLIP_CONFIG}))
    players = tmp_path / "players.txt"
    players.write_text("".join("%d,1,400,100,40,100,-1,-1,-1,-1\n" % (50 + n) for n in range(12)))
    labels_file = write_labels(tmp_path, labels, method={"ball": "by hand"})
    monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", []))
    argv = ["clip", "--raw", str(run_dir), "--config", str(config), "--labels", labels_file,
            "--players", str(players), "--out", str(tmp_path / "clip-run")]
    assert ev.main(argv) == 0
    result = json.loads((tmp_path / "clip-run" / "clip_result.json").read_text())
    assert result["frames_labelled"] == 12 and result["label_method"] == {"ball": "by hand"}
    assert result["ball_frames"] == {"visible": 11, "hidden": 1, "out": 0}
    assert len(result["steps"]) == 5 and result["git_commit"] == "c0ffee"
    table = (tmp_path / "clip-run" / "clip_table.md").read_text()
    assert "5 + ball interpolation" in table and "| 11 | 1 | 0 |" in table
    with pytest.raises(SystemExit):
        ev.main(argv)                      # the output exists: measured once
    monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", ["configs/infer_clip.json"]))
    with pytest.raises(SystemExit):
        ev.main(argv[:-1] + [str(tmp_path / "clip-run-b")])    # settings not committed
