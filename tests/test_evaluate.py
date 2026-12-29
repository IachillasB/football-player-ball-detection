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


def test_a_second_test_run_is_refused_and_a_justified_one_keeps_the_first(
        monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "ROOT", str(tmp_path))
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
        for folder in (val, test, val.parent / "labels", test.parent / "labels"):
            folder.mkdir(parents=True, exist_ok=True)
        self.folders = {"val": str(val), "test": str(test)}
        self.ap_folders = dict(self.folders)
        self.end2end = False
        self.model_classes = {0, 1}
        self.history = []
        self.loose = [] if committed else ["thresholds.json"]
        self.same = True
        monkeypatch.setattr(ev, "ROOT", str(tmp_path))
        monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", list(dirty)))
        monkeypatch.setattr(ev, "not_committed", lambda paths: [
            p for p in paths if os.path.basename(p) in self.loose])
        monkeypatch.setattr(ev, "find_test_runs_in_history", lambda: list(self.history))
        self.ignored = ()
        monkeypatch.setattr(ev, "git_ignores", lambda path: any(
            part in self.ignored for part in Path(path).parts))
        monkeypatch.setattr(ev, "split_folders", lambda data: (
            dict(self.folders), {0: "ball", 1: "player"}))
        monkeypatch.setattr(ev, "split_folders_any", lambda data: (
            dict(self.ap_folders), {0: "ball", 1: "player"}))
        monkeypatch.setattr(ev, "same_images", lambda a, b: self.same)
        monkeypatch.setattr(ev, "model_class_ids", lambda model: set(self.model_classes))
        monkeypatch.setattr(ev, "load_model", lambda w: (
            "model", {"end2end": self.end2end, "head": "ordinary head followed by NMS"}))
        monkeypatch.setattr(ev, "environment", lambda device, **k: {"device": "cpu"})
        monkeypatch.setattr(ev, "run_model_supervised", self.in_this_process)
        monkeypatch.setattr(ev, "predict_folder", self.predict)
        monkeypatch.setattr(ev, "load_split_labels", self.labels)
        monkeypatch.setattr(ev, "average_precision", self.ap)

    def in_this_process(self, cfg, config_path, name, mode, device, workdir, part, out=None):
        """Stands in for the process of one model: same steps, same retries, no process."""
        events = []
        for attempt in range(1, cfg["max_attempts"] + 1):
            thresholds = None if mode == "val" else \
                json.loads((Path(out) / "STARTED.json").read_text())["thresholds"]
            try:
                ev.model_step(cfg, name, mode, device, workdir, part, out, thresholds)
                break
            except Exception as e:
                events.append({"model": name, "attempt": attempt, "what": "crashed",
                               "exit_code": 1,
                               "out_of_memory_in_log": "out of memory" in str(e)})
        self.attempts = getattr(self, "attempts", 0) + attempt
        return events

    def predict(self, model, folder, class_map, detect, conf, device, beat=None):
        split = {"valid": "val"}.get(Path(folder).parent.name, Path(folder).parent.name)
        started = (self.tmp / "test-run" / "STARTED.json").exists()
        self.calls.append(("predict", split, started))
        preds = {"m1_%d" % k: [("ball", 0.60 + k / 100, 0, 0, 10, 10),
                               ("ball", 0.20, 50, 50, 60, 60),
                               ("player", 0.9, 100, 100, 140, 180)] for k in range(4)}
        return preds, {k: (640, 360) for k in preds}

    def labels(self, folder, sizes, names):
        return {k: [("ball", 0, 0, 10, 10), ("player", 100, 100, 140, 180)] for k in sizes}

    def ap(self, model, data, split, detect, conf, batch, device, classes, workdir, beat=None):
        self.calls.append(("ap", split, conf, detect["iou"], detect["max_det"]))
        if getattr(self, "ap_fails", False):
            raise FileNotFoundError("'test:' images not found")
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
    assert result["git_commit"] == "c0ffee" and result["finished_utc"]
    assert result["interruptions"] == [] and result["unfinished"] == []
    assert final["images_per_predict_call"] == 1 and final["complete"] is True
    assert final["counts_at_validation_thresholds"]["ball"]["threshold"] == 0.2
    assert final["counts_at_validation_thresholds"]["ball"]["IoU 0.5"]["fp"] == 4
    assert final["ap"]["0"]["ap50"] == 0.5 and final["ap_status"] == "ok"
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
    good = rec.predict

    def crash(*args):
        raise RuntimeError("CUDA out of memory at " + "/ho" + "me/somebody/x")
    monkeypatch.setattr(ev, "predict_folder", crash)
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    assert "did not finish for: final" in str(e.value) and rec.attempts == 3
    out = tmp_path / "test-run"
    result = json.loads((out / "test_result.json").read_text())
    assert result["finished_utc"] is None and result["unfinished"] == ["final"]
    assert [i["attempt"] for i in result["interruptions"]] == [1, 2, 3]
    assert all(i["out_of_memory_in_log"] for i in result["interruptions"])
    assert "somebody" not in (out / "test_result.json").read_text()
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    assert "already been used" in str(e.value)

    # the interrupted run can be finished, and only that
    monkeypatch.setattr(ev, "predict_folder", good)
    report = ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"),
                         continue_reason="process crashed three times")
    assert report["finished_utc"] and report["unfinished"] == []
    assert report["continuations"][0]["reason"] == "process crashed three times"
    assert len(report["interruptions"]) == 3 and report["models"]["final"]["ap_status"] == "ok"
    assert not (tmp_path / "test-run-2").exists()
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"),
                    continue_reason="again")
    assert "nothing to continue" in str(e.value)


def test_a_run_is_not_continued_while_a_model_process_still_shows_life(monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)
    good = rec.predict

    def crash(*args, **kwargs):
        raise RuntimeError("stopped")
    monkeypatch.setattr(ev, "predict_folder", crash)
    with pytest.raises(ev.EvalError):
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    monkeypatch.setattr(ev, "predict_folder", good)
    beat = tmp_path / "work" / "heartbeat_test_final.txt"
    beat.parent.mkdir(exist_ok=True)
    beat.write_text("1.0\n")
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"),
                    continue_reason="x")
    assert "signs of life" in str(e.value) and rec.calls == []
    assert not (tmp_path / "test-run" / "CONTINUED.json").exists()
    beat.write_text("ended failed\n")
    assert ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"),
                       continue_reason="x")["finished_utc"]


def test_a_finished_model_is_not_scored_again_when_a_run_is_continued(monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)
    cfg["models"]["other"] = dict(cfg["models"]["final"])
    t = json.loads(Path(cfg["thresholds_file"]).read_text())
    t["other"] = t["final"]
    ev.write_json(cfg["thresholds_file"], t)
    good, seen = rec.predict, []

    def second_model_crashes(*args, **kwargs):
        seen.append(1)
        if len(seen) >= 2:
            raise RuntimeError("stopped")
        return good(*args, **kwargs)
    monkeypatch.setattr(ev, "predict_folder", second_model_crashes)
    with pytest.raises(ev.EvalError):
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    out = tmp_path / "test-run"
    first = (out / "part_final.json").read_bytes()
    result = json.loads((out / "test_result.json").read_text())
    assert result["unfinished"] == ["other"] and "final" in result["models"]
    monkeypatch.setattr(ev, "predict_folder", good)
    before = len(rec.calls)
    report = ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"),
                         continue_reason="second model crashed")
    assert [c[0] for c in rec.calls[before:]] == ["predict", "ap"]
    assert (out / "part_final.json").read_bytes() == first
    assert set(report["models"]) == {"final", "other"} and report["finished_utc"]


@pytest.mark.parametrize("case", ["commit", "thresholds", "config", "no_run", "both_reasons"])
def test_a_run_is_continued_only_with_nothing_changed(monkeypatch, tmp_path, case):
    rec, cfg = ready(monkeypatch, tmp_path)
    good = rec.predict

    def crash(*args, **kwargs):
        raise RuntimeError("stopped")
    kwargs = {"continue_reason": "x"}
    if case != "no_run":
        monkeypatch.setattr(ev, "predict_folder", crash)
        with pytest.raises(ev.EvalError):
            ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
        monkeypatch.setattr(ev, "predict_folder", good)
    if case == "commit":
        monkeypatch.setattr(ev, "git_state", lambda: ("beef", []))
    if case == "thresholds":
        t = json.loads(Path(cfg["thresholds_file"]).read_text())
        t["final"]["ball"] = 0.5
        ev.write_json(cfg["thresholds_file"], t)
    if case == "config":
        monkeypatch.setattr(ev, "sha256", lambda path: "other")
    if case == "both_reasons":
        kwargs["rerun_reason"] = "y"
    before = len(rec.calls)
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"), **kwargs)
    text = {"commit": "git_commit changed", "thresholds": "thresholds changed",
            "config": "config_sha256", "no_run": "no started test run",
            "both_reasons": "give one of them"}[case]
    assert text in str(e.value), str(e.value)
    assert len(rec.calls) == before and not (tmp_path / "test-run-2").exists()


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


def refused_before_any_read(rec, cfg, tmp_path, text, **kwargs):
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"), **kwargs)
    assert text in str(e.value), str(e.value)
    assert rec.calls == []
    assert ev.find_test_runs_on_disk(str(tmp_path)) == rec.runs_before


def test_the_config_and_the_data_files_must_be_committed(monkeypatch, tmp_path):
    """Audit 1, problem 1: an untracked config ran the test."""
    rec, cfg = ready(monkeypatch, tmp_path)
    rec.runs_before = []
    asked = []
    monkeypatch.setattr(ev, "not_committed", lambda paths: asked.extend(paths) or [
        p for p in paths if os.path.basename(p) in rec.loose])
    for loose in ("eval.json", "h250.yaml"):
        rec.loose = [loose]
        refused_before_any_read(rec, cfg, tmp_path, "not committed")
    assert {os.path.abspath("configs/eval.json"), "configs/h250.yaml",
            cfg["thresholds_file"]} <= set(asked)


def test_not_committed_asks_git_about_every_file(tmp_path, monkeypatch):
    import subprocess
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    run("init", "-q")
    (repo / "configs" / "tracked.json").write_text("{}")
    run("add", "configs/tracked.json")
    run("-c", "user.name=t", "-c", "user.email=t" + "@users.noreply.github.com", "commit", "-qm", "x")
    (repo / "configs" / "new.json").write_text("{}")
    (repo / "configs" / "staged.json").write_text("{}")
    run("add", "configs/staged.json")
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    monkeypatch.setattr(ev, "ROOT", str(repo))
    assert ev.not_committed(["configs/tracked.json"]) == []
    assert ev.not_committed(["configs/tracked.json", "configs/new.json", "configs/none.json",
                             str(outside)]) == ["configs/new.json", "configs/none.json",
                                                str(outside)]
    # a file that is only staged counts as tracked here; git_state reports it as a change
    assert ev.not_committed(["configs/staged.json"]) == []
    commit, dirty = ev.git_state()
    assert dirty == ["configs/staged.json"] and len(commit) == 40
    (repo / "configs" / "tracked.json").write_text("{ }")
    assert sorted(ev.git_state()[1]) == ["configs/staged.json", "configs/tracked.json"]


def test_an_earlier_run_is_found_whatever_output_folder_the_config_names(
        monkeypatch, tmp_path):
    """Audit 1, problem 2: another test_out ran the test again without a reason."""
    rec, cfg = ready(monkeypatch, tmp_path)
    ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    first_calls = list(rec.calls)
    other = {**cfg, "test_out": str(tmp_path / "docs" / "test-run-b")}
    rec.calls, rec.runs_before = [], ["test-run"]
    refused_before_any_read(rec, other, tmp_path, "already been used")
    assert first_calls
    ev.run_test(other, "configs/eval.json", "cpu", str(tmp_path / "work"), rerun_reason="bug")
    started = json.loads((tmp_path / "docs" / "test-run-b" / "STARTED.json").read_text())
    assert started["run_number"] == 2 and started["earlier_runs"] == ["test-run"]
    assert started["rerun_reason"] == "bug"


def test_a_run_that_was_committed_and_deleted_still_counts(monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)
    rec.history, rec.runs_before = ["docs/test-run"], []
    refused_before_any_read(rec, cfg, tmp_path, "docs/test-run")


def test_the_output_folder_must_be_inside_the_repository(monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)
    rec.runs_before = []
    outside = {**cfg, "test_out": str(tmp_path.parent / "elsewhere")}
    refused_before_any_read(rec, outside, tmp_path, "inside the repository")


@pytest.mark.parametrize("case", ["no_ap_test_folder", "ap_test_folder_not_made_yet",
                                  "ap_points_at_main_test_folder", "other_images", "head",
                                  "class_ids", "model_does_not_load"])
def test_foreseeable_failures_are_caught_before_the_test_set_is_claimed(
        monkeypatch, tmp_path, case):
    """Audit 1, problem 3: an AP data file without a test split spent the test set."""
    rec, cfg = ready(monkeypatch, tmp_path)
    rec.runs_before = []
    text = {"no_ap_test_folder": "ap_data has no test folder",
            "ap_test_folder_not_made_yet": "make_coco_id_labels.py --split test",
            "ap_points_at_main_test_folder": "wrong class ids",
            "other_images": "other image names", "head": "head differs",
            "class_ids": "does not have", "model_does_not_load": "does not load"}[case]
    if case == "no_ap_test_folder":
        rec.ap_folders = {"val": rec.folders["val"], "test": None}
    if case == "ap_test_folder_not_made_yet":
        # what Ultralytics makes of a yaml entry whose folder does not exist yet
        rec.ap_folders = {"val": rec.folders["val"],
                          "test": str(tmp_path / "configs" / "data" / "coco_ids" / "test" / "images")}
    if case == "ap_points_at_main_test_folder":
        cfg["models"]["final"]["ap_data"] = "configs/coco_ids.yaml"
    if case == "other_images":
        rec.same = False
    if case == "head":
        rec.end2end = True
    if case == "class_ids":
        rec.model_classes = {0}

    def broken(weights):
        raise RuntimeError("bad file")
    if case == "model_does_not_load":
        monkeypatch.setattr(ev, "load_model", broken)
    refused_before_any_read(rec, cfg, tmp_path, text)


def test_counts_survive_a_failure_in_the_ap_step(monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)
    rec.ap_fails = True
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    assert "did not finish for: final" in str(e.value)
    result = json.loads((tmp_path / "test-run" / "test_result.json").read_text())
    final = result["models"]["final"]
    assert final["counts_at_validation_thresholds"]["ball"]["IoU 0.5"]["tp"] == 4
    assert final["ap"] is None and final["ap_status"] == "FAILED: FileNotFoundError"
    assert final["complete"] is False and result["finished_utc"] is None
    assert [c[0] for c in rec.calls].count("predict") == 1      # counted once, AP tried 3 times
    assert [c[0] for c in rec.calls].count("ap") == 3


def test_test_runs_on_disk_are_found_in_any_folder_but_not_in_data(tmp_path):
    for folder in ("docs/test-run", "docs/other/deep", "data/x", "runs/y"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "STARTED.json").write_text('{"command": "evaluate.py test"}')
    (tmp_path / "docs" / "unrelated").mkdir()
    (tmp_path / "docs" / "unrelated" / "STARTED.json").write_text('{"command": "other tool"}')
    assert ev.find_test_runs_on_disk(str(tmp_path)) == ["docs/other/deep", "docs/test-run"]


def test_only_the_test_command_can_reach_the_test_folder():
    """run_val and the clip code never name the test split."""
    import inspect
    for fn in (ev.run_val, ev.run_clip, ev.score_clip, ev.sensitivity, ev.model_step,
               ev.run_model_supervised, ev.supervise):
        assert '"test"' not in inspect.getsource(fn)


def write_config_file(tmp_path, cfg):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({k: v for k, v in cfg.items()}))
    return str(path)


def test_the_process_of_one_model_reads_the_test_folder_only_inside_a_started_run(
        monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)
    config = write_config_file(tmp_path, cfg)
    out = tmp_path / "test-run"
    part = str(out / "part_final.json")
    for mode, out_dir in (("test", None), ("test", str(out)), ("train", str(out))):
        with pytest.raises(ev.EvalError) as e:
            ev.model_child(config, "final", mode, "cpu", str(tmp_path / "work"), part,
                           out_dir=out_dir)
        assert "only inside a test run" in str(e.value)
    out.mkdir()
    ev.write_json(str(out / "STARTED.json"), {"git_commit": "other", "thresholds": {}})
    with pytest.raises(ev.EvalError) as e:
        ev.model_child(config, "final", "test", "cpu", str(tmp_path / "work"), part,
                       out_dir=str(out))
    assert "another commit" in str(e.value) and rec.calls == []

    # Audit 7, problem 1: inside a started run, only with exactly what the run recorded.
    started = {"git_commit": "c0ffee", "config_file": ev.rel(config),
               "config_sha256": ev.sha256(config),
               "thresholds": json.loads(Path(cfg["thresholds_file"]).read_text())}
    ev.write_json(str(out / "STARTED.json"), started)
    other = tmp_path / "eval_copy.json"
    other.write_text(Path(config).read_text().replace('"imgsz": 640', '"imgsz": 320'))
    cases = [
        (dict(config=str(other)), {}, "not the config file"),
        (dict(part=str(out / "part_peek.json")), {}, "its own file"),
        (dict(part=str(tmp_path / "part_final.json")), {}, "its own file"),
        ({}, {"dirty": ["evaluate.py"]}, "uncommitted"),
        ({}, {"loose": ["eval.json"]}, "uncommitted"),
        (dict(name="other"), {}, "no model"),
    ]
    for change, state, text in cases:
        monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", state.get("dirty", [])))
        rec.loose = state.get("loose", [])
        with pytest.raises(ev.EvalError) as e:
            ev.model_child(change.get("config", config), change.get("name", "final"), "test",
                           "cpu", str(tmp_path / "work"), change.get("part", part),
                           out_dir=str(out))
        assert text in str(e.value), str(e.value)
        assert rec.calls == [] and sorted(p.name for p in out.iterdir()) == ["STARTED.json"]
    monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", []))
    rec.loose = []
    # Audit 8: a copy of STARTED.json in another folder opens nothing.
    for other_dir in ("elsewhere", "test-run-0", "test-run-2x", "test-run/sub"):
        copy = tmp_path / other_dir
        copy.mkdir(parents=True)
        ev.write_json(str(copy / "STARTED.json"), started)
        with pytest.raises(ev.EvalError) as e:
            ev.model_child(config, "final", "test", "cpu", str(tmp_path / "work"),
                           str(copy / "part_final.json"), out_dir=str(copy))
        assert "the config names" in str(e.value) and rec.calls == []
        assert [p.name for p in copy.iterdir() if p.is_file()] == ["STARTED.json"]
    import shutil
    shutil.rmtree(out / "sub")
    rerun = tmp_path / "test-run-2"                       # a numbered rerun is allowed
    rerun.mkdir()
    ev.write_json(str(rerun / "STARTED.json"), started)
    ev.model_child(config, "final", "test", "cpu", str(tmp_path / "work"),
                   str(rerun / "part_final.json"), out_dir=str(rerun))
    assert rec.calls[0][:2] == ("predict", "test")
    rec.calls.clear()
    ev.model_child(config, "final", "test", "cpu", str(tmp_path / "work"), part,
                   out_dir=str(out))
    assert rec.calls[0][:2] == ("predict", "test") and (out / "part_final.json").exists()
    rec.calls.clear()
    ev.model_child(config, "final", "val", "cpu", str(tmp_path / "work"),
                   str(tmp_path / "work" / "v.json"))
    assert {c[1] for c in rec.calls} == {"val"}


# --- the supervisor: real processes, no Ultralytics ---------------------------

def child_script(tmp_path, body):
    script = tmp_path / "child.py"
    script.write_text("import sys, time\nbeat = sys.argv[1]\n" + body)
    return script


@pytest.mark.parametrize("body, outcome, oom", [
    ("print('fine')\n", "ok", False),
    ("print('CUDA out of memory')\nsys.exit(3)\n", "crashed", True),
    ("print('working')\nsys.stdout.flush()\ntime.sleep(60)\n", "hung", False),
    ("for k in range(6):\n    open(beat, 'w').write(str(k))\n    time.sleep(0.5)\n", "ok", False),
])
def test_the_supervisor_tells_ok_crashed_and_hung_apart(tmp_path, body, outcome, oom):
    import sys
    import time
    beat = str(tmp_path / "beat.txt")
    script = child_script(tmp_path, body)
    start = time.time()
    got, detail = ev.supervise([sys.executable, str(script), beat], beat, 1.5,
                               str(tmp_path / "log.txt"), poll_s=0.2)
    assert got == outcome and detail["out_of_memory_in_log"] is oom
    assert time.time() - start < 20                      # a hang is ended, not waited out
    if outcome == "hung":
        assert detail["exit_code"] is None and detail["seconds_without_progress"] >= 1
    if outcome == "crashed":
        assert detail["exit_code"] == 3


@pytest.mark.parametrize("word, outcome", [("ok", "ok"), ("failed", "crashed")])
def test_a_process_that_reports_its_end_but_does_not_exit_is_stopped(tmp_path, word, outcome):
    """What happened in training: the error was raised, then the process stayed alive."""
    import sys
    import time
    beat = str(tmp_path / "beat.txt")
    script = child_script(tmp_path, "open(beat, 'w').write('ended %s\\n')\ntime.sleep(60)\n" % word)
    start = time.time()
    got, detail = ev.supervise([sys.executable, str(script), beat], beat, 30,
                               str(tmp_path / "log.txt"), poll_s=0.2, exit_grace_s=1.0)
    assert got == outcome and detail["did_not_exit_and_was_stopped"] is True
    assert detail["exit_code"] is None and time.time() - start < 20


def test_the_child_reports_its_end_also_when_it_fails(monkeypatch, tmp_path):
    rec, cfg = ready(monkeypatch, tmp_path)
    config = write_config_file(tmp_path, cfg)
    beat = tmp_path / "beat.txt"
    ev.model_child(config, "final", "val", "cpu", str(tmp_path / "work"),
                   str(tmp_path / "work" / "v.json"), heartbeat=str(beat))
    assert beat.read_text() == "ended ok\n"
    rec.ap_fails = True
    with pytest.raises(FileNotFoundError):
        ev.model_child(config, "final", "val", "cpu", str(tmp_path / "work"),
                       str(tmp_path / "work" / "w.json"), heartbeat=str(beat))
    assert beat.read_text() == "ended failed\n"


def test_a_model_is_tried_again_after_a_hang_and_the_attempts_are_recorded(
        monkeypatch, tmp_path):
    """First attempt hangs after its counts, the second finishes: one interruption."""
    import sys
    cfg = eval_config(tmp_path, hang_timeout_s=30, max_attempts=3)
    cfg["hang_timeout_s"] = 1.5
    part = tmp_path / "part.json"
    script = child_script(tmp_path, (
        "import json, os\npart = %r\n"
        "if os.path.exists(part):\n"
        "    json.dump({'complete': True}, open(part, 'w'))\n"
        "else:\n"
        "    json.dump({'complete': False}, open(part, 'w'))\n"
        "    time.sleep(60)\n") % str(part))
    real = ev.subprocess.Popen

    def stand_in(cmd, *args, **k):
        # Only the model process is replaced. Everything else that goes through
        # Popen must stay real: on Windows that is the taskkill of kill_tree.
        if "--heartbeat" not in cmd:
            return real(cmd, *args, **k)
        return real([sys.executable, str(script), cmd[cmd.index("--heartbeat") + 1]], **k)
    monkeypatch.setattr(ev.subprocess, "Popen", stand_in)
    events = ev.run_model_supervised(cfg, "configs/eval.json", "final", "val", "cpu",
                                     str(tmp_path / "work"), str(part))
    assert [(e["attempt"], e["what"]) for e in events] == [(1, "hung")]
    assert json.loads(part.read_text())["complete"] is True


def test_an_error_note_never_holds_the_message():
    note = ev.error_note(RuntimeError("CUDA out of memory. Tried " + "/ho" + "me/somebody/file"))
    assert note == "RuntimeError (out of memory)"
    assert ev.error_note(ValueError("bad /path")) == "ValueError"


def test_prediction_is_one_image_per_call(monkeypatch, tmp_path):
    for name in ("a_1.jpg", "a_2.jpg", "b_1.jpg"):
        (tmp_path / name).write_bytes(b"x")
    calls, beats = [], []

    class Boxes:
        cls, conf, xyxy = [0], [0.5], [[1.0, 2.0, 3.0, 4.0]]

        def cpu(self):
            return self

        def numpy(self):
            return self

    class Result:
        boxes, orig_shape = Boxes(), (360, 640)

    class Model:
        def predict(self, source, **kwargs):
            calls.append((source, kwargs))
            return [Result()]
    preds, sizes = ev.predict_folder(Model(), str(tmp_path), {0: "ball", 1: "player"}, DETECT,
                                     0.01, "cpu", lambda: beats.append(1))
    assert len(calls) == 3 and all(isinstance(c[0], str) for c in calls)
    assert calls[0][1]["iou"] == 0.7 and calls[0][1]["max_det"] == 300
    assert len(beats) == 3 and sizes["a_1"] == (640, 360)
    assert preds["b_1"][0][0] == "ball"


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
    assert ball[0] == {"ball_state": "out", "ball": None,
                       "labelled_visible_but_outside_region": True}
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


HASH = "ab" * 32


def clip_files(tmp_path, monkeypatch, thresholds=None, weights_hash=HASH, raw_conf=0.05,
               roi=None, labels=None):
    raw, made, meta = synthetic_clip()
    labels = made if labels is None else labels
    run_dir = tmp_path / "raw"
    run_dir.mkdir()
    (run_dir / "raw.jsonl").write_text("\n".join(json.dumps(fr) for fr in raw) + "\n")
    video = {**meta, "roi": roi, "detect_config": {"conf": raw_conf, "imgsz": 4064}}
    if weights_hash:
        video["weights_sha256"] = weights_hash
    (run_dir / "run.json").write_text(json.dumps({"video_and_model": video}))
    config = tmp_path / "clip.json"
    config.write_text(json.dumps({"class_map": {"0": "ball", "1": "player"}, **CLIP_CONFIG}))
    chosen = tmp_path / "eval_thresholds.json"
    chosen.write_text(json.dumps(thresholds if thresholds is not None else {
        "other": {"player": 0.5, "ball": 0.5, "weights_sha256": "cd" * 32},
        "final": {"player": 0.3, "ball": 0.1, "weights_sha256": HASH}}))
    players = tmp_path / "players.txt"
    players.write_text("".join("%d,1,400,100,40,100,-1,-1,-1,-1\n" % (50 + n) for n in range(12)))
    labels_file = write_labels(tmp_path, labels, method={"ball": "by hand"})
    monkeypatch.setattr(ev, "ROOT", str(tmp_path))
    monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", []))
    monkeypatch.setattr(ev, "not_committed", lambda paths: [])
    return ["clip", "--raw", str(run_dir), "--config", str(config), "--labels", labels_file,
            "--players", str(players), "--thresholds", str(chosen),
            "--out", str(tmp_path / "clip-run")]


def test_clip_command_end_to_end_and_refuses_a_second_run(monkeypatch, tmp_path, capsys):
    argv = clip_files(tmp_path, monkeypatch)
    assert ev.main(argv) == 0
    result = json.loads((tmp_path / "clip-run" / "clip_result.json").read_text())
    assert result["frames_labelled"] == 12 and result["label_method"] == {"ball": "by hand"}
    assert result["ball_frames"]["visible"] == 11 and result["ball_frames"]["hidden"] == 1
    assert len(result["steps"]) == 5 and result["git_commit"] == "c0ffee"
    # traceable to a model and to its validation thresholds (audit 1, problem 5)
    assert result["model"] == "final" and result["weights_sha256"] == HASH
    assert "validation thresholds of model 'final'" in result["thresholds_checked"]
    assert result["labelled_ball_box_side_px"] == {"min": 10, "median": 10, "max": 10}
    assert result["raw_frames_before_the_labelled_stretch"] == 0
    table = (tmp_path / "clip-run" / "clip_table.md").read_text()
    assert "5 + ball interpolation" in table and "| 11 | 1 | 0 |" in table
    assert "Model final (weights sha256 abababababab...)" in table
    # the size the detector really ran at comes from the raw run, not from the config
    assert "Detector image size 4064 on the analysed region (whole frame)" in table
    assert result["detector_image_size"] == 4064
    assert result["detector_image_size_in_clip_config"] is None
    with pytest.raises(SystemExit):
        ev.main(argv)                      # the output exists: measured once
    monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", ["configs/infer_clip.json"]))
    with pytest.raises(SystemExit):
        ev.main(argv[:-1] + [str(tmp_path / "clip-run-b")])    # settings not committed
    monkeypatch.setattr(ev, "git_state", lambda: ("c0ffee", []))
    assert ev.main(argv[:-1] + [str(tmp_path / "clip-run-c"), "--reason", "bug in run 1"]) == 0
    again = json.loads((tmp_path / "clip-run-c" / "clip_result.json").read_text())
    assert again["reason_for_this_run"] == "bug in run 1"


def test_the_clip_result_says_what_out_means_and_counts_balls_outside_the_region(
        monkeypatch, tmp_path):
    """Audit 1, problem 4. The region ends at y 105: the ball boxes (y 100 to 110) are
    half outside, except in frames 0 to 3, which are moved up to lie inside. Frame 11 is
    marked out by the labeller."""
    _, labels, _ = synthetic_clip()
    for n, e in enumerate(labels):
        if n < 4:
            e["ball"] = [e["ball"][0], 90, e["ball"][2], 100]
        if n == 11:
            e["ball_state"], e["ball"] = "out", None
    argv = clip_files(tmp_path, monkeypatch, roi=[0, 0, 1280, 104], labels=labels)
    assert ev.main(argv) == 0
    result = json.loads((tmp_path / "clip-run" / "clip_result.json").read_text())
    frames = result["ball_frames"]
    assert (frames["visible"], frames["hidden"], frames["out"]) == (4, 1, 7)
    assert frames["out_of_which_labelled_visible_but_outside_the_region"] == 6
    assert frames["out_of_which_marked_out_by_the_labeller"] == 1
    assert "outside the region" in result["what_out_means"]
    assert result["what_out_means"] in result["notes"] and result["analysed_region"] == [0, 0, 1280, 104]
    table = (tmp_path / "clip-run" / "clip_table.md").read_text()
    assert "out in 7 (1 marked out by the labeller, 6 labelled visible but outside the region)" in table
    assert "outside the region that the detector" in table


@pytest.mark.parametrize("case, text", [
    ("no_hash", "does not record the hash"),
    ("unknown_model", "no model in the validation thresholds file"),
    ("other_thresholds", "are not those chosen on validation"),
    ("raw_conf", "above a threshold used here"),
    ("thresholds_not_committed", "not committed"),
])
def test_the_clip_is_not_counted_unless_it_traces_to_validation(monkeypatch, tmp_path, case, text, capsys):
    kwargs = {
        "no_hash": {"weights_hash": None},
        "unknown_model": {"weights_hash": "ef" * 32},
        "other_thresholds": {"thresholds": {"final": {"player": 0.3, "ball": 0.15,
                                                      "weights_sha256": HASH}}},
        "raw_conf": {"raw_conf": 0.2},
        "thresholds_not_committed": {},
    }[case]
    argv = clip_files(tmp_path, monkeypatch, **kwargs)
    if case == "thresholds_not_committed":
        monkeypatch.setattr(ev, "not_committed", lambda paths: [
            p for p in paths if p.endswith("eval_thresholds.json")])
    with pytest.raises(SystemExit) as e:
        ev.main(argv)
    assert text in str(e.value)
    assert not (tmp_path / "clip-run").exists()


def test_the_labelling_tool_has_size_buttons_and_lets_altgr_through():
    """Static check only (audit 1, problem 6): CI has no browser. The behaviour was
    checked by driving the page in Chromium, see T4-handoff-2.md."""
    html = (Path(__file__).resolve().parents[1] / "tools" / "label_clip.html").read_text(
        encoding="utf-8")
    assert 'id="size-minus"' in html and 'id="size-plus"' in html
    assert "ev.ctrlKey && !ev.altKey" in html
    assert "http://" not in html and "https://" not in html      # loads nothing from outside


def test_counts_are_on_disk_before_ap_starts(monkeypatch, tmp_path):
    """A hard stop during AP (here an interrupt, which no handler catches) must find
    the counts of that model already written, and a continued run must keep them."""
    rec, cfg = ready(monkeypatch, tmp_path)
    good = rec.ap

    def killed(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(ev, "average_precision", killed)
    with pytest.raises(KeyboardInterrupt):
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    out = tmp_path / "test-run"
    assert not (out / "test_result.json").exists()
    final = json.loads((out / "part_final.json").read_text())
    assert final["counts_at_validation_thresholds"]["player"]["IoU 0.5"]["tp"] == 4
    assert final["ap"] is None and final["complete"] is False
    monkeypatch.setattr(ev, "average_precision", good)
    before = len(rec.calls)
    report = ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"),
                         continue_reason="stopped by hand during AP")
    assert [c[0] for c in rec.calls[before:]] == ["ap"]         # not predicted again
    assert report["models"]["final"]["counts_at_validation_thresholds"] == \
        final["counts_at_validation_thresholds"]


@pytest.mark.parametrize("folder, text", [
    ("runs/test-a", "does not read"), ("data/x/test-run", "does not read"),
    ("docs/runs/test-run", "does not read"), (".venv/t", "does not read"),
    ("scratch/test-run", "git ignores"), (".", "inside the repository"),
])
def test_test_output_is_refused_where_an_earlier_run_could_not_be_found(
        monkeypatch, tmp_path, folder, text):
    """Audit 2, problem 1: test_out under runs/ ran three times without a reason."""
    rec, cfg = ready(monkeypatch, tmp_path)
    rec.runs_before, rec.ignored = [], ("scratch",)
    refused_before_any_read(rec, {**cfg, "test_out": str(tmp_path / folder)}, tmp_path, text)
    assert not (tmp_path / folder / "STARTED.json").exists()


def test_every_folder_the_search_skips_is_refused_as_output(monkeypatch, tmp_path):
    """The two lists cannot drift apart: both use SKIP_DIRS."""
    monkeypatch.setattr(ev, "ROOT", str(tmp_path))
    monkeypatch.setattr(ev, "git_ignores", lambda path: False)
    for name in ev.SKIP_DIRS:
        assert ev.output_folder_problem(str(tmp_path / name / "test-run"))
        assert ev.output_folder_problem(str(tmp_path / "docs" / name / "test-run"))
    assert ev.output_folder_problem(str(tmp_path / "docs" / "test-run")) is None


def test_git_is_asked_whether_the_output_folder_is_ignored(monkeypatch, tmp_path):
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
    (repo / ".gitignore").write_text("scratch/\n*.tmp/\n")
    monkeypatch.setattr(ev, "ROOT", str(repo))
    assert ev.git_ignores(str(repo / "scratch" / "test-run")) is True
    assert ev.git_ignores(str(repo / "docs" / "x.tmp")) is True
    assert ev.git_ignores(str(repo / "docs" / "test-run")) is False
    assert "git ignores" in ev.output_folder_problem(str(repo / "scratch" / "test-run"))
    assert ev.output_folder_problem(str(repo / "docs" / "test-run")) is None


def test_check_only_runs_every_check_and_claims_nothing(monkeypatch, tmp_path, capsys):
    rec, cfg = ready(monkeypatch, tmp_path)
    assert ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"),
                       check_only=True) is None
    assert "Nothing was claimed" in capsys.readouterr().out
    assert rec.calls == [] and ev.find_test_runs_on_disk(str(tmp_path)) == []
    # the same refusals as the real run
    rec.ap_folders = {"val": rec.folders["val"], "test": None}
    rec.runs_before = []
    refused_before_any_read(rec, cfg, tmp_path, "ap_data has no test folder", check_only=True)
    rec.ap_folders = dict(rec.folders)
    rec.loose = ["eval.json"]
    refused_before_any_read(rec, cfg, tmp_path, "not committed", check_only=True)
    rec.loose = []
    # and after a real run it reports that the test set is used
    ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"))
    with pytest.raises(ev.EvalError) as e:
        ev.run_test(cfg, "configs/eval.json", "cpu", str(tmp_path / "work"), check_only=True)
    assert "already been used" in str(e.value)
