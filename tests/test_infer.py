"""Tests for infer.py that need no GPU, weights or video.

The configuration checks and the --from-raw path use the standard library only. The
scene-cut test needs numpy and is skipped where it is not installed (as in CI).
"""
import copy
import json
from pathlib import Path

import pytest

import infer
import postprocess as pp

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("infer_*.json"))


def test_shipped_configs_load_and_differ_only_in_the_class_map():
    assert [p.name for p in CONFIGS] == ["infer_finetuned.json", "infer_pretrained_coco.json"]
    loaded = {p.name: infer.load_config(p) for p in CONFIGS}
    assert loaded["infer_finetuned.json"]["class_map"] == {"0": "ball", "1": "player"}
    assert loaded["infer_pretrained_coco.json"]["class_map"] == {"0": "player", "32": "ball"}
    for cfg in loaded.values():
        cfg.pop("class_map")
        cfg.pop("description")
    assert loaded["infer_finetuned.json"] == loaded["infer_pretrained_coco.json"]


def test_defaults_are_filled_in():
    cfg = infer.check_config({"class_map": {"0": "ball", "1": "player"}})
    assert cfg["detect"] == infer.DETECT_DEFAULTS
    assert cfg["tracker"] == infer.TRACKER_DEFAULTS
    assert cfg["thresholds"] == pp.DEFAULTS["thresholds"]
    assert cfg["cut_threshold"] is None


def test_bad_configs_are_rejected():
    good = {"class_map": {"0": "ball", "1": "player"}}
    bad = [
        {},                                                        # no class map
        {"class_map": {"0": "goal"}},                              # unknown class name
        {**good, "treshold": {}},                                  # misspelt key
        {**good, "detect": {"confidence": 0.1}},                   # unknown detect key
        {**good, "detect": {"precision": 8}},
        {**good, "tracker": {"tracker_type": "botsort"}},
        # detector confidence above a class threshold would lose detections silently
        {**good, "detect": {"conf": 0.2}, "thresholds": {"player": 0.3, "ball": 0.1}},
    ]
    for config in bad:
        with pytest.raises(pp.ConfigError):
            infer.check_config(copy.deepcopy(config))


def raw_run(folder, conf=0.05):
    """A fake earlier run: 6 frames, steady ball, one false ball, one tracked player."""
    frames = []
    for n in range(6):
        objects = [pp.make_object("player", 0.9, (400, 400, 440, 500), track_id=1),
                   pp.make_object("ball", 0.5, (100 + 10 * n, 100, 110 + 10 * n, 110))]
        if n == 2:
            objects.append(pp.make_object("ball", 0.9, (800, 600, 810, 610)))
        frames.append({"frame": n, "time_s": n / 25, "objects": objects})
    folder.mkdir()
    infer.write_jsonl(folder / "raw.jsonl", frames)
    meta = {"video": "clip.mp4", "width": 1000, "height": 600, "fps": 25.0, "frames": 6,
            "cuts": [], "class_map": {"0": "ball", "1": "player"},
            "detect_config": {**infer.DETECT_DEFAULTS, "conf": conf},
            "tracker_config": infer.TRACKER_DEFAULTS}
    infer.write_json(folder / "run.json", {"video_and_model": meta})
    return frames


def test_from_raw_refilters_saved_detections_without_a_model(tmp_path):
    frames = raw_run(tmp_path / "run1")
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps({"class_map": {"0": "ball", "1": "player"},
                                  "thresholds": {"player": 0.25, "ball": 0.2}}))
    out = tmp_path / "run2"
    assert infer.main(["--from-raw", str(tmp_path / "run1"), "--config", str(config),
                       "--out", str(out)]) == 0
    assert infer.read_jsonl(out / "raw.jsonl") == frames
    filtered = infer.read_jsonl(out / "detections.jsonl")
    assert [len(fr["objects"]) for fr in filtered] == [2] * 6     # the false ball is gone
    assert set(filtered[0]) == {"frame", "time_s", "objects"}
    assert set(filtered[0]["objects"][0]) == {"cls", "conf", "xyxy", "track_id",
                                              "interpolated"}
    run = json.loads((out / "run.json").read_text())
    assert run["from_raw"] is True
    assert run["raw"]["ball_boxes_detected"] == 7
    assert run["filtered"]["ball_boxes_detected"] == 6
    assert run["config_file"] == "cfg.json"


def test_from_raw_refuses_thresholds_below_the_saved_confidence(tmp_path):
    raw_run(tmp_path / "run1", conf=0.3)
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps({"class_map": {"0": "ball", "1": "player"},
                                  "thresholds": {"player": 0.25, "ball": 0.2}}))
    with pytest.raises(SystemExit, match="above the lowest"):
        infer.main(["--from-raw", str(tmp_path / "run1"), "--config", str(config),
                    "--out", str(tmp_path / "run2")])


def test_scene_cut_detection():
    np = pytest.importorskip("numpy")
    dark = np.full((36, 64), 20, dtype="uint8")
    bright = np.full((36, 64), 200, dtype="uint8")
    assert infer.is_cut(dark, bright, 30) is True
    assert infer.is_cut(dark, dark + 5, 30) is False
    assert infer.is_cut(None, bright, 30) is False        # first frame
    assert infer.is_cut(dark, bright, None) is False      # switched off
