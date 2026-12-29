"""Tests of the stage clock in infer.detect_video and of the precision read-back.

torch, OpenCV and Ultralytics are replaced by small stand-ins, and so is the clock: each
stand-in moves a counter forward by a known amount, so the test knows what every stage
must report. Runs in CI without any of the real packages.
"""
import sys
import types

import pytest

import infer

DECODE_S, CUT_CHECK_S, DETECT_S, TRACK_S = 0.003, 0.0, 0.010, 0.002
MODEL_MS = 7.5
FRAMES = 6


class Clock:
    now = 100.0

    @classmethod
    def advance(cls, seconds):
        cls.now += seconds


class Boxes:
    """Two detections per frame: class 1 (player) and class 0 (ball)."""
    cls, conf = [1, 0], [0.9, 0.6]
    xyxy = [[10.0, 10.0, 50.0, 90.0], [100.0, 100.0, 108.0, 108.0]]

    def cpu(self):
        return self

    def numpy(self):
        return self

    def __getitem__(self, rows):
        return rows


class Result:
    boxes = Boxes()
    speed = {"preprocess": 1.0, "inference": MODEL_MS, "postprocess": 1.0}


def install_stand_ins(monkeypatch, fp16):
    class Capture:
        def __init__(self, path):
            self.left = FRAMES

        def isOpened(self):
            return True

        def get(self, prop):
            return {"fps": 25.0, "w": 1280, "h": 720}[prop]

        def read(self):
            if not self.left:
                return False, None
            self.left -= 1
            Clock.advance(DECODE_S)
            return True, object()

        def release(self):
            pass

    class Model:
        names = {0: "ball", 1: "player"}

        def __init__(self, weights):
            self.predictor = None

        def predict(self, image, **kwargs):
            Clock.advance(DETECT_S)
            self.predictor = types.SimpleNamespace(model=types.SimpleNamespace(fp16=fp16))
            return [Result()]

    class Tracker:
        def __init__(self, args):
            pass

        def update(self, boxes, image):
            Clock.advance(TRACK_S)
            return [[0, 0, 0, 0, 1, 0.9, 1, 0]]   # track id 1 for row 0

    cv2 = types.SimpleNamespace(VideoCapture=Capture, CAP_PROP_FPS="fps",
                                CAP_PROP_FRAME_WIDTH="w", CAP_PROP_FRAME_HEIGHT="h")
    torch = types.SimpleNamespace(
        __version__="0", cuda=types.SimpleNamespace(is_available=lambda: False))
    ultralytics = types.ModuleType("ultralytics")
    ultralytics.__version__, ultralytics.YOLO = "0", Model
    trackers = types.ModuleType("ultralytics.trackers")
    byte_tracker = types.ModuleType("ultralytics.trackers.byte_tracker")
    byte_tracker.BYTETracker = Tracker
    utils = types.ModuleType("ultralytics.utils")
    utils.IterableSimpleNamespace = types.SimpleNamespace
    for name, module in (("cv2", cv2), ("torch", torch), ("ultralytics", ultralytics),
                         ("ultralytics.trackers", trackers),
                         ("ultralytics.trackers.byte_tracker", byte_tracker),
                         ("ultralytics.utils", utils)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(infer.time, "perf_counter", lambda: Clock.now)


def run(monkeypatch, timings, fp16=False):
    install_stand_ins(monkeypatch, fp16)
    config = infer.check_config({"class_map": {"0": "ball", "1": "player"}})
    return infer.detect_video("clip.mp4", "w.pt", config, "cpu", None, timings)


def test_each_stage_reports_its_own_time_and_the_total_covers_them_all(monkeypatch):
    timings = []
    meta, frames, cuts = run(monkeypatch, timings)
    assert len(timings) == len(frames) == FRAMES
    for t in timings:
        assert t["decode_ms"] == pytest.approx(DECODE_S * 1000)
        assert t["detect_ms"] == pytest.approx(DETECT_S * 1000)
        assert t["track_ms"] == pytest.approx(TRACK_S * 1000)
        assert t["model_ms"] == MODEL_MS            # the forward pass, from Ultralytics
        # Decoding, detection and tracking are all inside the total: nothing is left out.
        assert t["total_ms"] == pytest.approx((DECODE_S + DETECT_S + TRACK_S) * 1000)
        assert t["model_ms"] < t["detect_ms"] < t["total_ms"]
    # The per-frame clocks add up to the wall clock of the loop.
    assert sum(t["total_ms"] for t in timings) / 1000 == pytest.approx(
        meta["detect_stage_seconds"], abs=0.01)


def test_timing_changes_nothing_in_the_detections(monkeypatch):
    with_clock = run(monkeypatch, [])
    without = run(monkeypatch, None)
    assert with_clock[1] == without[1] and with_clock[2] == without[2]
    assert with_clock[1][0]["objects"][0]["track_id"] == 1


def test_precision_is_read_back_from_the_loaded_model(monkeypatch, capsys):
    meta = run(monkeypatch, None, fp16=False)[0]
    assert meta["precision"] == "fp32" and meta["precision_asked"] == "fp32"
    assert "WARNING" not in capsys.readouterr().out
    # The stand-in model says FP16 although FP32 was asked: the report follows the model.
    meta = run(monkeypatch, None, fp16=True)[0]
    assert meta["precision"] == "fp16" and meta["precision_asked"] == "fp32"
    assert "WARNING" in capsys.readouterr().out


def test_precision_is_unknown_when_the_backend_does_not_say():
    assert infer.loaded_precision(types.SimpleNamespace(predictor=None)) == "unknown"
    backend = types.SimpleNamespace(model=types.SimpleNamespace(fp16=True))
    assert infer.loaded_precision(types.SimpleNamespace(predictor=backend)) == "fp16"
