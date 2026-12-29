"""Region of interest and start frame in infer.detect_video, with the stand-ins of
test_infer_timings.py (no torch, OpenCV or Ultralytics needed)."""
import sys

import pytest

import infer
import postprocess as pp
from test_infer_timings import FRAMES, install_stand_ins


class Image:
    """Remembers how it was sliced."""
    def __init__(self, cut=None):
        self.cut = cut

    def __getitem__(self, key):
        return Image(key)


def run(monkeypatch, detect=None, **kwargs):
    install_stand_ins(monkeypatch, False)
    seen = []
    cv2, ultralytics = sys.modules["cv2"], sys.modules["ultralytics"]
    base_capture, base_model = cv2.VideoCapture, ultralytics.YOLO

    class Capture(base_capture):
        def read(self):
            ok, _ = super().read()
            return ok, Image() if ok else None

    class Model(base_model):
        def predict(self, image, **kw):
            seen.append(image.cut)
            return super().predict(image, **kw)

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(ultralytics, "YOLO", Model)
    config = infer.check_config({"class_map": {"0": "ball", "1": "player"},
                                 "detect": detect or {}})
    meta, frames, cuts = infer.detect_video("clip.mp4", "w.pt", config, "cpu", **kwargs)
    return meta, frames, seen


def test_without_a_region_the_whole_frame_is_used(monkeypatch):
    meta, frames, seen = run(monkeypatch)
    assert seen == [None] * FRAMES
    assert meta["roi"] is None and meta["analysed_width"] == meta["width"] == 1280
    assert frames[0]["objects"][0]["xyxy"] == [10.0, 10.0, 50.0, 90.0]


def test_the_region_is_cut_out_and_boxes_are_written_in_whole_frame_pixels(monkeypatch):
    meta, frames, seen = run(monkeypatch, {"roi": [200, 100, 640, 320]})
    assert seen[0] == (slice(100, 420), slice(200, 840))
    assert meta["roi"] == [200, 100, 640, 320] and meta["analysed_width"] == 640
    player, ball = frames[0]["objects"]
    assert player["xyxy"] == [210.0, 110.0, 250.0, 190.0]
    assert ball["xyxy"] == [300.0, 200.0, 308.0, 208.0]


def test_a_region_larger_than_the_video_is_refused(monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, {"roi": [1000, 0, 640, 320]})


def test_start_frame_skips_frames_but_keeps_the_numbers_of_the_video(monkeypatch):
    meta, frames, seen = run(monkeypatch, start_frame=2, max_frames=3)
    assert [fr["frame"] for fr in frames] == [2, 3, 4]
    assert frames[0]["time_s"] == 0.08
    assert meta["start_frame"] == 2 and meta["frames"] == 3 and len(seen) == 3


def test_bad_regions_are_configuration_errors():
    good = {"class_map": {"0": "ball", "1": "player"}}
    for roi in ([0, 0, 640], [0, 0, 0, 320], [-1, 0, 640, 320], [0.5, 0, 640, 320], "all"):
        with pytest.raises(pp.ConfigError):
            infer.check_config({**good, "detect": {"roi": roi}})


def test_the_run_records_the_hash_of_the_weights_file(monkeypatch, tmp_path):
    import hashlib
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"some weights")
    install_stand_ins(monkeypatch, False)
    config = infer.check_config({"class_map": {"0": "ball", "1": "player"}})
    meta, _, _ = infer.detect_video("clip.mp4", str(weights), config, "cpu")
    assert meta["weights"] == "best.pt"
    assert meta["weights_sha256"] == hashlib.sha256(b"some weights").hexdigest()
    meta, _, _ = infer.detect_video("clip.mp4", "missing.pt", config, "cpu")
    assert meta["weights_sha256"] is None
