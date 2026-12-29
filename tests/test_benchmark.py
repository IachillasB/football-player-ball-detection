"""Tests for the arithmetic of benchmark.py. No torch, no video, no clock."""
import pytest

import benchmark


def frame(total, model, decode=1.0, detect=None, track=0.5):
    return {"total_ms": total, "model_ms": model, "decode_ms": decode,
            "detect_ms": total - decode - track if detect is None else detect,
            "track_ms": track}


def test_model_only_and_end_to_end_are_separate_figures():
    timings = [frame(total=20.0, model=5.0)] * 200
    s = benchmark.summarise(timings, filter_seconds=0.0, warmup=0)
    assert s["timed_frames"] == 200
    assert s["end_to_end_fps"] == 50.0          # 20 ms per frame
    assert s["model_only_fps"] == 200.0         # 5 ms per frame
    assert s["end_to_end_median_ms"] == 20.0
    assert s["model_only_median_ms"] == 5.0
    assert s["stage_median_ms"]["decode_ms"] == 1.0
    assert s["stage_median_ms"]["track_ms"] == 0.5


def test_warmup_frames_are_not_counted():
    slow_start = [frame(total=500.0, model=400.0)] * 20
    timings = slow_start + [frame(total=10.0, model=4.0)] * 100
    s = benchmark.summarise(timings, filter_seconds=0.0, warmup=20)
    assert s["timed_frames"] == 100
    assert s["end_to_end_fps"] == 100.0
    assert s["model_only_fps"] == 250.0
    counted = benchmark.summarise(timings, filter_seconds=0.0, warmup=0)
    assert counted["end_to_end_fps"] < 15


def test_filter_time_is_shared_out_over_all_frames_and_counts_end_to_end_only():
    timings = [frame(total=10.0, model=4.0)] * 120
    # 0.6 s for 120 frames is 5 ms per frame: 10 ms becomes 15 ms.
    s = benchmark.summarise(timings, filter_seconds=0.6, warmup=20)
    assert s["stage_median_ms"]["filter_ms"] == 5.0
    assert s["end_to_end_median_ms"] == 15.0
    assert s["end_to_end_fps"] == pytest.approx(66.67, abs=0.01)
    assert s["model_only_fps"] == 250.0


def test_fps_is_frames_over_total_time_not_the_mean_of_rates():
    timings = [frame(total=10.0, model=2.0)] * 100 + [frame(total=30.0, model=6.0)] * 100
    s = benchmark.summarise(timings, filter_seconds=0.0, warmup=0)
    assert s["end_to_end_fps"] == 50.0          # 200 frames in 4 s
    assert s["model_only_fps"] == 250.0         # 200 frames in 0.8 s


def test_p95_reports_the_slow_tail():
    timings = [frame(total=10.0, model=4.0)] * 90 + [frame(total=50.0, model=40.0)] * 10
    s = benchmark.summarise(timings, filter_seconds=0.0, warmup=0)
    assert s["end_to_end_median_ms"] == 10.0
    assert s["end_to_end_p95_ms"] == 50.0
    assert s["model_only_p95_ms"] == 40.0


def test_too_few_timed_frames_is_refused():
    timings = [frame(total=10.0, model=4.0)] * 119
    with pytest.raises(benchmark.TooFewFrames):
        benchmark.summarise(timings, filter_seconds=0.0, warmup=20)
    assert benchmark.summarise(timings + timings[:1], 0.0, 20)["timed_frames"] == 100
    with pytest.raises(benchmark.TooFewFrames):
        benchmark.summarise(timings[:20], filter_seconds=0.0, warmup=20, min_frames=1)
    with pytest.raises(ValueError):
        benchmark.summarise(timings, filter_seconds=0.0, warmup=-1)


def test_smoke_runs_may_be_short():
    timings = [frame(total=10.0, model=4.0)] * 25
    s = benchmark.summarise(timings, filter_seconds=0.0, warmup=20, min_frames=1)
    assert s["timed_frames"] == 5


def test_headline_is_the_median_of_the_repeats():
    def repeat(fps):
        return {"end_to_end_fps": fps, "end_to_end_median_ms": 1000 / fps,
                "end_to_end_p95_ms": 1.0, "model_only_fps": 2 * fps,
                "model_only_median_ms": 1.0, "model_only_p95_ms": 1.0}
    c = benchmark.combine([repeat(40.0), repeat(90.0), repeat(50.0)])
    assert c["end_to_end_fps"] == 50.0
    assert c["model_only_fps"] == 100.0


def test_output_names_what_the_end_to_end_figure_leaves_out():
    assert "drawing and video encoding" in benchmark.EXCLUDED
    assert "model loading" in benchmark.EXCLUDED
    assert any("tracker" in item for item in benchmark.INCLUDED)
    assert any("offline" in item for item in benchmark.INCLUDED)


META = {"device": "Some GPU", "precision": "fp16", "video": "clip.mp4", "width": 1280,
        "height": 720, "fps": 25.0, "weights": "best.pt", "python": "3.12",
        "torch": "2", "ultralytics": "8"}
CONFIG = {"class_map": {"0": "ball", "1": "player"},
          "detect": {"imgsz": 960, "conf": 0.05, "precision": 16}, "tracker": {},
          "cut_threshold": None, "thresholds": {}, "player": {},
          "ball": {"min_hits": 3, "max_gap_s": 0.2}}
REPEAT = {"end_to_end_fps": 50.0, "end_to_end_median_ms": 20.0, "end_to_end_p95_ms": 21.0,
          "model_only_fps": 100.0, "model_only_median_ms": 10.0, "model_only_p95_ms": 11.0}


def result(meta=META, on_gpu=True, smoke=False):
    return benchmark.build_result(meta, CONFIG, [REPEAT], on_gpu, "c.json", 20, 500, smoke)


def test_a_smoke_run_is_never_marked_as_a_result():
    smoke = result(smoke=True)
    assert smoke["is_a_result"] is False
    assert any("smoke" in w for w in smoke["warnings"])
    real = result()
    assert real["is_a_result"] is True
    assert "warnings" not in real


def test_precision_is_the_one_the_model_ran_at_and_a_mismatch_is_a_warning():
    assert result()["precision"] == "fp16"
    fell_back = result(meta={**META, "precision": "fp32"})
    assert fell_back["precision"] == "fp32"
    assert fell_back["precision_asked"] == "fp16"
    assert any("fp16 was asked" in w and "fp32" in w for w in fell_back["warnings"])


def test_output_carries_every_setting_and_no_processor_model():
    r = result()
    assert r["imgsz"] == 960 and r["batch"] == 1
    assert r["config"]["detect"] == CONFIG["detect"]
    assert set(r["config"]) == {"class_map", "detect", "tracker", "cut_threshold",
                                "thresholds", "player", "ball"}
    assert r["device"] == "Some GPU"
    assert result(meta={**META, "device": "Some Processor 9000"}, on_gpu=False)["device"] == "cpu"
