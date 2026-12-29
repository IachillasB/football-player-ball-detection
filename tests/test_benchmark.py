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
