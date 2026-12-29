"""Each tuning run must differ from the baseline in the declared keys only."""
from pathlib import Path

import pytest

# CI has no training tools, so this file is skipped there. PyYAML is not in the pinned
# environment; the parser that ships with Ultralytics reads the configs, as in training.
YAML = pytest.importorskip("ultralytics.utils").YAML

RUNS = Path(__file__).resolve().parents[1] / "configs" / "runs"
NAMES = ["r1_baseline", "r2_960", "r3_lr", "r4_aug", "r5_1280", "r1_seed1"]


def load(name):
    return YAML.load(str(RUNS / (name + ".yaml")))


def test_baseline_is_explicit():
    t = load("r1_baseline")["train"]
    assert t["optimizer"] == "AdamW" and t["lr0"] == 0.001
    assert t["imgsz"] == 640 and t["batch"] == 16
    assert t["seed"] == 0 and t["deterministic"] is True and t["amp"] is True
    assert t["plots"] is False


@pytest.mark.parametrize("name", NAMES)
def test_run_id_matches_file_and_no_early_stop(name):
    cfg = load(name)
    assert cfg["run_id"] == name
    assert cfg["train"]["patience"] == cfg["train"]["epochs"]
    assert str(cfg["train"]["optimizer"]).lower() != "auto"
    assert cfg["train"].get("split", "val") == "val"


@pytest.mark.parametrize("name", NAMES[1:])
def test_only_declared_keys_differ(name):
    base, cfg = load("r1_baseline")["train"], load(name)
    assert set(cfg["train"]) == set(base)
    differ = sorted(k for k in base if cfg["train"][k] != base[k])
    assert differ == sorted(cfg["changed_keys"]) and differ
