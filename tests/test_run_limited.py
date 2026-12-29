import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_command_that_ends_keeps_its_exit_code():
    rl = load("run_limited")
    assert rl.run_limited([sys.executable, "-c", "raise SystemExit(0)"], 20) == 0
    assert rl.main(["--limit-s", "20", "--", sys.executable, "-c", "raise SystemExit(5)"]) == 5


def test_a_command_that_never_ends_is_stopped_at_the_limit():
    rl = load("run_limited")
    start = time.time()
    code = rl.run_limited([sys.executable, "-c", "import time; time.sleep(60)"], 1.0)
    assert code == 124 and time.time() - start < 20


def test_the_memory_verdict_is_the_budget_and_nothing_else():
    bp = load("blank_pass_memory")
    assert bp.verdict(5632, 5632) == "within the budget"
    assert bp.verdict(5633, 5632) == "above the budget"


def test_the_memory_record_holds_this_process_only():
    """The record is published and holds this process's own figures only: the script
    must not ask for anything else and no committed record may carry it."""
    import glob
    import json
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "scripts", "blank_pass_memory.py"), encoding="utf-8") as f:
        source = f.read()
    for word in ("mem_get_info", "card_total", "card_free", "nvidia-smi"):
        assert word not in source, word
    for path in glob.glob(os.path.join(root, "docs", "clip-memory", "*.json")):
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        assert not [k for k in record if k.startswith("card_") or "free" in k], path
