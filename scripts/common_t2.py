"""Shared helpers for the training scripts (train_run.py, run_queue.py, eval_r0.py).

Importing this module sets YOLO_CONFIG_DIR to <repo>/.ultralytics (unless it is already
set), so it must be imported before ultralytics.
"""
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

RUNS = ROOT / "runs"
LOGS = ROOT / "logs"
WEIGHTS = ROOT / "weights"
RESULTS_CSV = ROOT / "results.csv"
MANIFEST = ROOT / "data_manifest" / "manifest.csv"
CLASS_IDS = {"ball": 0, "player": 1}  # DATA.md, class mapping

COLUMNS = [
    "run_id", "git_commit", "config", "data_manifest_sha256", "model", "imgsz", "batch",
    "optimizer", "lr0", "epochs_done", "best_epoch", "seed", "changed_from_baseline",
    "player_ap50", "player_ap50_95", "ball_ap50", "ball_ap50_95", "train_minutes",
    "peak_vram_mb", "status",
]


def rel(path):
    """Path relative to the repository root, with forward slashes."""
    try:
        return Path(os.path.relpath(Path(path).resolve(), ROOT)).as_posix()
    except ValueError:  # another drive: a file outside the repository
        return Path(path).name


def git_commit():
    """HEAD, with '-dirty' if a tracked file under configs/ or scripts/ differs from it."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "configs", "scripts"],
            cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def manifest_sha256():
    h = hashlib.sha256()
    with open(MANIFEST, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_row(row, csv_path=RESULTS_CSV):
    """Append one row; write the header first if the file is new."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {} if default is None else default


def write_json(path, obj):
    """Write through a temporary file so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    for _ in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # a reader has the file open (Windows)
            time.sleep(0.2)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())


def per_class(metrics, class_ids):
    """{name: (ap50, ap50_95)} from an Ultralytics DetMetrics, for the given {name: id}."""
    idx = [int(i) for i in metrics.box.ap_class_index]
    out = {}
    for name, cid in class_ids.items():
        if cid in idx:
            i = idx.index(cid)
            out[name] = (float(metrics.box.ap50[i]), float(metrics.box.ap[i]))
        else:
            out[name] = (0.0, 0.0)
    return out


def fmt(x):
    return "%.4f" % x


def load_yaml(path):
    """Read a YAML file with the parser that ships with Ultralytics (PyYAML is not installed)."""
    from ultralytics.utils import YAML
    return YAML.load(str(path))
