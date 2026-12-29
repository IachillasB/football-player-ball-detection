"""Append GPU memory samples, per process, to logs/gpu_history.csv (never overwritten).

Usage:
    python scripts/gpu_history.py                 # one sample
    python scripts/gpu_history.py --interval 20   # a sample every 20 s until stopped
    python scripts/gpu_history.py --interval 20 --until-file logs/trial.done

scripts/run_queue.py calls sample() every 20 seconds while a run is training, so that an
out-of-memory error can later be set against what was on the GPU at that moment.

On Windows (WDDM) nvidia-smi does not report memory per process, so the per-process
figures come from the Windows performance counter "GPU Process Memory / Dedicated Usage"
(read with typeperf). The total comes from nvidia-smi. One row per process that holds at
least MIN_MB, plus one row with pid 0 and name "TOTAL (nvidia-smi)".

Columns: time, pid, name, adapter, dedicated_mb, gpu_util_percent
The file is a record of the training machine, so logs/ stays out of git.
Reads no dataset file. Standard library only.
"""
import argparse
import csv
import io
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "logs" / "gpu_history.csv"
MIN_MB = 20
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
COUNTER = r"\GPU Process Memory(*)\Dedicated Usage"
INSTANCE = re.compile(r"pid_(\d+)_luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)")


def _run(cmd, timeout=30):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              creationflags=NO_WINDOW).stdout
    except Exception:
        return ""


def parse_typeperf(text):
    """[(pid, adapter, megabytes)] from the CSV that typeperf prints for one sample."""
    rows = [r for r in csv.reader(io.StringIO(text)) if len(r) > 1]
    if len(rows) < 2:
        return []
    out = []
    for head, value in zip(rows[0][1:], rows[1][1:]):
        m = INSTANCE.search(head)
        try:
            mb = float(value) / 2 ** 20
        except ValueError:
            continue
        if m:
            out.append((int(m.group(1)), m.group(2), mb))
    return out


def process_names():
    names = {}
    for r in csv.reader(io.StringIO(_run(["tasklist", "/FO", "CSV", "/NH"]))):
        if len(r) > 1 and r[1].isdigit():
            names[int(r[1])] = r[0]
    return names


def sample(path=HISTORY):
    """Append one sample. Returns the number of rows written; never raises."""
    try:
        now = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        total = _run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                      "--format=csv,noheader,nounits"]).strip().split(",")
        procs = parse_typeperf(_run(["typeperf", COUNTER, "-sc", "1"]))
        names = process_names() if procs else {}
        rows = []
        if len(total) == 2:
            rows.append([now, 0, "TOTAL (nvidia-smi)", "", total[0].strip(), total[1].strip()])
        for pid, adapter, mb in sorted(procs, key=lambda p: -p[2]):
            if mb >= MIN_MB:
                rows.append([now, pid, names.get(pid, "?"), adapter, "%.0f" % mb, ""])
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(["time", "pid", "name", "adapter", "dedicated_mb", "gpu_util_percent"])
            w.writerows(rows)
        return len(rows)
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--interval", type=float, default=0, help="seconds; 0 = one sample")
    ap.add_argument("--until-file", help="stop when this file exists")
    ap.add_argument("--out", default=str(HISTORY))
    args = ap.parse_args()
    while True:
        t = time.time()
        n = sample(args.out)
        if not args.interval:
            print("rows written:", n)
            return 0
        if args.until_file and Path(args.until_file).exists():
            return 0
        time.sleep(max(1.0, args.interval - (time.time() - t)))


if __name__ == "__main__":
    sys.exit(main())
