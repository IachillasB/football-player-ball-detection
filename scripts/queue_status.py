"""Print where the training queue is: status file, tail of the current log, nvidia-smi.

Usage:
    python scripts/queue_status.py
Reads logs/ and runs/*/run_state.json only. Starts nothing and changes nothing.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def tail(path, n=12):
    try:
        data = path.read_bytes()[-20000:].decode("utf-8", "replace")
    except OSError:
        return ["(no log yet)"]
    # progress bars rewrite one line with carriage returns; keep the last state of each
    lines = [l.split("\r")[-1].rstrip() for l in data.split("\n")]
    lines = [l.replace("\x1b[K", "") for l in lines if l.strip()]
    # keep text lines, and of each block of progress-bar updates only the last one
    kept = [l for i, l in enumerate(lines)
            if "it/s" not in l or i + 1 == len(lines) or "it/s" not in lines[i + 1]]
    return kept[-n:]


def alive(pid):
    if not pid:
        return False
    out = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    return ('"%d"' % pid) in out


def main():
    try:
        status = json.loads((LOGS / "queue_status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("no logs/queue_status.json: the queue has not been started")
        status = {}
    if status:
        print("queue: %s | started %s | ended %s | updated %s" % (
            status.get("state"), status.get("started"), status.get("ended") or "-",
            status.get("updated")))
        print("queue pid %s alive: %s | training pid %s alive: %s" % (
            status.get("queue_pid"), alive(status.get("queue_pid")),
            status.get("current_pid"), alive(status.get("current_pid"))))
        for r in status.get("runs", []):
            print("  %-12s %-22s epoch %s of %s | start %s | end %s | est %s min" % (
                r.get("run_id"), r.get("status"), r.get("epoch", 0), r.get("epochs", "?"),
                r.get("start", "-"), r.get("end") or "-", r.get("est_minutes", "?")))
        cur = status.get("current_run")
        if cur:
            st = ROOT / "runs" / cur / "run_state.json"
            if st.exists():
                print("\nrun state:", st.read_text(encoding="utf-8").replace("\n", " "))
            print("\n--- tail of logs/%s.log ---" % cur)
            print("\n".join(tail(LOGS / (cur + ".log"))))
    print("\n--- tail of logs/queue.log ---")
    print("\n".join(tail(LOGS / "queue.log", 8)))
    results = ROOT / "results.csv"
    if results.exists():
        print("\n--- results.csv ---")
        print(results.read_text(encoding="utf-8").rstrip())
    print("\n--- nvidia-smi ---")
    try:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    except OSError as e:
        print("nvidia-smi could not be run:", e)


if __name__ == "__main__":
    main()
