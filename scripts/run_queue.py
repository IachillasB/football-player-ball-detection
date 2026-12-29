"""Run the training queue: the runs in configs/runs/queue.yaml, in order, one at a time.

Usage (from anywhere):
    python scripts/run_queue.py              # run the queue
    python scripts/run_queue.py --dry-run    # checks only; says what would run
    python scripts/run_queue.py --detached   # also send this script's own output to logs/queue.out

- Each run is a subprocess of scripts/train_run.py with its output in logs/<run_id>.log.
- A run with runs/<run_id>/DONE is skipped; an unfinished one resumes from its last.pt.
- A failed run is recorded (train_run.py appends the row) and the queue goes on. A run
  that failed with a checkpoint on disk is resumed once. A run with `oom_retry_batch`
  that failed with out-of-memory is restarted once with that batch; the failed attempt's
  folder is kept under a new name.
- logs/queue_status.json holds the state; docs/agent-log/gpu-queue.md is rewritten from it.
- While it runs, Windows is asked not to sleep (SetThreadExecutionState); the request is
  cleared at exit. No system power setting is changed.
- Pause: create the file logs/PAUSE. The running training stops after the epoch it is
  in (validated and saved), its process exits and frees the GPU, and the queue waits.
  Delete logs/PAUSE and the queue resumes the run from last.pt within 20 seconds. Every
  pause and resume is noted with its time. No new run starts while the file exists.
- While the queue runs, per-process GPU memory is appended every 20 seconds to
  logs/gpu_history.csv (scripts/gpu_history.py).
- Refuses to start if another queue holds logs/queue.lock or if nvidia-smi shows a Python
  process on the GPU.
- This script reads no dataset file at all; the test split is never read.
"""
import argparse
import atexit
import ctypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import common_t2 as c
import gpu_history

QUEUE_YAML = c.ROOT / "configs" / "runs" / "queue.yaml"
STATUS = c.LOGS / "queue_status.json"
LOCK = c.LOGS / "queue.lock"
QUEUE_MD = c.ROOT / "docs" / "agent-log" / "gpu-queue.md"
POLL_SECONDS = 20
GPU_HISTORY_SECONDS = 20
EXIT_GRACE_SECONDS = 120   # time a finished training process gets to exit by itself
STALL_SECONDS = 20 * 60    # no log output for this long counts as a hang
MAX_RESUMES = 3            # per run, after failures with a checkpoint on disk
RETRY_WAIT_SECONDS = 60
EXTRA_ARGS = []            # extra arguments for train_run.py (tests only)
PAUSE_FILE = c.LOGS / "PAUSE"
PAUSE_EXIT = 75            # exit code of train_run.py when it stops for a pause
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log(msg):
    line = "%s  %s" % (c.now(), msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    with open(c.LOGS / "queue.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def pid_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    out = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/FO", "CSV", "/NH"],
                         capture_output=True, text=True, creationflags=NO_WINDOW).stdout
    return ('"%d"' % pid) in out


def gpu_python_processes():
    """Python processes that nvidia-smi lists on the GPU (another training, most likely)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW).stdout
    except Exception as e:
        log("nvidia-smi could not be run: %s" % type(e).__name__)
        return []
    return [l.strip() for l in out.splitlines() if "python" in l.lower()]


def gpu_snapshot():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=60,
            creationflags=NO_WINDOW).stdout.strip()
        return out
    except Exception:
        return ""


def gpu_history_loop():
    """Runs in a background thread for the life of the queue, pauses included."""
    while True:
        t = time.time()
        gpu_history.sample()
        time.sleep(max(1.0, GPU_HISTORY_SECONDS - (time.time() - t)))


def keep_awake(on):
    if os.name == "nt":
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))


def write_md(status):
    lines = [
        "# GPU queue",
        "",
        "Written by `scripts/run_queue.py` from `logs/queue_status.json`; do not edit by hand.",
        "Times are UTC. One job at a time.",
        "",
        "- Queue state: **%s**" % status.get("state", ""),
        "- Queue started: %s" % status.get("started", ""),
        "- Queue ended: %s" % status.get("ended", ""),
        "- Last update: %s" % status.get("updated", ""),
        "",
        "| Run | Config | Estimated minutes | Start | End | Epochs done | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in status.get("runs", []):
        lines.append("| %s | `%s` | %s | %s | %s | %s | %s |" % (
            r["run_id"], r["config"], r.get("est_minutes", ""), r.get("start", ""),
            r.get("end", ""), "%s of %s" % (r.get("epoch", 0), r.get("epochs", "")),
            r.get("status", "")))
    notes = [n for r in status.get("runs", []) for n in r.get("notes", [])]
    if notes:
        lines += ["", "## Notes", ""] + ["- " + n for n in notes]
    QUEUE_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(QUEUE_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def save(status):
    status["updated"] = c.now()
    c.write_json(STATUS, status)
    write_md(status)


def log_has_oom(log_path, offset):
    try:
        with open(log_path, "rb") as f:
            f.seek(offset)
            return b"out of memory" in f.read().lower()
    except OSError:
        return False


def run_once(entry, rec, status, batch=None):
    """Start train_run.py for one config and wait for it. Returns (exit code, log offset)."""
    run_id = rec["run_id"]
    run_dir = c.RUNS / run_id
    log_path = c.LOGS / (run_id + ".log")
    offset = log_path.stat().st_size if log_path.exists() else 0
    cmd = [sys.executable, str(c.ROOT / "scripts" / "train_run.py"),
           str(c.ROOT / entry["config"])]
    cmd += EXTRA_ARGS
    if batch:
        cmd += ["--batch", str(batch)]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    if (run_dir / "FAILED").exists():  # marker of an earlier attempt
        (run_dir / "FAILED").unlink()
    with open(log_path, "ab") as out:
        out.write(("\n===== %s  attempt started by run_queue.py%s =====\n"
                   % (c.now(), " (batch %s)" % batch if batch else "")).encode("utf-8"))
        out.flush()
        proc = subprocess.Popen(cmd, cwd=c.ROOT, env=env, stdout=out,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                creationflags=NO_WINDOW)
        rec["pid"] = proc.pid
        status["current_pid"] = proc.pid
        save(status)
        marked_at = None
        while proc.poll() is None:
            time.sleep(POLL_SECONDS)
            # Watchdog. Only ever stops the training process this queue started.
            why = None
            if any((run_dir / m).exists() for m in ("DONE", "FAILED", "PAUSED")):
                marked_at = marked_at or time.time()
                if time.time() - marked_at > EXIT_GRACE_SECONDS:
                    why = "did not exit after writing its result"
            elif time.time() - log_path.stat().st_mtime > STALL_SECONDS:
                why = "wrote nothing to its log for %d minutes" % (STALL_SECONDS // 60)
            if why and proc.poll() is None:
                note = "%s: training process %s; stopped by the queue at %s" \
                    % (run_id, why, c.now())
                rec.setdefault("notes", []).append(note)
                log(note)
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True, creationflags=NO_WINDOW)
                proc.wait(timeout=60)
                break
            st = c.read_json(run_dir / "run_state.json")
            if st.get("run_id") == run_id:
                rec["epoch"] = st.get("epoch", rec.get("epoch", 0))
                rec["epochs"] = st.get("epochs", rec.get("epochs", ""))
                status["current_epoch"] = rec["epoch"]
            status["gpu"] = gpu_snapshot()
            save(status)
    status["current_pid"] = None
    st = c.read_json(run_dir / "run_state.json")
    if st.get("run_id") == run_id:
        rec["epoch"] = st.get("epoch", rec.get("epoch", 0))
    return proc.returncode, offset


def wait_while_paused(rec, status, what):
    """Block while logs/PAUSE exists. Returns True if there was a pause."""
    if not PAUSE_FILE.exists():
        return False
    run_id = rec["run_id"]
    note = "%s: paused at %s (%s); waiting for logs/PAUSE to be removed" % (run_id, c.now(), what)
    rec.setdefault("notes", []).append(note)
    log(note)
    before = rec.get("status", "")
    rec["status"] = "paused"
    status["state"] = "paused"
    save(status)
    while PAUSE_FILE.exists():
        time.sleep(POLL_SECONDS)
    note = "%s: pause ended at %s" % (run_id, c.now())
    rec["notes"].append(note)
    log(note)
    rec["status"] = before
    status["state"] = "running"
    save(status)
    return True


def run_entry(entry, rec, status):
    cfg = c.load_yaml(c.ROOT / entry["config"])
    run_id = cfg["run_id"]
    run_dir = c.RUNS / run_id
    rec["epochs"] = cfg["train"]["epochs"]
    if (run_dir / "DONE").exists():
        rec["status"] = "done"
        rec.setdefault("notes", []).append("%s: already done, skipped at %s" % (run_id, c.now()))
        log("%s already done, skipped" % run_id)
        return
    wait_while_paused(rec, status, "before the run started")
    resumed = (run_dir / "weights" / "last.pt").exists()
    rec.update(status="running" + (" (resumed)" if resumed else ""), end="")
    rec.setdefault("start", c.now())
    status.update(current_run=run_id, current_epoch=rec.get("epoch", 0))
    save(status)
    log("%s started%s" % (run_id, " (resuming)" if resumed else ""))

    batch = None
    resumes = 0
    retried_oom = False
    while True:
        code, offset = run_once(entry, rec, status, batch)
        if (run_dir / "DONE").exists():  # the row is written, whatever the exit code
            rec["status"] = "done"
            break
        if (run_dir / "PAUSED").exists() and not (run_dir / "FAILED").exists():
            # train_run.py stopped after an epoch because logs/PAUSE exists; not a failure
            st = c.read_json(run_dir / "run_state.json")
            if not wait_while_paused(rec, status, "stopped " + str(st.get("paused_at", ""))):
                log("%s: logs/PAUSE already removed; resuming" % run_id)
            rec["status"] = "running (resumed after pause)"
            save(status)
            continue
        if not (run_dir / "FAILED").exists():  # died without writing its row
            subprocess.run([sys.executable, str(c.ROOT / "scripts" / "train_run.py"),
                            str(c.ROOT / entry["config"]), "--record-failure",
                            "process ended with exit code %s and no result" % code]
                           + EXTRA_ARGS,
                           cwd=c.ROOT, creationflags=NO_WINDOW)
        reason = (run_dir / "FAILED").read_text(encoding="utf-8").strip() \
            if (run_dir / "FAILED").exists() else "exit code %s" % code
        log("%s failed: %s" % (run_id, reason))
        oom = log_has_oom(c.LOGS / (run_id + ".log"), offset)
        has_ckpt = (run_dir / "weights" / "last.pt").exists()
        # Out of memory before any epoch finished: the batch does not fit. Later than
        # that the batch has been shown to fit, so the run is resumed as it is.
        if oom and not has_ckpt and entry.get("oom_retry_batch") and not retried_oom:
            retried_oom = True
            batch = int(entry["oom_retry_batch"])
            kept = c.RUNS / ("%s_oom_%s" % (run_id, time.strftime("%Y%m%d_%H%M%S", time.gmtime())))
            os.replace(run_dir, kept)
            note = "%s: out of memory; restarted with batch %d, failed attempt kept in runs/%s" \
                % (run_id, batch, kept.name)
            rec.setdefault("notes", []).append(note)
            rec["epoch"] = 0
            log(note)
            continue
        if has_ckpt and resumes < MAX_RESUMES:
            resumes += 1
            note = "%s: failed at %s (%s); resume %d of %d from last.pt" \
                % (run_id, c.now(), reason[:160], resumes, MAX_RESUMES)
            rec.setdefault("notes", []).append(note)
            log(note)
            time.sleep(RETRY_WAIT_SECONDS)
            continue
        rec["status"] = reason[:120]
        break
    rec["end"] = c.now()
    log("%s finished with status: %s" % (run_id, rec["status"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--detached", action="store_true",
                    help="send this script's own output to logs/queue.out")
    ap.add_argument("--queue-file", help="another queue file (for tests)")
    ap.add_argument("--status-file", help="another status file (for tests)")
    ap.add_argument("--queue-md", help="another queue table file (for tests)")
    ap.add_argument("--results-csv", help="passed to train_run.py (for tests)")
    args = ap.parse_args()
    global QUEUE_YAML, STATUS, QUEUE_MD, EXTRA_ARGS
    QUEUE_YAML = Path(args.queue_file).resolve() if args.queue_file else QUEUE_YAML
    STATUS = Path(args.status_file).resolve() if args.status_file else STATUS
    QUEUE_MD = Path(args.queue_md).resolve() if args.queue_md else QUEUE_MD
    EXTRA_ARGS = ["--results-csv", args.results_csv] if args.results_csv else []
    os.chdir(c.ROOT)
    c.LOGS.mkdir(exist_ok=True)
    if args.detached:
        out = open(c.LOGS / "queue.out", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = out

    entries = c.load_yaml(QUEUE_YAML)["runs"]
    for e in entries:
        if not (c.ROOT / e["config"]).exists():
            sys.exit("missing config: " + e["config"])

    if LOCK.exists():
        try:
            other = int(LOCK.read_text().split()[0])
        except (ValueError, IndexError):
            other = 0
        if other and other != os.getpid() and pid_alive(other):
            log("another queue is running (pid %d); not started" % other)
            return 2
        log("stale lock file removed (pid %s is not running)" % other)
        LOCK.unlink()
    busy = gpu_python_processes()
    if busy:
        log("a Python process is already on the GPU; not started: %s" % "; ".join(busy))
        return 3
    if args.dry_run:
        for e in entries:
            cfg = c.load_yaml(c.ROOT / e["config"])
            d = c.RUNS / cfg["run_id"]
            what = "skip (done)" if (d / "DONE").exists() else \
                "resume" if (d / "weights" / "last.pt").exists() else "start"
            print("%-12s %s  est %s min" % (cfg["run_id"], what, e.get("est_minutes", "")))
        return 0

    LOCK.write_text("%d %s\n" % (os.getpid(), c.now()))
    atexit.register(lambda: LOCK.exists() and LOCK.unlink())
    keep_awake(True)
    atexit.register(keep_awake, False)
    threading.Thread(target=gpu_history_loop, daemon=True).start()

    old = {r["run_id"]: r for r in c.read_json(STATUS).get("runs", [])}
    status = {"state": "running", "queue_pid": os.getpid(), "started": c.now(), "ended": "",
              "git_commit": c.git_commit(), "current_run": None, "current_epoch": 0,
              "current_pid": None, "runs": []}
    for e in entries:
        cfg = c.load_yaml(c.ROOT / e["config"])
        rec = old.get(cfg["run_id"], {})
        rec.update(run_id=cfg["run_id"], config=e["config"],
                   est_minutes=e.get("est_minutes", ""))
        rec.setdefault("status", "queued")
        if rec["status"] != "done":
            rec["status"] = "queued"
        status["runs"].append(rec)
    save(status)
    log("queue started, pid %d, commit %s" % (os.getpid(), status["git_commit"]))

    try:
        for e, rec in zip(entries, status["runs"]):
            try:
                run_entry(e, rec, status)
            except Exception as ex:  # the queue itself must go on to the next run
                rec["status"] = "queue error: %s" % type(ex).__name__
                rec["end"] = c.now()
                log("%s: queue error %s: %s" % (rec["run_id"], type(ex).__name__, ex))
            save(status)
        status["state"] = "finished"
    except BaseException as ex:
        status["state"] = "stopped (%s)" % type(ex).__name__
        raise
    finally:
        status.update(ended=c.now(), current_run=None, current_pid=None)
        save(status)
        log("queue %s" % status["state"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
