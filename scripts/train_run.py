"""Train one run from its config file, validate best.pt on the validation split, append a row.

Usage (from anywhere; paths are resolved against the repository root):
    python scripts/train_run.py configs/runs/r1_baseline.yaml
    python scripts/train_run.py configs/runs/r2_960.yaml --batch 4     # override after out-of-memory
    python scripts/train_run.py configs/runs/r1_baseline.yaml --smoke  # 1 epoch on a fraction
    python scripts/train_run.py configs/runs/r1_baseline.yaml --record-failure "crashed, exit 3"

- Output goes to runs/<run_id>/. If runs/<run_id>/weights/last.pt exists and training is
  not complete, training resumes from it (resume=True).
- After training, best.pt is validated with split="val". The test split is never read:
  no call in this file names it, and the final validation asserts its split.
- One row is appended to results.csv (runs/smoke/results_smoke.csv with --smoke), also
  when the run fails. Rows are never written by hand.
- runs/<run_id>/run_state.json holds progress (epoch, minutes, peak memory); DONE or
  FAILED marks the outcome for scripts/run_queue.py.
- Pause: if logs/PAUSE exists when an epoch has been validated and saved, the process
  writes runs/<run_id>/PAUSED and exits with code 75, freeing the GPU. Starting the same
  command again resumes from last.pt. The last epoch is never paused.
"""
import argparse
import csv
import logging
import os
import re
import sys
import time
import traceback
from pathlib import Path

import common_t2 as c  # sets YOLO_CONFIG_DIR; import before ultralytics

ANSI = re.compile(r"\x1b\[[0-9;]*m")
SMOKE_FRACTION = 0.1
PAUSE_FILE = c.LOGS / "PAUSE"
PAUSE_EXIT = 75
VAL_SPLIT = "val"


def load_config(path):
    cfg = c.load_yaml(path)
    for key in ("run_id", "changed_from_baseline", "train"):
        if key not in cfg:
            sys.exit("config has no '%s': %s" % (key, path))
    if str(cfg["train"].get("optimizer", "auto")).lower() == "auto":
        sys.exit("optimizer=auto ignores lr0; set an explicit optimizer")
    return cfg


def epochs_logged(run_dir):
    """Epochs completed, counted from the results.csv that Ultralytics writes."""
    f = run_dir / "results.csv"
    if not f.exists():
        return 0
    with open(f, newline="", encoding="utf-8") as fh:
        return sum(1 for r in csv.reader(fh) if r and r[0].strip().isdigit())


class OptimizerLine(logging.Handler):
    """Keeps the last 'optimizer:' line that Ultralytics logs."""

    def __init__(self):
        super().__init__()
        self.line = ""

    def emit(self, record):
        msg = ANSI.sub("", record.getMessage())
        if msg.lstrip().startswith("optimizer:") and "(lr=" in msg:
            self.line = msg.strip()[len("optimizer:"):].strip()


def make_callbacks(state, state_path, base_seconds, t_start):
    import torch
    marks = {"batch_t": [], "epoch_start": None, "train_end": None}

    def save():
        c.write_json(state_path, state)

    def on_train_epoch_start(trainer):
        marks["epoch_start"] = time.time()
        marks["batch_t"] = []

    def on_train_batch_end(trainer):
        marks["batch_t"].append(time.time())

    def on_train_epoch_end(trainer):
        marks["train_end"] = time.time()

    def on_fit_epoch_end(trainer):
        epoch = trainer.epoch + 1
        # The final evaluation calls this once more with the epoch counter one too high.
        if epoch <= state.get("epoch", 0) or epoch > trainer.epochs:
            return
        t = time.time()
        state["epoch"] = epoch
        state["epochs"] = trainer.epochs
        state["batch_used"] = trainer.batch_size
        state["train_seconds"] = base_seconds + (t - t_start)
        state["peak_vram_mb"] = max(state.get("peak_vram_mb", 0),
                                    round(torch.cuda.max_memory_reserved() / 2 ** 20))
        if trainer.fitness is not None and trainer.fitness == trainer.best_fitness:
            state["best_epoch"] = epoch
        bt = marks["batch_t"]
        if len(bt) > 30:  # skip the first batches (warm-up of workers and cuDNN)
            steps = sorted(b - a for a, b in zip(bt[20:], bt[21:]))
            state["sec_per_iter_median"] = steps[len(steps) // 2]
            state["iters_in_epoch"] = len(bt)
        if marks["epoch_start"] and marks["train_end"]:
            state["last_epoch_train_seconds"] = marks["train_end"] - marks["epoch_start"]
            state["last_epoch_val_seconds"] = t - marks["train_end"]
        state["updated"] = c.now()
        save()
        # The checkpoint of this epoch is on disk before this callback runs.
        if PAUSE_FILE.exists() and epoch < trainer.epochs:
            state["paused_at"] = "%s after epoch %d" % (c.now(), epoch)
            state["train_seconds"] = base_seconds + (time.time() - t_start)
            save()
            (state_path.parent / "PAUSED").write_text(state["paused_at"] + "\n", encoding="utf-8")
            print("paused: logs/PAUSE exists; stopped %s" % state["paused_at"], flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(PAUSE_EXIT)

    return {"on_train_epoch_start": on_train_epoch_start,
            "on_train_batch_end": on_train_batch_end,
            "on_train_epoch_end": on_train_epoch_end,
            "on_fit_epoch_end": on_fit_epoch_end}


def base_row(cfg, config_path, state, batch):
    t = cfg["train"]
    changed = str(cfg["changed_from_baseline"])
    used = state.get("batch_used") or batch
    if used != t["batch"]:
        changed += "; batch really used: %s (config: %s)" % (used, t["batch"])
    return {
        "run_id": cfg["run_id"],
        # the commit the run started under, where recorded (runs after R4); else HEAD now
        "git_commit": state.get("git_commit_at_start") or c.git_commit(),
        "config": c.rel(config_path),
        "data_manifest_sha256": c.manifest_sha256(),
        "model": t["model"],
        "imgsz": t["imgsz"],
        "batch": used,
        "optimizer": state.get("optimizer_line") or t["optimizer"],
        "lr0": t["lr0"],
        "epochs_done": state.get("epoch", 0),
        "best_epoch": state.get("best_epoch", ""),
        "seed": t["seed"],
        "changed_from_baseline": changed,
        "train_minutes": "%.1f" % (state.get("train_seconds", 0) / 60),
        "peak_vram_mb": state.get("peak_vram_mb", ""),
    }


def clean(text):
    """One line, without the machine's absolute path."""
    text = text.replace(str(c.ROOT), ".").replace(c.ROOT.as_posix(), ".")
    return " ".join(text.split())[:300]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--batch", type=int, help="override the batch in the config")
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch on %.0f%% of train, into runs/smoke/" % (SMOKE_FRACTION * 100))
    ap.add_argument("--results-csv", help="append the row to this file instead (for tests)")
    ap.add_argument("--record-failure", metavar="STATUS",
                    help="do not train; append a failed row with this status")
    args = ap.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    os.chdir(c.ROOT)  # the Ultralytics settings use a relative weights folder
    run_id = cfg["run_id"]
    train_args = dict(cfg["train"])
    if args.batch:
        train_args["batch"] = args.batch
    project = c.RUNS / "smoke" if args.smoke else c.RUNS
    csv_path = project / "results_smoke.csv" if args.smoke else c.RESULTS_CSV
    if args.results_csv:
        csv_path = Path(args.results_csv).resolve()
    if args.smoke:
        train_args.update(epochs=1, patience=1, fraction=SMOKE_FRACTION)
    run_dir = project / run_id
    state_path = run_dir / "run_state.json"
    done, failed = run_dir / "DONE", run_dir / "FAILED"
    state = c.read_json(state_path)

    if args.record_failure:
        row = base_row(cfg, config_path, state, train_args["batch"])
        row["status"] = "failed: " + clean(args.record_failure)
        c.append_row(row, csv_path)
        run_dir.mkdir(parents=True, exist_ok=True)
        failed.write_text(row["status"] + "\n", encoding="utf-8")
        return 1
    if done.exists() and not args.smoke:
        print("already done:", run_id)
        return 0
    if args.smoke and run_dir.exists():  # a smoke run always starts clean
        import shutil
        shutil.rmtree(run_dir)
        state = {}
    if failed.exists():
        failed.unlink()

    try:
        import torch
        from ultralytics import YOLO
        from ultralytics.utils import LOGGER

        handler = OptimizerLine()
        LOGGER.addHandler(handler)

        epochs = train_args["epochs"]
        last = run_dir / "weights" / "last.pt"
        best = run_dir / "weights" / "best.pt"
        n_logged = 0 if args.smoke else epochs_logged(run_dir)
        resume = last.exists() and 0 < n_logged < epochs and not args.smoke
        trained = last.exists() and n_logged >= epochs and not args.smoke

        if not trained:
            if not resume:
                state = {"run_id": run_id, "started": c.now(),
                         "git_commit_at_start": c.git_commit()}
            state["resumed"] = state.get("resumed", 0) + (1 if resume else 0)
            if resume:
                paused = run_dir / "PAUSED"
                state.setdefault("resume_times", []).append(
                    "%s after epoch %d (%s)" % (c.now(), n_logged,
                                                "pause" if paused.exists() else "failure"))
                if paused.exists():
                    paused.unlink()
            c.write_json(state_path, state)
            base_seconds = state.get("train_seconds", 0)
            t_start = time.time()
            if resume:
                print("resuming %s from %s (epoch %d of %d done)"
                      % (run_id, c.rel(last), n_logged, epochs), flush=True)
                model = YOLO(str(last))
            else:
                w = c.WEIGHTS / train_args["model"]
                model = YOLO(str(w) if w.exists() else train_args["model"])
            for name, fn in make_callbacks(state, state_path, base_seconds, t_start).items():
                model.add_callback(name, fn)
            if resume:
                model.train(resume=True)
            else:
                kw = dict(train_args)
                kw.pop("model")
                kw["data"] = str((c.ROOT / kw["data"]).resolve())
                model.train(project=str(project), name=run_id, exist_ok=True, **kw)
            state["train_seconds"] = base_seconds + (time.time() - t_start)
            state["peak_vram_mb"] = max(state.get("peak_vram_mb", 0),
                                        round(torch.cuda.max_memory_reserved() / 2 ** 20))
            if handler.line:
                state["optimizer_line"] = handler.line
            c.write_json(state_path, state)

        # Final validation of best.pt, on the validation split only.
        assert VAL_SPLIT == "val"
        weights = best if best.exists() else last
        used = state.get("batch_used") or train_args["batch"]
        metrics = YOLO(str(weights)).val(
            data=str((c.ROOT / cfg["train"]["data"]).resolve()), split=VAL_SPLIT,
            imgsz=train_args["imgsz"], batch=used, device=train_args.get("device", 0),
            workers=train_args.get("workers", 8), plots=False,
            project=str(run_dir), name="val_best", exist_ok=True)
        pc = c.per_class(metrics, c.CLASS_IDS)
        row = base_row(cfg, config_path, state, train_args["batch"])
        row.update(player_ap50=c.fmt(pc["player"][0]), player_ap50_95=c.fmt(pc["player"][1]),
                   ball_ap50=c.fmt(pc["ball"][0]), ball_ap50_95=c.fmt(pc["ball"][1]),
                   status="smoke" if args.smoke else "done")
        if state.get("resume_times"):  # every interruption is on record
            row["status"] += "; resumed %d time(s): %s" % (
                len(state["resume_times"]), ", ".join(state["resume_times"]))
        c.append_row(row, csv_path)
        c.write_json(run_dir / "val_best.json", {
            "weights": c.rel(weights), "split": VAL_SPLIT, "imgsz": train_args["imgsz"],
            "per_class": {k: {"ap50": v[0], "ap50_95": v[1]} for k, v in pc.items()},
            "written": c.now()})
        done.write_text(c.now() + "\n", encoding="utf-8")
        print("row appended to %s: %s" % (c.rel(csv_path), row), flush=True)
        return 0
    except BaseException as e:  # also KeyboardInterrupt, so a stopped run leaves a row
        traceback.print_exc()
        state = c.read_json(state_path) or state
        row = base_row(cfg, config_path, state, train_args["batch"])
        kind = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        row["status"] = "%s: %s" % (kind, clean("%s: %s" % (type(e).__name__, e)))
        c.append_row(row, csv_path)
        run_dir.mkdir(parents=True, exist_ok=True)
        failed.write_text(row["status"] + "\n", encoding="utf-8")
        return 1


if __name__ == "__main__":
    code = main()
    # Leave without the interpreter's normal shutdown: after a CUDA error the process
    # was seen to hang there, holding GPU memory, with its row already written.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code or 0)
