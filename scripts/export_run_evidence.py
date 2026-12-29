"""Copy the text evidence of a finished run into docs/runs/<run_id>/, with paths cleaned.

Usage (from the project root):
    python scripts/export_run_evidence.py r1_baseline
    python scripts/export_run_evidence.py --all          # r0_pretrained and every configs/runs/r*.yaml
    python scripts/export_run_evidence.py r1_baseline --run-dir runs/smoke/r1_baseline \
        --log logs/smoke/r1_baseline.log --results runs/smoke/results_smoke.csv --out some/folder

Written to docs/runs/<run_id>/ (only the files whose source exists):
    args.yaml              the arguments Ultralytics trained with
    epochs.csv             the per-epoch results.csv that Ultralytics wrote
    final_validation.json  per-class metrics of best.pt on the validation split, the
                           optimizer line, the batch really used, resumes, minutes, memory
    results_rows.csv       this run's rows of results.csv (failed attempts included)
    train_log.txt          the run's log without progress bars

Every absolute path of the training machine is replaced: the repository root by ".",
the home folder by "<home>". The export fails, and writes nothing, if a drive-letter
path, a home-folder path or the user-folder name is still present afterwards.
No image and no weight file is copied. Reads runs/ and logs/ only; no dataset file,
and never the test split. Standard library only.
"""
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PATH_TAIL = r"[^\s\"'<>|*?,;:()\[\]]*"
# A drive-letter path: one letter, a colon, a slash. Not "https://" and not "mAP50-95):".
DRIVE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?!/)")
HOME_DIRS = re.compile(r"(?i)(?:[\\/]Users[\\/]|/home/)[\w.-]+")
BARS = ("\u2501", "\u2500", "\u2578", "\u257a")  # progress-bar characters


def _path_regex(path):
    """Matches the path written with /, \\ or doubled \\ as separators, in any letter case."""
    parts = [p for p in re.split(r"[\\/]+", str(path)) if p]
    return re.compile(r"(?i)" + r"[\\/]+".join(re.escape(p) for p in parts) + "(" + PATH_TAIL + ")")


def clean_text(text, root, home):
    """Replace the repository root by '.' and the home folder by '<home>'."""
    def sub(prefix):
        def repl(m):
            return prefix + re.sub(r"[\\/]+", "/", m.group(1))
        return repl
    text = _path_regex(root).sub(sub("."), text)
    if home and str(home) not in ("", ".", "/", "\\"):
        text = _path_regex(home).sub(sub("<home>"), text)
    return text


def find_leaks(text, home_name=""):
    """Things that must not be published and are still in the text."""
    leaks = []
    m = DRIVE.search(text)
    if m:
        leaks.append("drive-letter path: %r" % text[m.start():m.start() + 40])
    m = HOME_DIRS.search(text)
    if m:
        leaks.append("home-folder path: %r" % m.group(0))
    if home_name and len(home_name) >= 3:
        m = re.search(r"(?i)(?<![A-Za-z0-9])" + re.escape(home_name) + r"(?![A-Za-z0-9])", text)
        if m:
            leaks.append("user-folder name at offset %d" % m.start())
    return leaks


def log_without_progress(raw):
    """The log as text: colour codes removed, progress-bar updates dropped."""
    out = []
    for line in raw.replace("\r\n", "\n").split("\n"):
        line = ANSI.sub("", line.split("\r")[-1]).rstrip()
        if not line.strip() or any(b in line for b in BARS):
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def read(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def rows_of(results_csv, run_id):
    if not Path(results_csv).exists():
        return [], []
    with open(results_csv, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return r.fieldnames or [], [row for row in r if row.get("run_id") == run_id]


def validation_settings(args_yaml, log_text):
    """Which detection head and which NMS settings the validation numbers come from.

    Ultralytics 8.4.265 uses the NMS-free (one-to-one) head only when nms=False is
    passed (engine/validator.py: `model.end2end = self.args.nms is False` in training,
    `AutoBackend(..., end2end=self.args.nms is False)` standalone). scripts/train_run.py
    and scripts/eval_r0.py pass no nms, conf, iou or max_det, so validation uses the
    ordinary head with external NMS at the validation defaults. This function refuses
    a run whose args.yaml says otherwise.
    """
    found = {}
    for key in ("nms", "conf", "iou", "max_det", "agnostic_nms"):
        m = re.search(r"(?m)^%s:[ \t]*(.*)$" % key, args_yaml)
        if m:
            found[key] = m.group(1).split("#")[0].strip()
    # A resumed run's args.yaml is rewritten from the checkpoint, where the in-training
    # validator has already filled in its default (seen: max_det: 300). A value equal
    # to the validation default is therefore accepted; nms must stay unset.
    defaults = {"nms": None, "conf": 0.001, "iou": 0.7, "max_det": 300}
    for key, default in defaults.items():
        value = found.get(key, "").lower()
        if value in ("", "null", "none", "~"):
            continue
        try:
            same = default is not None and float(value) == float(default)
        except ValueError:
            same = False
        if not same:
            return None, "args.yaml has %s: %s, expected it unset or the validation default" \
                % (key, found[key])
    raised = re.findall(r"(?m)^.*Setting max_det=\d+.*$", log_text)
    return {
        "head": "ordinary (one-to-many) head with external NMS; the NMS-free head was not used",
        "nms_argument": "unset (None)",
        "args_yaml_values": found or "no args.yaml (not a training run); the script passes none",
        "conf": 0.001,
        "nms_iou": 0.7,
        "max_det": 300,
        "max_det_raised_in_log": raised,
        "basis": "validation defaults of Ultralytics 8.4.265 (engine/validator.py, "
                 "models/yolo/detect/val.py); not read back from the validator object",
    }, None


def build(run_id, run_dir, log_path, results_csv):
    """{file name: text} for one run, before cleaning."""
    files = {}
    if (run_dir / "args.yaml").exists():
        files["args.yaml"] = read(run_dir / "args.yaml")
    if (run_dir / "results.csv").exists():
        files["epochs.csv"] = read(run_dir / "results.csv")
    fields, rows = rows_of(results_csv, run_id)
    if rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        files["results_rows.csv"] = buf.getvalue()

    final = {"run_id": run_id, "split": "val"}
    state = {}
    if (run_dir / "run_state.json").exists():
        state = json.loads(read(run_dir / "run_state.json"))
    if (run_dir / "val_best.json").exists():
        final.update(json.loads(read(run_dir / "val_best.json")))
        final["source"] = "val_best.json written by scripts/train_run.py"
    else:
        done = [r for r in rows if r.get("status", "").startswith(("done", "smoke"))]
        if done:
            r = done[-1]
            final["per_class"] = {
                "player": {"ap50": float(r["player_ap50"]), "ap50_95": float(r["player_ap50_95"])},
                "ball": {"ap50": float(r["ball_ap50"]), "ap50_95": float(r["ball_ap50_95"])}}
            final["imgsz"] = int(r["imgsz"])
            final["source"] = "results.csv row (4 decimals)"
    if "per_class" not in final:
        return None, "no final validation found for %s" % run_id
    for key in ("optimizer_line", "batch_used", "epoch", "epochs", "best_epoch", "resumed",
                "resume_times", "train_seconds", "peak_vram_mb", "started", "updated"):
        if key in state:
            final[key] = state[key]
    log_text = log_without_progress(read(log_path)) if log_path and Path(log_path).exists() else ""
    settings, err = validation_settings(files.get("args.yaml", ""), log_text)
    if err:
        return None, "%s: %s" % (run_id, err)
    final["validation_settings"] = settings
    files["final_validation.json"] = json.dumps(final, indent=1) + "\n"
    if log_text:
        files["train_log.txt"] = log_text
    return files, None


def export(run_id, run_dir, log_path, results_csv, out_dir, root=ROOT, home=None):
    home = Path.home() if home is None else home
    files, err = build(run_id, Path(run_dir), log_path, results_csv)
    if err:
        return err
    cleaned, leaks = {}, []
    for name, text in files.items():
        text = clean_text(text, root, home)
        leaks += ["%s: %s" % (name, l) for l in find_leaks(text, Path(home).name)]
        cleaned[name] = text
    if leaks:
        return "not exported, paths remain: " + "; ".join(leaks)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in cleaned.items():
        with open(out_dir / name, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print("%s: wrote %s to %s" % (run_id, ", ".join(sorted(cleaned)),
                                  out_dir.as_posix() if not out_dir.is_absolute()
                                  else Path(*out_dir.parts[-3:]).as_posix()))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_ids", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--run-dir", help="default runs/<run_id>")
    ap.add_argument("--log", help="default logs/<run_id>.log")
    ap.add_argument("--results", default=str(ROOT / "results.csv"))
    ap.add_argument("--out", help="default docs/runs/<run_id>")
    args = ap.parse_args()
    ids = list(args.run_ids)
    if args.all:
        ids = ["r0_pretrained"] + sorted(p.stem for p in (ROOT / "configs" / "runs").glob("r*.yaml"))
    if not ids:
        ap.error("give a run id or --all")
    if (args.run_dir or args.log or args.out) and len(ids) != 1:
        ap.error("--run-dir, --log and --out need exactly one run id")
    failed = 0
    for run_id in ids:
        err = export(run_id,
                     args.run_dir or ROOT / "runs" / run_id,
                     args.log or ROOT / "logs" / (run_id + ".log"),
                     args.results,
                     args.out or ROOT / "docs" / "runs" / run_id)
        if err:
            failed += 1
            print("%s: %s" % (run_id, err), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
