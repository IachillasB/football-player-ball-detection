"""Evaluate the detector on still images and the filters on the labelled clip.

    python evaluate.py val  --config configs/eval.json
    python evaluate.py test --config configs/eval.json
    python evaluate.py clip --raw RAW_DIR --config configs/infer_clip.json \\
                            --labels data_manifest/clip_117093_labels.json \\
                            --players PATH/117093.txt --out docs/clip-run

val   For every model in the config: predict the VALIDATION images once at a low
      confidence, choose one confidence threshold per class (best F1), and write the
      thresholds to configs/eval_thresholds.json together with the hash of the weights
      and the detection settings. Results go to docs/val-run/. Commit both.

test  The test set is used ONCE. This command starts only if
        - no earlier test run is on record: no STARTED.json of a test run anywhere in
          the repository folder or in the git history, whatever output folder the
          config names; the output folder must be one that this search reads and
          that git does not ignore (so not under runs/ or data/),
        - the working tree has no uncommitted change to a tracked file, and the config
          file, the thresholds file and every data file they name are committed, so
          that the commit recorded with the result holds the code, thresholds and
          settings used,
        - every model has thresholds from `val`, and the weights on disk still have the
          hash, and the config the detection settings, that the thresholds were chosen
          with,
        - every model loads, has the head and the class ids that are expected, and
          every data file resolves to a test folder with the same image names.
      It writes docs/test-run/STARTED.json BEFORE it opens a test image. A run that
      crashes has still used the test set and stays on record. A second run needs
      --rerun-reason, goes to the next free folder and leaves the first where it is.
      The counts of a model are on disk before its AP is computed, and a failure in
      the AP step is recorded without losing them.
      `--check-only` runs all of these checks and stops: it claims nothing and reads
      no test image or label. Use it to rehearse; see docs/test-procedure.md.
      Nothing is chosen from a test result: all models of the config are scored in the
      same session at thresholds fixed beforehand.

clip  Ball and player counts on the hand-labelled clip for each filter step, from the
      raw detections of one infer.py run (so every row starts from the same boxes).
      Needs no GPU and no video. The raw run records the hash of its weights; the
      thresholds of the clip config must equal those chosen on validation for the
      model with that hash, otherwise the command stops.

Where each number comes from:
  - AP50 and AP50-95 per class: Ultralytics `model.val` on the named split, with `conf`,
    `iou`, `max_det` and `imgsz` set explicitly (never left to the defaults, which
    differ between validation and prediction). AP needs no threshold.
  - Precision and recall per class: counted here (metrics.py) at the thresholds chosen
    on validation, from `model.predict`, which is also what infer.py runs on video.
    The precision and recall that `model.val` prints are NOT used: they are taken at
    the confidence that is best on the split being evaluated, which on the test set
    would choose a threshold with test labels.
  - Which head: the `end2end` flag of the loaded model is recorded. False means the
    ordinary head followed by NMS, where `iou` has an effect.

Only this module and Ultralytics read the images; metrics.py holds the counting.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

import metrics as mt
import postprocess as pp

ROOT = os.path.dirname(os.path.abspath(__file__))
MATCH_RE = re.compile(r"^(.*?)_\d+(?:_\d+)?$")     # same rule as scripts/check_splits.py
IMG_EXT = {".jpg", ".jpeg", ".png"}
DETECT_KEYS = ("imgsz", "iou", "max_det", "agnostic_nms", "precision")
EVAL_KEYS = {"description", "data", "detect", "predict_conf", "ap_conf", "batch",
             "thresholds_file", "val_out", "test_out", "models"}
MODEL_KEYS = {"weights", "class_map", "detect", "ap_data", "ap_classes", "note"}
RULES = (("iou", 0.5), ("iou", 0.3))
CLIP_RULES = (("centre",), ("iou", 0.5), ("iou", 0.3))
PART_IMAGES = 700        # images per predictions file, to keep files well under 5 MB


class EvalError(Exception):
    pass


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def match_id(stem):
    m = MATCH_RE.match(stem)
    return m.group(1) if m else stem


def git(*args, cwd=None):
    out = subprocess.run(["git", *args], cwd=cwd or ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        raise EvalError("git %s failed: %s" % (" ".join(args), out.stderr.strip()))
    return out.stdout.rstrip("\n")


def git_state(cwd=None):
    """(commit, list of tracked files with uncommitted changes)."""
    commit = git("rev-parse", "HEAD", cwd=cwd).strip()
    # Two status columns and a space come before the name; do not strip the line.
    dirty = [line[3:] for line in
             git("status", "--porcelain", "--untracked-files=no", cwd=cwd).splitlines()
             if line.strip()]
    return commit, dirty


def not_committed(paths, cwd=None):
    """Those of `paths` that are not files tracked by git in this repository.

    Together with a clean `git_state` this means: the file is in the recorded commit,
    byte for byte.
    """
    root = cwd or ROOT
    missing = []
    for path in paths:
        full = os.path.abspath(resolve(path))
        try:
            relative = os.path.relpath(full, root)
        except ValueError:
            relative = ".."
        if relative.startswith("..") or not os.path.isfile(full):
            missing.append(path)
            continue
        out = subprocess.run(["git", "ls-files", "--error-unmatch", "--", relative],
                             cwd=root, capture_output=True, text=True)
        if out.returncode != 0:
            missing.append(path)
    return missing


def rel(path):
    """Path as written in outputs: relative to the repository, never a machine path."""
    try:
        r = os.path.relpath(os.path.abspath(path), ROOT)
    except ValueError:          # another drive on Windows
        return os.path.basename(path)
    return os.path.basename(path) if r.startswith("..") else r.replace(os.sep, "/")


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_eval_config(path):
    return check_eval_config(read_json(path))


def check_eval_config(cfg):
    unknown = set(cfg) - EVAL_KEYS
    if unknown:
        raise EvalError("unknown key(s) in the evaluation config: %s" % sorted(unknown))
    for key in ("data", "detect", "models"):
        if key not in cfg:
            raise EvalError("the evaluation config needs %r" % key)
    full = {"predict_conf": 0.01, "ap_conf": 0.001, "batch": 16,
            "thresholds_file": "configs/eval_thresholds.json",
            "val_out": "docs/val-run", "test_out": "docs/test-run", **cfg}
    missing = [k for k in DETECT_KEYS if k not in cfg["detect"]]
    extra = set(cfg["detect"]) - set(DETECT_KEYS)
    if missing or extra:
        raise EvalError("detect must set exactly %s (missing %s, unknown %s): nothing is "
                        "left to the Ultralytics defaults" % (list(DETECT_KEYS), missing,
                                                              sorted(extra)))
    if full["predict_conf"] > min(mt.GRID):
        raise EvalError("predict_conf must not be above %s, the lowest threshold tried"
                        % min(mt.GRID))
    if not cfg["models"]:
        raise EvalError("no model in the evaluation config")
    models = {}
    for name, m in cfg["models"].items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise EvalError("model name %r: letters, digits, _ and - only" % name)
        unknown = set(m) - MODEL_KEYS
        if unknown or "weights" not in m or "class_map" not in m:
            raise EvalError("model %r needs weights and class_map (unknown keys: %s)"
                            % (name, sorted(unknown)))
        extra = set(m.get("detect", {})) - set(DETECT_KEYS)
        if extra:
            raise EvalError("model %r: unknown detect key(s) %s" % (name, sorted(extra)))
        try:
            class_map = pp.parse_class_map(m["class_map"])
        except pp.ConfigError as e:
            raise EvalError("model %r: %s" % (name, e))
        if sorted(set(class_map.values())) != ["ball", "player"]:
            raise EvalError("model %r: class_map must cover player and ball" % name)
        models[name] = {**m, "detect": {**cfg["detect"], **m.get("detect", {})}}
        if models[name]["detect"]["precision"] not in (16, 32):
            raise EvalError("model %r: precision must be 16 or 32" % name)
    full["models"] = models
    return full


# ---------------------------------------------------------------------------
# Labels and predictions on still images
# ---------------------------------------------------------------------------

def read_yolo_labels(path, width, height, names):
    """One YOLO label file -> [(class name, x1, y1, x2, y2)] in pixels.

    names: {label class id: "ball" | "player"}. A class id that is not in `names` is an
    error: silently dropping labels would raise precision and recall.
    """
    boxes = []
    if not os.path.exists(path):
        return boxes
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise EvalError("%s line %d: expected 5 values" % (os.path.basename(path), n))
            cls = int(parts[0])
            if cls not in names:
                raise EvalError("%s line %d: class %d is not in the data config"
                                % (os.path.basename(path), n, cls))
            cx, cy, w, h = (float(v) for v in parts[1:])
            boxes.append((names[cls], (cx - w / 2) * width, (cy - h / 2) * height,
                          (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def labels_dir_of(images_dir):
    """Ultralytics convention: the last folder named `images` becomes `labels`."""
    parts = os.path.normpath(images_dir).split(os.sep)
    where = [i for i, p in enumerate(parts) if p == "images"]
    if not where:
        raise EvalError("the image folder has no `images` part, so labels cannot be found")
    parts[where[-1]] = "labels"
    return os.sep.join(parts)


def split_folders(data_yaml):
    """{"val": folder, "test": folder} and the label class names of a data config.

    The class names must be player and ball: this is the config the counts use."""
    folders, names = split_folders_any(data_yaml)
    bad = sorted(set(names.values()) - set(pp.CLASSES))
    if bad:
        raise EvalError("the data config has classes other than player and ball: %s" % bad)
    return folders, names


def split_folders_any(data_yaml):
    """As split_folders, for any class names (the COCO-id label set of a pretrained model)."""
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(resolve(data_yaml), autodownload=False)
    folders = {}
    for split in ("val", "test"):
        value = data.get(split)
        if isinstance(value, (list, tuple)):
            raise EvalError("%s: one folder per split expected" % split)
        folders[split] = None if value is None else str(value)
    if folders["val"] is None:
        raise EvalError("the data config names no validation folder")
    if folders["test"] is not None and (os.path.normcase(os.path.abspath(folders["val"]))
                                        == os.path.normcase(os.path.abspath(folders["test"]))):
        raise EvalError("validation and test point at the same folder")
    names = {int(k): v for k, v in data["names"].items()}
    return folders, names


def same_images(folder_a, folder_b):
    """True if two image folders hold the same file names (names only, no image read)."""
    return list_images(folder_a) == list_images(folder_b)


def list_images(folder):
    files = sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in IMG_EXT)
    if not files:
        raise EvalError("no images in the %s folder" % os.path.basename(folder))
    stems = [os.path.splitext(f)[0] for f in files]
    if len(set(stems)) != len(stems):
        raise EvalError("two images share one name without extension")
    return files


def load_model(weights):
    from ultralytics import YOLO

    model = YOLO(weights)
    head = model.model.model[-1]
    end2end = bool(getattr(head, "end2end", False))
    return model, {"end2end": end2end,
                   "head": "NMS-free (end2end): iou has no effect" if end2end
                           else "ordinary head followed by NMS"}


def model_class_ids(model):
    return set(int(i) for i in model.names)


def predict_folder(model, folder, class_map, detect, conf, batch, device):
    """Predict every image of a folder. Returns (preds, sizes): both keyed by file stem.

    preds[stem] = [(cls name, conf, x1, y1, x2, y2)], sizes[stem] = (width, height).
    """
    files = list_images(folder)
    preds, sizes = {}, {}
    for start in range(0, len(files), batch):
        chunk = [os.path.join(folder, f) for f in files[start:start + batch]]
        results = model.predict(
            chunk, imgsz=detect["imgsz"], conf=conf, iou=detect["iou"],
            max_det=detect["max_det"], agnostic_nms=detect["agnostic_nms"],
            classes=sorted(class_map), quantize=detect["precision"] if device != "cpu" else 32,
            device=device, verbose=False)
        for path, result in zip(chunk, results):
            stem = os.path.splitext(os.path.basename(path))[0]
            boxes = result.boxes.cpu().numpy()
            objects = pp.map_classes(
                ((c, s, *b) for c, s, b in zip(boxes.cls, boxes.conf, boxes.xyxy)), class_map)
            preds[stem] = [(o["cls"], o["conf"], *o["xyxy"]) for o in objects]
            sizes[stem] = (int(result.orig_shape[1]), int(result.orig_shape[0]))
    return preds, sizes


def load_split_labels(folder, sizes, names):
    labels = labels_dir_of(folder)
    if not os.path.isdir(labels):
        raise EvalError("no labels folder next to the images")
    gts = {stem: read_yolo_labels(os.path.join(labels, stem + ".txt"), w, h, names)
           for stem, (w, h) in sizes.items()}
    for cls in pp.CLASSES:
        if not any(g[0] == cls for boxes in gts.values() for g in boxes):
            raise EvalError("the split has no %s label at all: wrong folder or class map?" % cls)
    return gts


def average_precision(model, data_yaml, split, detect, conf, batch, device, classes, workdir):
    """AP50 and AP50-95 per class from Ultralytics validation. Returns {name: {...}}."""
    result = model.val(
        data=resolve(data_yaml), split=split, imgsz=detect["imgsz"], conf=conf,
        iou=detect["iou"], max_det=detect["max_det"], agnostic_nms=detect["agnostic_nms"],
        quantize=detect["precision"] if device != "cpu" else 32, batch=batch, device=device,
        classes=classes, plots=False, save_json=False, verbose=False,
        project=workdir, name="ap_%s" % split, exist_ok=True)
    box = result.box
    out = {}
    for row, class_id in enumerate(box.ap_class_index):
        out[str(int(class_id))] = {
            "label_name": result.names[int(class_id)],
            "ap50": round(float(box.ap50[row]), 4),
            "ap50_95": round(float(box.ap[row]), 4)}
    return out


def score(preds, gts, thresholds):
    """Counts per class at the given thresholds, under both IoU rules, and per match."""
    out = {}
    for cls in pp.CLASSES:
        conf = thresholds[cls]
        entry = {"threshold": conf, "labels": sum(1 for b in gts.values() for g in b if g[0] == cls)}
        for rule in RULES:
            entry[mt.rule_name(rule)] = mt.counts_at(preds, gts, cls, conf, rule)
        entry["per_match_IoU_0.5"] = mt.per_group(preds, gts, cls, conf, match_id)
        out[cls] = entry
    return out


def write_predictions(folder, name, preds):
    """Raw predictions, a few hundred images per file, coordinates to 0.1 px."""
    os.makedirs(folder, exist_ok=True)
    stems = sorted(preds)
    files = []
    for part, start in enumerate(range(0, len(stems), PART_IMAGES), 1):
        file = os.path.join(folder, "predictions_%s_part%02d.jsonl" % (name, part))
        with open(file, "w", encoding="utf-8", newline="\n") as f:
            for stem in stems[start:start + PART_IMAGES]:
                rows = [[p[0], round(p[1], 3), *(round(v, 1) for v in p[2:6])]
                        for p in preds[stem]]
                f.write(json.dumps({"image": stem, "boxes": rows}, separators=(",", ":")) + "\n")
        files.append(os.path.basename(file))
    return files


def environment(device):
    import torch
    import ultralytics

    on_gpu = device != "cpu"
    return {"device": torch.cuda.get_device_name(0) if on_gpu else (platform.processor() or "cpu"),
            "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "python": platform.python_version()}


def pick_device(asked):
    import torch

    if asked is None:
        return 0 if torch.cuda.is_available() else "cpu"
    return "cpu" if asked == "cpu" else int(asked)


# ---------------------------------------------------------------------------
# val: thresholds on validation
# ---------------------------------------------------------------------------

def run_val(cfg, config_path, device, workdir):
    folders, names = split_folders(cfg["data"])
    commit, dirty = git_state()
    thresholds_out = {}
    report = {"split": "val", "command": "evaluate.py val", "git_commit": commit,
              "uncommitted_tracked_files": dirty, "config_file": rel(config_path),
              "environment": environment(device), "models": {}}
    for name, m in cfg["models"].items():
        weights = resolve(m["weights"])
        model, head = load_model(weights)
        class_map = pp.parse_class_map(m["class_map"])
        preds, sizes = predict_folder(model, folders["val"], class_map, m["detect"],
                                      cfg["predict_conf"], cfg["batch"], device)
        gts = load_split_labels(folders["val"], sizes, names)
        chosen, curves = {}, {}
        for cls in pp.CLASSES:
            matching = mt.match_class(preds, gts, cls, ("iou", 0.5))
            conf, counts, curve = mt.choose_conf(matching)
            if counts["tp"] == 0:
                print("WARNING: %s: no %s was found on validation at any threshold; the "
                      "threshold %.2f is the lowest of the grid, not a choice"
                      % (name, cls, conf))
            chosen[cls] = conf
            curves[cls] = [[c, f] for c, f in curve]
        thresholds_out[name] = {
            "player": chosen["player"], "ball": chosen["ball"],
            "weights_sha256": sha256(weights), "detect": m["detect"], **head,
            "chosen_on": "validation, best F1 at IoU 0.5 on a grid from %s to %s"
                         % (min(mt.GRID), max(mt.GRID)),
            "git_commit": commit}
        entry = {"weights": rel(weights), "weights_sha256": thresholds_out[name]["weights_sha256"],
                 "detect": m["detect"], **head, "images": len(sizes),
                 "matches": len({match_id(s) for s in sizes}),
                 "predict_conf": cfg["predict_conf"],
                 "counts_at_chosen_thresholds": score(preds, gts, chosen),
                 "f1_by_threshold": curves}
        if m.get("ap_data"):
            entry["ap"] = average_precision(model, m["ap_data"], "val", m["detect"],
                                            cfg["ap_conf"], cfg["batch"], device,
                                            m.get("ap_classes"), workdir)
            entry["ap_conf"] = cfg["ap_conf"]
        else:
            entry["ap"] = None
        report["models"][name] = entry
        print("%s: thresholds player %.2f, ball %.2f" % (name, chosen["player"], chosen["ball"]))
    write_json(resolve(cfg["thresholds_file"]), thresholds_out)
    write_json(os.path.join(resolve(cfg["val_out"]), "val_result.json"), report)
    print("wrote %s and %s/val_result.json. Commit both before the test run."
          % (cfg["thresholds_file"], cfg["val_out"]))
    return report


# ---------------------------------------------------------------------------
# test: once
# ---------------------------------------------------------------------------

def check_ready_for_test(cfg, thresholds, hash_of=sha256):
    """Everything that must hold before a test image is opened. Returns problems."""
    problems = []
    for name, m in cfg["models"].items():
        t = thresholds.get(name)
        if t is None:
            problems.append("model %r has no thresholds: run `evaluate.py val` first" % name)
            continue
        weights = resolve(m["weights"])
        if not os.path.exists(weights):
            problems.append("model %r: weights file not found" % name)
        elif hash_of(weights) != t["weights_sha256"]:
            problems.append("model %r: the weights are not the file the thresholds were "
                            "chosen with (hash differs)" % name)
        if t["detect"] != m["detect"]:
            problems.append("model %r: detection settings differ from those the thresholds "
                            "were chosen with" % name)
        for cls in pp.CLASSES:
            if not isinstance(t.get(cls), (int, float)):
                problems.append("model %r: no %s threshold" % (name, cls))
    return problems


SKIP_DIRS = {".git", "data", "runs", "datasets", ".venv", "venv", "node_modules",
             "__pycache__", ".ultralytics", ".pytest_cache"}


def find_test_runs_on_disk(root=None):
    """Folders under the repository that hold the STARTED.json of a test run."""
    root = root or ROOT
    found = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if "STARTED.json" in files:
            try:
                record = read_json(os.path.join(folder, "STARTED.json"))
            except (OSError, ValueError):
                record = {}
            if not isinstance(record, dict) or record.get("command", "evaluate.py test") \
                    == "evaluate.py test":
                found.append(os.path.relpath(folder, root).replace(os.sep, "/"))
    return sorted(found)


def find_test_runs_in_history():
    """Folders of test runs that were ever committed, also if deleted since."""
    out = git("log", "--all", "--diff-filter=A", "--name-only", "--format=", "--",
              "STARTED.json", "*/STARTED.json")
    return sorted({os.path.dirname(line.strip()) or "." for line in out.splitlines()
                   if line.strip()})


def git_ignores(path):
    """True if git would ignore a file in this folder (so it could never be committed)."""
    probe = os.path.join(os.path.relpath(os.path.abspath(path), ROOT), "STARTED.json")
    out = subprocess.run(["git", "check-ignore", "-q", "--", probe], cwd=ROOT,
                         capture_output=True, text=True)
    if out.returncode not in (0, 1):
        raise EvalError("git check-ignore failed: %s" % out.stderr.strip())
    return out.returncode == 0


def output_folder_problem(folder):
    """Why a test run must not write to `folder`, or None.

    The folder must be one that the search for earlier runs reads and that git can
    commit. Otherwise a run there would leave no trace for the next run to find, and
    its numbers could not be committed.
    """
    relative = os.path.relpath(os.path.abspath(folder), ROOT)
    if relative.startswith("..") or relative == ".":
        return "test_out must be a folder inside the repository"
    skipped = [part for part in relative.replace("\\", "/").split("/") if part in SKIP_DIRS]
    if skipped:
        return ("test_out lies under %r, which the search for earlier test runs does not "
                "read; use a folder under docs/" % skipped[0])
    if git_ignores(folder):
        return ("test_out lies in a folder that git ignores, so the result could not be "
                "committed and a later run could not find it; use a folder under docs/")
    return None


def earlier_test_runs():
    return sorted(set(find_test_runs_on_disk()) | set(find_test_runs_in_history()))


def claim_test_run(base, record, rerun_reason=None, earlier=()):
    """Create the output folder of a test run and write STARTED.json. Returns the folder.

    `earlier` lists every test run on record (earlier_test_runs), wherever its output
    is. If there is one, or `base` exists, a reason is needed; then the next free folder
    `<base>-2`, `<base>-3`, ... is used and every earlier folder is kept.
    """
    earlier = sorted(set(earlier))
    folder, n = base, 1
    while os.path.exists(folder):
        if rel(folder) not in earlier:
            earlier.append(rel(folder))
        n += 1
        folder = "%s-%d" % (base, n)
    if earlier and not (rerun_reason and rerun_reason.strip()):
        raise EvalError(
            "the test set has already been used (on record: %s). The plan allows one "
            "test run. If a bug forces another, pass --rerun-reason \"...\": the earlier "
            "output is kept and the reason is recorded." % ", ".join(earlier))
    os.makedirs(folder)
    write_json(os.path.join(folder, "STARTED.json"),
               {**record, "run_number": len(earlier) + 1, "earlier_runs": earlier,
                "rerun_reason": rerun_reason if earlier else None,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return folder


def preflight_models(cfg, thresholds, folders):
    """Load every model and check what could still fail after the test set is claimed.

    Reads no test image: only file names, data configs and the weights.
    Returns (loaded models {name: (model, head)}, problems).
    """
    loaded, problems = {}, []
    for name, m in cfg["models"].items():
        try:
            model, head = load_model(resolve(m["weights"]))
        except Exception as e:                       # any loading error stops the run here
            problems.append("model %r does not load: %s" % (name, e))
            continue
        loaded[name] = (model, head)
        if head["end2end"] != thresholds[name].get("end2end"):
            problems.append("model %r: the head differs from the validation run" % name)
        absent = sorted(set(pp.parse_class_map(m["class_map"])) - model_class_ids(model))
        if absent:
            problems.append("model %r: class_map names class id(s) %s, which the model "
                            "does not have" % (name, absent))
        if m.get("ap_data"):
            try:
                ap_folders, _ = split_folders_any(m["ap_data"])
            except Exception as e:
                problems.append("model %r: ap_data does not resolve: %s" % (name, e))
                continue
            own_labels = os.path.abspath(resolve(m["ap_data"])) != os.path.abspath(resolve(cfg["data"]))
            if ap_folders["test"] is None or not os.path.isdir(ap_folders["test"]):
                problems.append("model %r: ap_data has no test folder, so AP on the test "
                                "set would fail after the run has started. If its test "
                                "labels have not been made yet, make them first (for the "
                                "label set with COCO ids: scripts/make_coco_id_labels.py "
                                "--split test, see docs/test-procedure.md)" % name)
            elif own_labels and (os.path.normcase(os.path.abspath(ap_folders["test"]))
                                 == os.path.normcase(os.path.abspath(folders["test"]))):
                problems.append("model %r: ap_data is another data file but points at the "
                                "test folder of the data config, so AP would be computed "
                                "against labels with the wrong class ids" % name)
            elif not os.path.isdir(labels_dir_of(ap_folders["test"])):
                problems.append("model %r: ap_data has no labels next to its test images" % name)
            elif not same_images(ap_folders["test"], folders["test"]):
                problems.append("model %r: the test folder of ap_data holds other image "
                                "names than the test folder of the data config" % name)
    return loaded, problems


def run_test(cfg, config_path, device, workdir, rerun_reason=None, check_only=False):
    commit, dirty = git_state()
    if dirty:
        raise EvalError("uncommitted changes in tracked files (%s). Commit first: the test "
                        "result must point at the exact code, thresholds and settings."
                        % ", ".join(dirty[:5]))
    thresholds_path = resolve(cfg["thresholds_file"])
    if not os.path.exists(thresholds_path):
        raise EvalError("no thresholds file: run `evaluate.py val` and commit it first")
    # The config was read relative to the working directory, so check that very file.
    inputs = [os.path.abspath(config_path), cfg["thresholds_file"], cfg["data"]] \
        + [m["ap_data"] for m in cfg["models"].values() if m.get("ap_data")]
    loose = not_committed(sorted(set(inputs)))
    if loose:
        raise EvalError("not committed in this repository: %s. The config, the thresholds "
                        "and the data files of the test run must be in the commit that "
                        "the result records." % ", ".join(rel(p) for p in loose))
    out_base = os.path.abspath(resolve(cfg["test_out"]))
    problem = output_folder_problem(out_base)
    if problem:
        raise EvalError(problem)
    thresholds = read_json(thresholds_path)
    problems = check_ready_for_test(cfg, thresholds)
    folders, names = split_folders(cfg["data"])
    if folders["test"] is None or not os.path.isdir(folders["test"]):
        problems.append("the data config names no test folder")
    elif not os.path.isdir(labels_dir_of(folders["test"])):
        problems.append("no labels folder next to the test images")
    if problems:
        raise EvalError("not ready for the test run:\n  - " + "\n  - ".join(problems))
    earlier = earlier_test_runs()
    if earlier and not (rerun_reason and rerun_reason.strip()):
        claim_test_run(out_base, {}, rerun_reason, earlier)       # raises, creates nothing
    loaded, problems = preflight_models(cfg, thresholds, folders)
    if problems:
        raise EvalError("not ready for the test run:\n  - " + "\n  - ".join(problems))

    if check_only:
        print("check only: everything is in place for the test run at commit %s (%d "
              "model(s)). Nothing was claimed and no test image or label was read."
              % (commit[:7], len(loaded)))
        return None
    record = {"command": "evaluate.py test", "git_commit": commit,
              "config_file": rel(config_path), "thresholds_file": rel(thresholds_path),
              "thresholds": thresholds, "environment": environment(device)}
    out = claim_test_run(out_base, record, rerun_reason, earlier)   # no test image read before this line
    report = {"split": "test", **record, "models": {}}
    result_file = os.path.join(out, "test_result.json")
    failed = []
    for name, m in cfg["models"].items():
        model, head = loaded[name]
        class_map = pp.parse_class_map(m["class_map"])
        preds, sizes = predict_folder(model, folders["test"], class_map, m["detect"],
                                      cfg["predict_conf"], cfg["batch"], device)
        gts = load_split_labels(folders["test"], sizes, names)
        chosen = {cls: thresholds[name][cls] for cls in pp.CLASSES}
        entry = {"weights": rel(resolve(m["weights"])),
                 "weights_sha256": thresholds[name]["weights_sha256"],
                 "detect": m["detect"], **head, "images": len(sizes),
                 "matches": len({match_id(s) for s in sizes}),
                 "predict_conf": cfg["predict_conf"],
                 "counts_at_validation_thresholds": score(preds, gts, chosen),
                 "prediction_files": write_predictions(out, name, preds),
                 "ap": None, "ap_status": "not asked (no ap_data)"}
        report["models"][name] = entry
        write_json(result_file, report)          # the counts are on disk before AP starts
        if m.get("ap_data"):
            entry["ap_conf"] = cfg["ap_conf"]
            try:
                entry["ap"] = average_precision(model, m["ap_data"], "test", m["detect"],
                                                cfg["ap_conf"], cfg["batch"], device,
                                                m.get("ap_classes"), workdir)
                entry["ap_status"] = "ok"
            except Exception as e:               # keep the counts, record the failure
                entry["ap_status"] = "FAILED: %s: %s" % (type(e).__name__, str(e)[:300])
                failed.append(name)
            write_json(result_file, report)
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(result_file, report)
    if failed:
        raise EvalError("the test run is on record in %s with the counts of every model, "
                        "but AP failed for: %s. See ap_status in test_result.json. Another "
                        "run needs --rerun-reason." % (rel(out), ", ".join(failed)))
    print("wrote %s/test_result.json. Commit the whole folder. Do not change the model "
          "or the thresholds because of what it says." % rel(out))
    return report


# ---------------------------------------------------------------------------
# clip: the filter steps on the hand-labelled frames
# ---------------------------------------------------------------------------

def read_mot_players(path, frames):
    """Supplied player boxes (MOT text: frame,id,x,y,w,h,...) for the given frames."""
    wanted = set(frames)
    out = {f: [] for f in wanted}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame = int(parts[0])
            if frame in wanted:
                x, y, w, h = (float(v) for v in parts[2:6])
                out[frame].append((x, y, x + w, y + h))
    empty = sorted(f for f, boxes in out.items() if not boxes)
    if empty:
        raise EvalError("no supplied player box for labelled frame(s), e.g. %s" % empty[:3])
    return out


def clip_region(box, roi):
    """(box cut to the region, share of the box area that lies inside)."""
    if roi is None:
        return box, 1.0
    x1, y1 = max(box[0], roi[0]), max(box[1], roi[1])
    x2, y2 = min(box[2], roi[0] + roi[2]), min(box[3], roi[1] + roi[3])
    area = (box[2] - box[0]) * (box[3] - box[1])
    if x2 <= x1 or y2 <= y1 or area <= 0:
        return None, 0.0
    return (x1, y1, x2, y2), (x2 - x1) * (y2 - y1) / area


def load_clip_labels(path):
    """Check the label file of tools/label_clip.html. Returns (document, {frame: entry})."""
    doc = read_json(path)
    if doc.get("format") != "clip-labels-1":
        raise EvalError("not a clip label file (format clip-labels-1 expected)")
    by_frame = {}
    for entry in doc["labels"]:
        f = entry["frame"]
        if f in by_frame:
            raise EvalError("frame %s is labelled twice" % f)
        if entry.get("ball_state") not in mt.BALL_STATES:
            raise EvalError("frame %s: the ball is not labelled (visible, hidden or out)" % f)
        if not entry.get("referees_done"):
            raise EvalError("frame %s: referees are not marked as done" % f)
        by_frame[f] = entry
    frames = sorted(by_frame)
    if not frames:
        raise EvalError("the label file has no frames")
    if frames != list(range(frames[0], frames[0] + len(frames))):
        raise EvalError("labelled frames are not consecutive; the filters work across frames")
    return doc, by_frame


def clip_truth(by_frame, players, roi):
    """Ball labels, player boxes (supplied players plus hand-labelled referees) and ignore
    regions per frame. People who are less than half inside the analysed region become
    ignore regions: the detector may or may not report a person cut by the edge."""
    ball, gts, ignore = {}, {}, {}
    for f, entry in by_frame.items():
        state, box = entry["ball_state"], entry.get("ball")
        moved = False
        if state == "visible":
            cut, share = clip_region(tuple(box), roi)
            if share < 0.5:
                state, box, moved = "out", None, True     # outside the analysed region
        ball[f] = {"ball_state": state, "ball": tuple(box) if state == "visible" else None,
                   "labelled_visible_but_outside_region": moved}
        gts[f], ignore[f] = [], [tuple(r) for r in entry.get("ignore", [])]
        people = list(players[f]) + [tuple(r["xyxy"]) for r in entry.get("referees", [])]
        for person in people:
            cut, share = clip_region(person, roi)
            if share >= 0.5:
                gts[f].append(("player", *cut))
            elif cut is not None:
                ignore[f].append(cut)
    return ball, gts, ignore


def clip_steps(config):
    """The rows of the before/after table: one step added at a time."""
    final = pp.merged_config(config)
    ball_off = {**final["ball"], "track_filter": False, "interpolate": False}
    player_off = {"min_track_frames": 0, "keep_untracked": True}
    steps = [
        ("1 shared threshold 0.25, no filter",
         {"thresholds": {"player": 0.25, "ball": 0.25}, "player": player_off, "ball": ball_off}),
        ("2 class thresholds from validation",
         {"thresholds": final["thresholds"], "player": player_off, "ball": ball_off}),
        ("3 + drop short player tracks",
         {"thresholds": final["thresholds"], "player": final["player"], "ball": ball_off}),
    ]
    if final["ball"]["track_filter"]:
        steps.append(("4 + ball track filter",
                      {"thresholds": final["thresholds"], "player": final["player"],
                       "ball": {**final["ball"], "interpolate": False}}))
        if final["ball"]["interpolate"]:
            steps.append(("5 + ball interpolation",
                          {"thresholds": final["thresholds"], "player": final["player"],
                           "ball": final["ball"]}))
    return steps


def score_clip(raw, meta, steps, ball, gts, ignore):
    width = meta.get("analysed_width", meta["width"])
    rows = []
    for name, settings in steps:
        frames = pp.postprocess(raw, settings, width, meta["fps"], meta.get("cuts", ()))
        row = {"step": name, "settings": settings,
               "ball": {mt.rule_name(r): mt.ball_step_counts(frames, ball, r) for r in CLIP_RULES},
               "player_IoU_0.5": mt.player_step_counts(frames, gts, ignore)}
        rows.append(row)
    return rows


def sensitivity(raw, meta, final, ball):
    """Ball counts for other filter settings. FOR THE RECORD ONLY: nothing is chosen from
    this table, because choosing on the clip that is reported would spoil the result."""
    width = meta.get("analysed_width", meta["width"])
    base = pp.merged_config(final)
    rows = []
    variants = [("max_speed", v) for v in (0.15, 0.3, 0.45, 0.75)] \
        + [("min_hits", v) for v in (2, 3, 5)] + [("max_gap_s", v) for v in (0.12, 0.2, 0.4)]
    for key, value in variants:
        settings = {**base, "ball": {**base["ball"], key: value}}
        frames = pp.postprocess(raw, settings, width, meta["fps"], meta.get("cuts", ()))
        rows.append({"changed": key, "value": value,
                     "is_the_reported_setting": base["ball"][key] == value,
                     "ball_centre_within_one_ball_size": mt.ball_step_counts(frames, ball, ("centre",))})
    return rows


OUT_MEANS = ("\"Out\" covers two cases that the labels cannot tell apart: the ball is out of "
             "the picture, or it is in the picture but outside the region that the detector "
             "was given (for example a high ball above the players). Frames marked out or "
             "hidden are not in the recall: recall is over the frames where the ball was "
             "visible inside the region.")


def validation_thresholds_for(weights_hash, thresholds):
    """(model name, {"player": c, "ball": c}) of the model with this weights hash."""
    for name, t in sorted(thresholds.items()):
        if t.get("weights_sha256") == weights_hash:
            return name, {cls: t[cls] for cls in pp.CLASSES}
    return None, None


def check_clip_inputs(config, meta, thresholds, labelled, raw_frames):
    """What must hold before the clip is counted. Returns (model name, problems)."""
    problems = []
    lowest = min(0.25, *config["thresholds"].values())
    if meta["detect_config"]["conf"] > lowest:
        problems.append("the raw detections were saved at conf %s, above a threshold used "
                        "here (%s)" % (meta["detect_config"]["conf"], lowest))
    missing = sorted(f for f in labelled if f not in raw_frames)
    if missing:
        problems.append("labelled frames missing from the raw detections, e.g. %s" % missing[:3])
    name = None
    weights_hash = meta.get("weights_sha256")
    if not weights_hash:
        problems.append("the raw run does not record the hash of its weights; run infer.py "
                        "again with this version")
    else:
        name, chosen = validation_thresholds_for(weights_hash, thresholds)
        if name is None:
            problems.append("no model in the validation thresholds file has the weights "
                            "hash of the raw run: run `evaluate.py val` for this model first")
        elif chosen != {cls: config["thresholds"][cls] for cls in pp.CLASSES}:
            problems.append("the thresholds of the clip config %s are not those chosen on "
                            "validation for model %r %s"
                            % (config["thresholds"], name, chosen))
    return name, problems


def run_clip(args):
    out = resolve(args.out)
    if os.path.exists(out):
        raise EvalError("%s exists. The clip is measured once with settings fixed "
                        "beforehand; keep that result. If a bug forces a second run, use "
                        "another --out and give the reason with --reason." % rel(out))
    commit, dirty = git_state()
    if dirty:
        raise EvalError("uncommitted changes in tracked files (%s). Commit the filter "
                        "settings before the clip is measured." % ", ".join(dirty[:5]))
    loose = not_committed([os.path.abspath(args.config), args.thresholds])
    if loose:
        raise EvalError("not committed in this repository: %s" % ", ".join(rel(p) for p in loose))
    try:
        config = pp.merged_config({k: v for k, v in read_json(args.config).items()
                                   if k in pp.DEFAULTS})
    except pp.ConfigError as e:
        raise EvalError("configuration error: %s" % e)
    run = read_json(os.path.join(args.raw, "run.json"))
    meta = run["video_and_model"]
    with open(os.path.join(args.raw, "raw.jsonl"), encoding="utf-8") as f:
        raw = [json.loads(line) for line in f if line.strip()]
    doc, by_frame = load_clip_labels(args.labels)
    model_name, problems = check_clip_inputs(config, meta, read_json(resolve(args.thresholds)),
                                             by_frame, {fr["frame"] for fr in raw})
    if problems:
        raise EvalError("not ready for the clip run:\n  - " + "\n  - ".join(problems))
    roi = meta.get("roi")
    players = read_mot_players(args.players, by_frame)
    ball, gts, ignore = clip_truth(by_frame, players, roi)
    steps = clip_steps(config)
    raw_numbers = [fr["frame"] for fr in raw]
    sides = sorted(max(v["ball"][2] - v["ball"][0], v["ball"][3] - v["ball"][1])
                   for v in ball.values() if v["ball"] is not None)
    moved = sum(1 for v in ball.values() if v["labelled_visible_but_outside_region"])
    ball_frames = {s: sum(1 for v in ball.values() if v["ball_state"] == s)
                   for s in mt.BALL_STATES}
    ball_frames["out_of_which_labelled_visible_but_outside_the_region"] = moved
    ball_frames["out_of_which_marked_out_by_the_labeller"] = ball_frames["out"] - moved
    result = {
        "git_commit": commit, "config_file": rel(args.config),
        "reason_for_this_run": args.reason,
        "labels_file": rel(args.labels), "labels_sha256": sha256(args.labels),
        "label_method": doc.get("method"), "video_and_model": meta,
        "model": model_name, "weights_sha256": meta["weights_sha256"],
        "thresholds_file": rel(resolve(args.thresholds)),
        "thresholds_checked": "equal to the validation thresholds of model %r" % model_name,
        "frames_labelled": len(by_frame), "first_frame": min(by_frame),
        "raw_frames_used_by_the_filters": len(raw),
        "raw_frames_before_the_labelled_stretch": sum(1 for n in raw_numbers if n < min(by_frame)),
        "raw_frames_after_the_labelled_stretch": sum(1 for n in raw_numbers if n > max(by_frame)),
        "analysed_region": roi,
        "detector_image_size": meta["detect_config"].get("imgsz"),
        "detector_image_size_in_clip_config": read_json(args.config).get("detect", {}).get("imgsz"),
        "ball_frames": ball_frames,
        "what_out_means": OUT_MEANS,
        "labelled_ball_box_side_px": ({"min": sides[0], "median": sides[len(sides) // 2],
                                       "max": sides[-1]} if sides else None),
        "player_boxes": sum(len(v) for v in gts.values()),
        "notes": [
            "Filters run on all raw frames; only labelled frames are counted.",
            "The ball filter is offline: it reads the whole clip before it decides.",
            OUT_MEANS,
            "A box on a frame whose ball is hidden or out counts as a false positive, "
            "interpolated boxes included.",
            "The headline ball rule allows a distance of one labelled box side, and the "
            "labeller set that side by hand (see labelled_ball_box_side_px).",
            "Player labels are the supplied boxes of the 22 players plus hand-labelled "
            "referees; other people are ignore regions if labelled, false positives if not.",
            "One short clip shows how the filters behave, not how they perform in general.",
        ],
        "steps": score_clip(raw, meta, steps, ball, gts, ignore),
        "sensitivity_not_used_for_any_choice": sensitivity(raw, meta, config, ball),
    }
    write_json(os.path.join(out, "clip_result.json"), result)
    lines = ["| Step | Ball TP | Ball FP | Missed | of FP: ball hidden or out | interpolated TP / FP "
             "| Ball precision | Ball recall | Player precision | Player recall |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for row in result["steps"]:
        b, p = row["ball"]["centre within one ball size"], row["player_IoU_0.5"]
        lines.append("| %s | %d | %d | %d | %d | %d / %d | %.3f | %.3f | %.3f | %.3f |" % (
            row["step"], b["tp"], b["fp"], b["missed"], b["fp_ball_hidden"] + b["fp_ball_out"],
            b["tp_interpolated"], b["fp_interpolated"], b["precision"], b["recall"],
            p["precision"], p["recall"]))
    table = "\n".join(lines)
    side = result["labelled_ball_box_side_px"]
    header = (
        "Model %s (weights sha256 %s...), thresholds as chosen on validation. Detector "
        "image size %s on the analysed region %s. %d labelled "
        "frames: ball visible inside the analysed region in %d, hidden in %d, out in %d "
        "(%d marked out by the labeller, %d labelled visible but outside the region).\n\n"
        "%s\n\nBall matched when the centre of the box is within one labelled box side "
        "of the labelled centre (side set by hand: %s px); players at IoU 0.5.\n"
        % (model_name, meta["weights_sha256"][:12], meta["detect_config"].get("imgsz"),
           roi if roi is not None else "(whole frame)", len(by_frame), ball_frames["visible"],
           ball_frames["hidden"], ball_frames["out"], ball_frames["out"] - moved, moved,
           OUT_MEANS, "median %s, %s to %s" % (side["median"], side["min"], side["max"])
           if side else "no visible ball"))
    with open(os.path.join(out, "clip_table.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("%s\n%s\n" % (header, table))
    print(header)
    print(table)
    return result


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("val", "test"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, help="configs/eval.json")
        p.add_argument("--device", default=None, help="for example 0 or cpu")
        p.add_argument("--workdir", default=os.path.join(ROOT, "runs", "eval"),
                       help="folder for Ultralytics' own output (not committed)")
        if name == "test":
            p.add_argument("--rerun-reason", default=None,
                           help="needed for a second test run; recorded with the result")
            p.add_argument("--check-only", action="store_true",
                           help="run every check that comes before the test run, load the "
                                "models, then stop: nothing is claimed, no test image read")
    p = sub.add_parser("clip")
    p.add_argument("--raw", required=True, help="output folder of an infer.py run on the clip")
    p.add_argument("--config", required=True, help="infer config with the final settings")
    p.add_argument("--labels", required=True, help="label file from tools/label_clip.html")
    p.add_argument("--players", required=True, help="supplied player boxes (MOT text)")
    p.add_argument("--thresholds", default="configs/eval_thresholds.json",
                   help="validation thresholds written by `evaluate.py val`")
    p.add_argument("--reason", default=None,
                   help="why this is not the first clip run, if it is not; recorded")
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        if args.command == "clip":
            run_clip(args)
        else:
            cfg = load_eval_config(args.config)
            device = pick_device(args.device)
            if args.command == "val":
                run_val(cfg, args.config, device, args.workdir)
            else:
                run_test(cfg, args.config, device, args.workdir, args.rerun_reason,
                         check_only=args.check_only)
    except EvalError as e:
        raise SystemExit("evaluate.py: %s" % e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
