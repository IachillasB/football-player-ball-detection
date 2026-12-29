"""R0: score the COCO-pretrained weights, with no training, on the validation split.

Uses the COCO-id label copy from scripts/make_coco_id_labels.py through the committed
configs/coco_ids.yaml, so that person (0) is compared with player and sports ball (32)
with ball. Appends one row to results.csv. Only split="val" is used here; the test
entry of that yaml is never read by this script.

Usage (from the project root, after make_coco_id_labels.py):
    python scripts/eval_r0.py                     # weights and image size from r1_baseline.yaml
    python scripts/eval_r0.py --csv runs/smoke/results_smoke.csv
    python scripts/eval_r0.py --check    # validate again, compare with the row in results.csv,
                                         # append nothing; exit code 1 if a number differs
"""
import argparse
import os
import sys
import time
from pathlib import Path

import common_t2 as c  # sets YOLO_CONFIG_DIR; import before ultralytics

COCO_IDS = {"player": 0, "ball": 32}  # COCO person and sports ball


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/runs/r1_baseline.yaml",
                    help="run whose starting weights and image size are used")
    ap.add_argument("--csv", default=str(c.RESULTS_CSV))
    ap.add_argument("--check", action="store_true",
                    help="compare with the existing r0_pretrained row instead of appending")
    args = ap.parse_args()

    config_path = (c.ROOT / args.config).resolve()
    t = c.load_yaml(config_path)["train"]
    data = c.ROOT / "configs" / "coco_ids.yaml"
    from make_coco_id_labels import require_split
    require_split("valid")  # a missing folder would otherwise resolve to a wrong path
    os.chdir(c.ROOT)

    import torch
    from ultralytics import YOLO

    w = c.WEIGHTS / t["model"]
    model = YOLO(str(w) if w.exists() else t["model"])
    assert model.names[0] == "person" and model.names[32] == "sports ball"
    t0 = time.time()
    metrics = model.val(data=str(data), split="val", classes=[0, 32], imgsz=t["imgsz"],
                        batch=t["batch"], device=t.get("device", 0),
                        workers=t.get("workers", 8), plots=False,
                        project=str(c.RUNS / "r0_pretrained"), name="val", exist_ok=True)
    pc = c.per_class(metrics, COCO_IDS)
    row = {
        "run_id": "r0_pretrained", "git_commit": c.git_commit(),
        "config": c.rel(config_path) + " (weights and imgsz only)",
        "data_manifest_sha256": c.manifest_sha256(), "model": t["model"],
        "imgsz": t["imgsz"], "batch": t["batch"], "optimizer": "", "lr0": "",
        "epochs_done": 0, "best_epoch": "", "seed": "",
        "changed_from_baseline": "COCO-pretrained weights, no training; COCO person scored "
                                 "as player and sports ball as ball",
        "player_ap50": c.fmt(pc["player"][0]), "player_ap50_95": c.fmt(pc["player"][1]),
        "ball_ap50": c.fmt(pc["ball"][0]), "ball_ap50_95": c.fmt(pc["ball"][1]),
        "train_minutes": "0.0",
        "peak_vram_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20),
        "status": "done",
    }
    if args.check:
        import csv
        with open(args.csv, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f)
                   if r["run_id"] == "r0_pretrained" and r["status"] == "done"]
        if not old:
            sys.exit("no r0_pretrained row to compare with in " + c.rel(args.csv))
        keys = ("player_ap50", "player_ap50_95", "ball_ap50", "ball_ap50_95", "imgsz", "batch")
        diff = {k: (old[-1][k], str(row[k])) for k in keys if old[-1][k] != str(row[k])}
        print("full precision now: %s" % {k: v for k, v in pc.items()})
        print("data yaml: %s" % c.rel(data))
        print("check against %s: %s" % (c.rel(args.csv), "identical" if not diff else diff))
        sys.exit(1 if diff else 0)
    c.append_row(row, args.csv)
    print("validation took %.0f s" % (time.time() - t0))
    print("row appended to %s: %s" % (c.rel(args.csv), row))


if __name__ == "__main__":
    main()
