"""Path cleaning of scripts/export_run_evidence.py. Needs no GPU, dataset or run output."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_run_evidence as ev  # noqa: E402

BS = chr(92)  # a backslash; paths are built here so that this file holds no absolute path
ROOT = "Q:" + BS + "work" + BS + "football_proj"
HOME = "C:" + BS + "Users" + BS + "somebody"


def test_root_becomes_relative_in_all_spellings():
    for sep in (BS, "/", BS + BS):
        root = ROOT.replace(BS, sep)
        text = "data: %s%sconfigs%sh250.yaml\nsave_dir: %s%sruns%sr1\n" % (
            root, sep, sep, root, sep, sep)
        out = ev.clean_text(text, ROOT, HOME)
        assert out == "data: ./configs/h250.yaml\nsave_dir: ./runs/r1\n"
        assert ev.find_leaks(out, "somebody") == []


def test_case_of_drive_letter_does_not_matter():
    out = ev.clean_text("q:" + BS + "WORK" + BS + "football_proj" + BS + "x.pt", ROOT, HOME)
    assert out == "./x.pt"


def test_home_folder_is_replaced():
    text = 'File "%s%sAppData%sPython%slib.py", line 3' % (HOME, BS, BS, BS)
    out = ev.clean_text(text, ROOT, HOME)
    assert out == 'File "<home>/AppData/Python/lib.py", line 3'
    assert ev.find_leaks(out, "somebody") == []


def test_leftover_paths_are_reported():
    other_drive = "E:" + BS + "elsewhere" + BS + "file.txt"
    assert ev.find_leaks(ev.clean_text(other_drive, ROOT, HOME), "somebody")
    assert ev.find_leaks(BS + "Users" + BS + "another" + BS + "x", "somebody")
    assert ev.find_leaks("/" + "home" + "/another/x", "somebody")
    assert ev.find_leaks("made by SomeBody today", "somebody")


def test_ordinary_log_text_is_not_a_leak():
    text = ("see https://docs.example.org/page for more\n"
            "      1/26      2.46G      1.526   640: 100% 898/898 6.7it/s\n"
            "Box(P          R      mAP50  mAP50-95): all 2726\n"
            "optimizer: AdamW(lr=0.001, momentum=0.937)\n")
    assert ev.find_leaks(text, "somebody") == []


def test_progress_bars_are_dropped_from_logs():
    raw = ("Starting training\n"
           "\x1b[K  1/3  640: 10% \u2501\u2500\u2500 9/90 6.0it/s\r\n"
           "\x1b[K  1/3  640: 100% \u2501\u2501\u2501 90/90 6.0it/s\n"
           "   all  2726  39039  0.9  0.4\n")
    assert ev.log_without_progress(raw) == "Starting training\n   all  2726  39039  0.9  0.4\n"


def test_export_refuses_to_write_when_a_path_remains(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "val_best.json").write_text(json.dumps(
        {"per_class": {"ball": {"ap50": 0.1, "ap50_95": 0.05}}}), encoding="utf-8")
    (run / "args.yaml").write_text("model: E:" + BS + "elsewhere" + BS + "w.pt\n",
                                   encoding="utf-8")
    out = tmp_path / "out"
    err = ev.export("x", run, None, tmp_path / "none.csv", out, root=ROOT, home=HOME)
    assert err and "paths remain" in err
    assert not out.exists()


def test_export_writes_cleaned_files(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "val_best.json").write_text(json.dumps(
        {"weights": "runs/x/weights/best.pt",
         "per_class": {"ball": {"ap50": 0.1, "ap50_95": 0.05}}}), encoding="utf-8")
    (run / "run_state.json").write_text(json.dumps(
        {"optimizer_line": "AdamW(lr=0.001, momentum=0.937)", "batch_used": 16}),
        encoding="utf-8")
    (run / "args.yaml").write_text("data: " + ROOT + BS + "configs" + BS + "h250.yaml\n",
                                   encoding="utf-8")
    out = tmp_path / "out"
    assert ev.export("x", run, None, tmp_path / "none.csv", out, root=ROOT, home=HOME) is None
    assert (out / "args.yaml").read_text(encoding="utf-8") == "data: ./configs/h250.yaml\n"
    final = json.loads((out / "final_validation.json").read_text(encoding="utf-8"))
    assert final["batch_used"] == 16 and final["optimizer_line"].startswith("AdamW")


def test_validation_settings_refuse_the_nms_free_head():
    ok, err = ev.validation_settings("nms: null\nconf: null\niou: null\nmax_det: null\n", "")
    assert err is None and ok["nms_iou"] == 0.7 and ok["conf"] == 0.001
    ok, err = ev.validation_settings("nms: null\nmax_det: 300\n", "")  # as after a resume
    assert err is None and ok["args_yaml_values"]["max_det"] == "300"
    bad, err = ev.validation_settings("nms: null\nmax_det: 100\n", "")
    assert bad is None and "max_det" in err
    bad, err = ev.validation_settings("nms: false\n", "")
    assert bad is None and "nms" in err
    bad, err = ev.validation_settings("nms: null\niou: 0.5\n", "")
    assert bad is None and "iou" in err
