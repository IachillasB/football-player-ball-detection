"""Runs scripts/check_splits.py on a tiny made-up dataset, then breaks it in one way at
a time and expects the script to fail with the matching message.

The files are written to a temporary folder at test time. They are a few bytes each and
are not images: the script hashes bytes and never decodes them.
"""
import csv
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_splits.py"
LAYOUT = {  # folder -> (split, match ids)
    "train": ("train", ["leagueA_2015_home1-0away", "leagueA_2015_home2-2away"]),
    "valid": ("val", ["leagueB_2016_home0-1away"]),
    "test": ("test", ["leagueC_2017_home3-1away"]),
}


@pytest.fixture
def dataset(tmp_path):
    rows = []
    for folder, (split, matches) in LAYOUT.items():
        (tmp_path / "YOLO" / folder / "images").mkdir(parents=True)
        (tmp_path / "YOLO" / folder / "labels").mkdir(parents=True)
        for match in matches:
            for suffix in ("_0", "_1", "_1_0"):
                stem = match + suffix
                image = tmp_path / "YOLO" / folder / "images" / (stem + ".jpg")
                image.write_bytes(("bytes of " + stem).encode())
                (tmp_path / "YOLO" / folder / "labels" / (stem + ".txt")).write_text("")
                rows.append({"image": "%s/images/%s.jpg" % (folder, stem),
                             "match_id": match, "split": split})
    write_manifest(tmp_path, rows)
    return tmp_path, rows


def write_manifest(root, rows):
    with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "match_id", "split"])
        writer.writeheader()
        writer.writerows(rows)


def run(root, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--manifest", str(root / "manifest.csv"),
         "--yolo-dir", str(root / "YOLO"), "--log", str(root / "log.txt"), *extra],
        capture_output=True, text=True)


def test_clean_dataset_passes_and_writes_the_log(dataset):
    root, _ = dataset
    result = run(root)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "train images      6  distinct matches    2" in result.stdout
    assert "match ids in more than one split: 0" in result.stdout
    assert "groups of identical bytes across splits: 0" in result.stdout
    assert result.stdout.rstrip().splitlines()[-1].startswith("OK:")
    assert (root / "log.txt").read_text(encoding="utf-8") == result.stdout


def test_match_in_two_splits_fails(dataset):
    root, rows = dataset
    # Move one train image of a match to val, on disk and in the manifest.
    stem = "leagueA_2015_home1-0away_1"
    for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
        (root / "YOLO" / "train" / kind / (stem + ext)).rename(
            root / "YOLO" / "valid" / kind / (stem + ext))
    for r in rows:
        if r["image"] == "train/images/%s.jpg" % stem:
            r.update(image="valid/images/%s.jpg" % stem, split="val")
    write_manifest(root, rows)
    result = run(root)
    assert result.returncode == 1
    assert "FAIL: 1 match ids are in more than one split" in result.stdout


def test_identical_bytes_in_two_splits_fail_unless_hashing_is_skipped(dataset):
    root, _ = dataset
    source = root / "YOLO" / "train" / "images" / "leagueA_2015_home1-0away_0.jpg"
    target = root / "YOLO" / "test" / "images" / "leagueC_2017_home3-1away_0.jpg"
    target.write_bytes(source.read_bytes())
    result = run(root)
    assert result.returncode == 1
    assert "FAIL: 1 groups of identical image bytes span more than one split" in result.stdout
    assert run(root, "--no-hash").returncode == 0


def test_manifest_that_no_longer_matches_the_folders_fails(dataset):
    root, rows = dataset
    extra = root / "YOLO" / "valid" / "images" / "leagueD_2018_home0-0away_0.jpg"
    extra.write_bytes(b"new")
    (root / "YOLO" / "valid" / "labels" / "leagueD_2018_home0-0away_0.txt").write_text("")
    result = run(root)
    assert result.returncode == 1
    assert "FAIL: 1 images on disk are not in the manifest" in result.stdout

    extra.unlink()
    (root / "YOLO" / "valid" / "labels" / "leagueD_2018_home0-0away_0.txt").unlink()
    (root / "YOLO" / "test" / "images" / "leagueC_2017_home3-1away_1.jpg").unlink()
    result = run(root)
    assert result.returncode == 1
    assert "FAIL: 1 manifest images are not on disk" in result.stdout
    assert "FAIL: 1 label files have no image" in result.stdout


def test_wrong_split_wrong_match_id_and_duplicate_rows_fail(dataset):
    root, rows = dataset
    broken = [dict(r) for r in rows]
    broken[0]["split"] = "val"
    write_manifest(root, broken)
    assert "rows have a split that differs from the folder on disk" in run(root).stdout

    broken = [dict(r) for r in rows]
    broken[0]["match_id"] = "something_else"
    write_manifest(root, broken)
    result = run(root)
    assert result.returncode == 1
    assert "rows have a match_id that does not follow from the file name" in result.stdout

    write_manifest(root, rows + [rows[0]])
    result = run(root)
    assert result.returncode == 1
    assert "FAIL: 1 manifest rows are duplicates" in result.stdout


def test_image_without_label_and_empty_split_fail(dataset):
    root, rows = dataset
    (root / "YOLO" / "train" / "labels" / "leagueA_2015_home1-0away_0.txt").unlink()
    result = run(root)
    assert result.returncode == 1
    assert "FAIL: 1 images have no label file" in result.stdout

    write_manifest(root, [r for r in rows if r["split"] != "test"])
    result = run(root)
    assert result.returncode == 1
    assert "FAIL: split test is empty" in result.stdout
