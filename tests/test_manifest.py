"""Checks on data_manifest/manifest.csv that need neither the dataset nor a GPU."""
import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data_manifest" / "manifest.csv"
MATCH_RE = re.compile(r"^(.*?)_\d+(?:_\d+)?$")  # same rule as scripts/prepare_data.py
FOLDERS = {"train": "train", "valid": "val", "test": "test"}  # folder -> split


def rows():
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_every_split_has_images():
    splits = {r["split"] for r in rows()}
    assert splits == {"train", "val", "test"}


def test_no_match_in_two_splits():
    seen = defaultdict(set)
    for r in rows():
        seen[r["match_id"]].add(r["split"])
    shared = sorted(m for m, s in seen.items() if len(s) > 1)
    assert shared == []


def test_rows_are_unique_relative_and_consistent():
    images = set()
    for r in rows():
        img = r["image"]
        assert img not in images, "duplicate row: " + img
        images.add(img)
        parts = img.split("/")
        assert len(parts) == 3 and parts[1] == "images", img
        assert ":" not in img and "\\" not in img and ".." not in parts, img
        assert FOLDERS[parts[0]] == r["split"], img
        m = MATCH_RE.match(parts[2].rsplit(".", 1)[0])
        assert m and m.group(1) == r["match_id"], img
