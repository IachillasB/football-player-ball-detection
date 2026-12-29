"""scripts/make_coco_id_labels.py on a made-up split. Needs no GPU, dataset or model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_coco_id_labels as mk  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def fake_split(folder):
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    for name in ("a_1", "b_2", "c_3"):
        (folder / "images" / (name + ".jpg")).write_bytes(b"not a real image " + name.encode())
    (folder / "labels" / "a_1.txt").write_text(
        "1 0.5 0.5 0.1 0.2\n0 0.25 0.75 0.01 0.02\n1 0.1 0.1 0.05 0.1\n", encoding="utf-8")
    (folder / "labels" / "b_2.txt").write_text("", encoding="utf-8")  # no objects
    # c_3 has no label file: a background image


def test_only_the_class_id_changes(tmp_path):
    src, dst = tmp_path / "src" / "valid", tmp_path / "out" / "valid"
    fake_split(src)
    n_img, n_link, n_copy, n_lab, boxes = mk.convert(src, dst, count_boxes=True)
    assert (n_img, n_link + n_copy, n_lab) == (3, 3, 2)
    assert boxes == {"0": 2, "32": 1}
    assert (dst / "labels" / "a_1.txt").read_text(encoding="utf-8") == (
        "0 0.5 0.5 0.1 0.2\n32 0.25 0.75 0.01 0.02\n0 0.1 0.1 0.05 0.1\n")
    assert (dst / "labels" / "b_2.txt").read_text(encoding="utf-8") == ""
    assert not (dst / "labels" / "c_3.txt").exists()
    for name in ("a_1", "b_2", "c_3"):
        assert (dst / "images" / (name + ".jpg")).read_bytes() == \
            (src / "images" / (name + ".jpg")).read_bytes()
    # the source labels are untouched
    assert (src / "labels" / "a_1.txt").read_text(encoding="utf-8").startswith("1 0.5")


def test_second_run_changes_nothing_and_test_split_reports_no_boxes(tmp_path):
    src, dst = tmp_path / "src" / "test", tmp_path / "out" / "test"
    fake_split(src)
    mk.convert(src, dst, count_boxes=False)
    n_img, n_link, n_copy, n_lab, boxes = mk.convert(src, dst, count_boxes=False)
    assert (n_img, n_link, n_copy, n_lab) == (3, 0, 0, 2)
    assert boxes is None


def test_require_split_fails_clearly_when_the_folder_is_missing(tmp_path):
    import pytest
    with pytest.raises(SystemExit) as e:
        mk.require_split("test", tmp_path)
    assert "--split test" in str(e.value)
    with pytest.raises(SystemExit):
        mk.require_split("train", tmp_path)
    fake_split(tmp_path / "test")
    assert mk.require_split("test", tmp_path) == tmp_path / "test"


def test_split_argument_offers_valid_and_test_only():
    assert mk.SPLITS == ("valid", "test")
    assert mk.REMAP == {"1": "0", "0": "32"}


def test_yaml_is_relative_and_matches_the_committed_file(tmp_path):
    out = tmp_path / "configs" / "coco_ids.yaml"
    out.parent.mkdir()
    mk.write_yaml(out, tmp_path / "data" / "coco_ids")
    text = out.read_text(encoding="utf-8")
    lines = [l for l in text.splitlines() if not l.startswith("#")]
    assert lines[:3] == ["train: ../data/coco_ids/valid/images",
                         "val: ../data/coco_ids/valid/images",
                         "test: ../data/coco_ids/test/images"]
    assert not any(l.startswith("path:") for l in lines)
    assert "  0: person" in lines and "  32: sports ball" in lines and "  79: toothbrush" in lines
    assert sum(1 for l in lines if l.startswith("  ")) == 80
    assert text == (ROOT / "configs" / "coco_ids.yaml").read_text(encoding="utf-8")
