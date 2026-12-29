"""Checks on the Docker files that need no Docker: nothing licensed can get into the
image, every package is pinned, and the container does not run as root."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
IGNORED = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
REQUIREMENTS = [line.strip() for line in
                (ROOT / "requirements-docker.txt").read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
INSTRUCTIONS = [line for line in DOCKERFILE.splitlines()
                if line.strip() and not line.lstrip().startswith("#")]


def copied_paths():
    paths = []
    for line in INSTRUCTIONS:
        if line.startswith(("COPY ", "ADD ")):
            paths += line.split()[1:-1]
    return paths


def test_only_named_tracked_files_are_copied():
    assert not any(line.startswith("ADD ") for line in INSTRUCTIONS)
    tracked = set(subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                                 text=True, check=True).stdout.split())
    for path in copied_paths():
        assert not set("*?[") & set(path) and path not in (".", "./"), path
        assert path in tracked, "%s is copied but not tracked" % path
        assert Path(path).suffix in (".py", ".json", ".txt"), path


def test_weights_video_and_data_are_ignored():
    for pattern in ("*.pt", "*.onnx", "*.engine", "*.mp4", "*.jpg", "*.png", "data",
                    "runs", ".git", ".env", ".venv"):
        assert pattern in IGNORED, pattern


def test_container_does_not_run_as_root_and_downloads_no_code_at_build():
    users = [line.split()[1] for line in INSTRUCTIONS if line.startswith("USER ")]
    assert users and users[-1] not in ("root", "0")
    assert not re.search(r"\b(curl|wget|git clone)\b", "\n".join(INSTRUCTIONS))
    assert "--no-deps" in DOCKERFILE and "requirements-docker.txt" in DOCKERFILE


def test_every_requirement_is_pinned_to_one_version():
    assert len(REQUIREMENTS) > 10
    for line in REQUIREMENTS:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", line), line


def test_headless_opencv_replaces_the_one_that_needs_a_display():
    names = {line.split("==")[0].lower().replace("_", "-") for line in REQUIREMENTS}
    assert "opencv-python-headless" in names
    assert "opencv-python" not in names
    assert {"torch", "torchvision", "ultralytics", "numpy"} <= names


def test_image_and_lock_file_agree_on_the_versions_that_decide_results():
    def versions(lines):
        out = {}
        for line in lines:
            if "==" in line and not line.startswith("#"):
                name, version = line.strip().split("==")
                out[name.lower()] = version.split("+")[0]   # +cu134 is the CUDA build
        return out
    lock = versions((ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines())
    image = versions(REQUIREMENTS)
    for name in ("torch", "torchvision", "ultralytics", "numpy"):
        assert image[name] == lock[name], name
    assert image["opencv-python-headless"] == lock["opencv-python"]
