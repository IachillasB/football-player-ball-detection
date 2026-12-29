"""Checks on the Docker files that need no Docker: nothing licensed can get into the
image, every package is pinned, and the container does not run as root."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
IGNORED = [line.strip() for line in
           (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
           if line.strip() and not line.lstrip().startswith("#")]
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


def test_ignore_file_is_an_allow_list_of_exactly_the_copied_files():
    # "*" first excludes every path in every folder; only "!path" lines may follow, and
    # they must be the files the Dockerfile copies. A pattern list ("*.pt", "*.mp4")
    # would match in the top folder only and let weights/best.pt into the context.
    assert IGNORED[0] == "*"
    allowed = [line[1:] for line in IGNORED[1:]]
    assert all(line.startswith("!") for line in IGNORED[1:])
    assert all(not set("*?[") & set(path) for path in allowed)
    assert sorted(allowed) == sorted(copied_paths())


def context_paths(tmp_path):
    """Files that really reach the Docker build context of a copy of the tracked files
    plus planted weights, video, images and key files. Needs a running Docker."""
    work = tmp_path / "checkout"
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    for name in tracked:
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, work / name)
    for name in PLANTED:
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(b"x")
    probe = tmp_path / "probe.Dockerfile"
    probe.write_text("FROM scratch\nCOPY . /ctx\n", encoding="utf-8")
    out = tmp_path / "exported"
    subprocess.run(["docker", "buildx", "build", "-q", "-f", str(probe), "-o", str(out),
                    str(work)], check=True, capture_output=True, timeout=300)
    return sorted(p.relative_to(out / "ctx").as_posix()
                  for p in (out / "ctx").rglob("*") if p.is_file())


PLANTED = ["top.pt", "top.mp4", "weights/best.pt", "video/clip.mp4", "frames/a.jpg",
           "out/run/annotated.mp4", "data/raw/x/y.png", "runs/r1/weights/last.pt",
           "cert.pem", "id_rsa", "keys/server.key", ".env", "configs/.env.local",
           "configs/extra.onnx", "scripts/model.engine", ".git/config"]


def docker_runs():
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True,
                              timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not docker_runs(), reason="needs a running Docker daemon")
def test_build_context_holds_only_the_copied_files(tmp_path):
    # Behaviour, not strings: what Docker itself sends to a build.
    assert context_paths(tmp_path) == sorted(copied_paths())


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
