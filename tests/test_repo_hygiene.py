"""Fails if a tracked file looks like data, footage, weights, a secret or a machine detail.

The repository is public. Datasets, video, images and model weights stay out (DATA.md),
and so do keys, e-mail addresses, IP addresses and absolute paths of the machine the
work ran on.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIS = Path(__file__).resolve()

BANNED_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".mp4", ".avi", ".mkv", ".mov", ".webm",
    ".pt", ".pth", ".onnx", ".engine", ".torchscript", ".safetensors",
    ".zip", ".tar", ".gz", ".7z", ".cache", ".env", ".pem", ".key",
}
BANNED_DIRS = {"data", "runs", ".venv", "venv", ".ultralytics"}
MAX_BYTES = 5 * 1024 * 1024

PATTERNS = {
    "Windows absolute path": re.compile(r"\b[A-Za-z]:\\(?![nrt]\b)[\w.-]"),
    "home folder path": re.compile(r"(/Users/|/home/|\\Users\\)[\w.-]+"),
    "e-mail address": re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"),
    "IPv4 address": re.compile(r"(?<![\w.=])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"),
    "MAC address": re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"),
    "private key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    "token": re.compile(
        r"\b(?:ghp_|gho_|github_pat_|hf_|sk-|AKIA|xox[baprs]-)[A-Za-z0-9_-]{16,}"),
}
# The licence text names its publisher's postal and web addresses only.
SKIP_CONTENT = {"LICENSE"}


def tracked():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                         capture_output=True).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p]


def test_no_data_footage_or_weights_tracked():
    bad = []
    for p in tracked():
        path = Path(p)
        if path.suffix.lower() in BANNED_SUFFIXES or path.parts[0] in BANNED_DIRS:
            bad.append(p)
        elif (ROOT / path).stat().st_size > MAX_BYTES:
            bad.append(p + " (larger than 5 MB)")
    assert bad == []


def test_no_secrets_or_machine_details_in_tracked_text():
    hits = []
    for p in tracked():
        full = (ROOT / p).resolve()
        if p in SKIP_CONTENT or full == THIS:
            continue
        try:
            text = full.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            hits.append(p + ": not UTF-8 text")
            continue
        for name, pattern in PATTERNS.items():
            m = pattern.search(text)
            if m:
                hits.append("%s: %s: %r" % (p, name, m.group(0)))
    assert hits == []
