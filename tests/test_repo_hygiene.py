"""Fails if a tracked file or a commit looks like data, footage, weights, a secret or a
machine detail.

The repository is public. Datasets, video, images and model weights stay out (DATA.md),
and so do keys, e-mail addresses, IP addresses, time zones and absolute paths of the
machine the work ran on. The same text patterns are applied to commit messages, and commit authors
must use a no-reply address. Only the history present in the checkout is read, so CI
fetches the whole history (fetch-depth: 0 in .github/workflows/ci.yml).

The checks are functions (banned_file, scan_text) so that the tests at the end of this
file can prove that each one fires. The samples there are the reason this file is not
scanned itself.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIS = Path(__file__).resolve()

BANNED_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff",
    ".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v", ".ts",
    ".pt", ".pth", ".onnx", ".engine", ".torchscript", ".safetensors", ".tflite", ".pb",
    ".zip", ".tar", ".gz", ".tgz", ".rar", ".7z", ".cache", ".npy", ".npz",
    ".env", ".pem", ".key",
}
BANNED_DIRS = {"data", "runs", "datasets", "weights", ".venv", "venv", ".ultralytics"}
MAX_BYTES = 5 * 1024 * 1024

# Every quantifier that could backtrack over a long line is bounded: the earlier
# unbounded e-mail pattern took minutes on a one-line file of a few megabytes.
PATTERNS = {
    "Windows absolute path": re.compile(r"\b[A-Za-z]:\\(?![nrt]\b)[\w.-]"),
    "Windows absolute path with forward slashes": re.compile(r"\b[A-Za-z]:/(?!/)[\w.-]"),
    "home folder path": re.compile(r"(/Users/|/home/|\\Users\\)[\w.-]+"),
    "e-mail address": re.compile(
        r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){0,4}\.[A-Za-z]{2,24}"),
    "IPv4 address": re.compile(r"(?<![\w.=])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"),
    "MAC address": re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"),
    "time zone": re.compile(
        r"\b(?:Europe|America|Asia|Africa|Australia|Pacific|Atlantic|Indian)/[A-Z][A-Za-z_]+"
        r"|\b(?:UTC|GMT)\s?[+-]\s?\d{1,2}\b"),
    "session link": re.compile(r"claude\.ai/code/session_\w+"),
    "private key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    "token": re.compile(
        r"\b(?:ghp_|gho_|github_pat_|hf_|sk-|AKIA|xox[baprs]-)[A-Za-z0-9_-]{16,}"),
    # NAME_API_KEY=value, "password": "value", secret: value ... with a value of 6+
    # characters that is not an obvious placeholder or a lookup such as os.environ[...].
    "key or password assignment": re.compile(
        r"(?i)(?<![A-Za-z])[A-Za-z_-]{0,40}"
        r"(?:api[_-]?key|secret|passwd|password|access[_-]?token|auth[_-]?token)"
        r"[A-Za-z_-]{0,40}[\"']?\s{0,3}[:=]\s{0,3}[\"']?"
        r"(?!none\b|null\b|true\b|false\b|os\.|\$\{|<)[A-Za-z0-9_/+.-]{6,}"),
}
# A YOLO label line: class id and four numbers between 0 and 1. Labels belong in data/.
LABEL_LINE = re.compile(r"^\d{1,3}(?: (?:0?\.\d+|[01](?:\.0+)?)){4}\s*$", re.MULTILINE)
# Addresses that identify nobody: the co-author line of the coding assistant and
# GitHub's no-reply addresses.
ALLOWED_EMAIL = re.compile(r"(?i)^(noreply@anthropic\.com|noreply@github\.com|"
                           r"[\w.+-]+@users\.noreply\.github\.com)$")
# The licence text names its publisher's postal and web addresses only.
SKIP_CONTENT = {"LICENSE"}


def banned_file(path, size=0):
    """Reason why a tracked path must not be in the repository, or None."""
    p = Path(path)
    name = p.name.lower()
    if name == ".env" or name.startswith(".env."):
        return "environment file"
    if p.suffix.lower() in BANNED_SUFFIXES:
        return "banned file type"
    if p.parts[0] in BANNED_DIRS:
        return "banned folder"
    if size > MAX_BYTES:
        return "larger than 5 MB"
    return None


def scan_text(text, allow_noreply=False):
    """Names and first matches of the patterns found in `text`."""
    hits = []
    for name, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            if (name == "e-mail address" and allow_noreply
                    and ALLOWED_EMAIL.match(m.group(0))):
                continue
            hits.append((name, m.group(0)))
            break
    return hits


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True).stdout.decode("utf-8")


def tracked():
    return [p for p in git("ls-files", "-z").split("\0") if p]


def commits():
    """(hash, author e-mail, committer e-mail, message) of every commit in the checkout."""
    out = git("log", "--format=%H%x1f%ae%x1f%ce%x1f%B%x1e")
    return [tuple(c.strip("\n").split("\x1f")) for c in out.split("\x1e") if c.strip()]


def test_no_data_footage_or_weights_tracked():
    bad = []
    for p in tracked():
        reason = banned_file(p, (ROOT / p).stat().st_size)
        if reason:
            bad.append("%s (%s)" % (p, reason))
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
        hits += ["%s: %s: %r" % (p, name, found) for name, found in scan_text(text)]
        if p.endswith(".txt") and LABEL_LINE.search(text):
            hits.append(p + ": looks like a YOLO label file")
    assert hits == []


def test_no_secrets_or_machine_details_in_commit_messages():
    hits = []
    for sha, author, committer, message in commits():
        for name, found in scan_text(message, allow_noreply=True):
            hits.append("%s: %s: %r" % (sha[:7], name, found))
    assert hits == []


def test_commit_authors_use_a_noreply_address():
    bad = ["%s: %s" % (sha[:7], mail) for sha, author, committer, _ in commits()
           for mail in (author, committer) if not ALLOWED_EMAIL.match(mail)]
    assert bad == []


# --- proof that the checks fire -------------------------------------------------------

def test_banned_file_catches_each_kind():
    for path in (".env", "sub/.env", ".env.local", "configs/.ENV", "keys/id.pem",
                 "frame_0001.jpg", "docs/shot.PNG", "clip.mp4", "best.pt", "model.onnx",
                 "h250.zip", "labels.cache", "data/raw/a.txt", "runs/r1/args.yaml",
                 "weights/readme.md", "datasets/x.yaml"):
        assert banned_file(path) is not None, path
    assert banned_file("results.csv", MAX_BYTES + 1) == "larger than 5 MB"
    for path in ("README.md", "infer.py", "configs/h250.yaml", "data_manifest/manifest.csv",
                 "docs/agent-log/T1-audit-1.md", "environment.md"):
        assert banned_file(path) is None, path


def test_scan_text_catches_each_kind():
    samples = {
        "Windows absolute path": "weights at X:\\somewhere\\best.pt",
        "Windows absolute path with forward slashes": "weights at X:/somewhere/best.pt",
        "home folder path": "saved to /home/someone/runs",
        "e-mail address": "write to some.one@example.org today",
        "IPv4 address": "server at 192.168.1.20 port 8000",
        "MAC address": "adapter 00:1A:2B:3C:4D:5E",
        "time zone": "times are in Europe/Lisbon",
        "session link": "see https://claude.ai/code/session_" + "0" * 8,
        "private key": "-----BEGIN OPENSSH PRIVATE KEY-----",
        "token": "hf_" + "a1B2" * 6,
        "key or password assignment": "ROBOFLOW_API_KEY=q9w8e7r6t5",
    }
    assert set(samples) == set(PATTERNS)
    for name, text in samples.items():
        assert name in [n for n, _ in scan_text(text)], name
    for text in ('api_key: "abcdef123456"', "password = hunter2222", "API-KEY=abc123xyz",
                 "client_secret:'s3cr3tvalue'", '"access_token": "abc.def.ghi"'):
        assert "key or password assignment" in [n for n, _ in scan_text(text)], text


def test_scan_text_leaves_ordinary_text_alone():
    for text in (
        "https://zenodo.org/records/7808511 and https://github.com/ultralytics/assets",
        "train: ../data/raw/soccernet_v3_h250/YOLO/train/images",
        "torch==2.16.0 ultralytics==8.4.265",
        "at 21:34 the ratio was 16:9, see section 4.11",
        "api_key = os.environ['API_KEY']", "password: null", "api_key=<your key>",
        "No keys, passwords or tokens are stored here.",
        "names:\n  0: ball\n  1: player",
        "a line break is written as \\n in c:\\n",
    ):
        assert scan_text(text) == [], text


def test_noreply_addresses_are_allowed_in_commit_messages_only():
    trailer = "Co-Authored-By: An Assistant <noreply@anthropic.com>"
    login = "12345+somebody@users.noreply.github.com"
    assert scan_text(trailer, allow_noreply=True) == []
    assert scan_text(login, allow_noreply=True) == []
    assert scan_text(trailer) != []
    assert scan_text("Signed-off-by: A <a.person@example.org>", allow_noreply=True) != []
    assert not ALLOWED_EMAIL.match("a.person@example.org")


def test_label_lines_are_recognised():
    assert LABEL_LINE.search("0 0.512 0.431 0.011 0.019\n1 0.2 0.3 0.05 0.1\n")
    assert not LABEL_LINE.search("train images 14368  distinct matches 290\n")
    assert not LABEL_LINE.search("0 1920 1080 12 14\n")


def test_patterns_stay_fast_on_one_very_long_line():
    import time
    text = "a.b-c+d" * 900_000            # about 6 MB without a line break
    start = time.perf_counter()
    scan_text(text)
    assert time.perf_counter() - start < 20
