"""Run one command with a time limit and stop it, with everything it started, if it
does not end in time.

    python scripts/run_limited.py --limit-s 900 -- python infer.py VIDEO --weights W ...

For GPU steps that have no progress file to watch (infer.py on the clip, the blank
memory pass). On this project's GPU a process has stayed alive, doing nothing, after a
CUDA out-of-memory error; a command that is merely waited for would then hold the GPU
for good. Exit code: that of the command, or 124 if it was stopped at the limit.
Only the process started here, and its children, are ever stopped.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import kill_tree  # noqa: E402


def run_limited(cmd, limit_s):
    process = subprocess.Popen(cmd)
    try:
        return process.wait(timeout=limit_s)
    except subprocess.TimeoutExpired:
        kill_tree(process)
        return 124


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit-s", type=float, required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the command")
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("no command given")
    code = run_limited(cmd, args.limit_s)
    if code == 124:
        print("run_limited: stopped after %.0f s without an end" % args.limit_s,
              file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
