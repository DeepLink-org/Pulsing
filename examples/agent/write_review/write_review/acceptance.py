"""The acceptance check: the task's own tests, run by code on the writer's working tree.

It is the arbiter, not a report. The command runs in the working tree, its exit code is
the verdict, and the output hash is what the ledger records. The tests live outside the
repository the writer changes, so the writer never sees them.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import pathlib
import re
import shlex
import sys
import time

TAIL = 1500  # characters of output kept in the result and in a send-back


async def run(task_dir, worktree, cfg, timeout=None):
    """Run the task's acceptance tests, or `acceptance_command`, on a working tree.

    None when the task has neither. The result is a claim about the working tree, not
    about the model's description of it: the caller records its exit code and the hash
    of its output.
    """
    root = pathlib.Path(worktree)
    command = (cfg.get("acceptance_command") or "").strip()
    tests = pathlib.Path(task_dir) / "acceptance" if task_dir is not None else None
    if command:
        argv = shlex.split(command)
        if not argv:
            return None
    elif tests is not None and tests.is_dir():
        argv = [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            os.devnull,  # never a pytest configuration from a directory above the task
            str(tests),
            "-q",
            "-p",
            "no:cacheprovider",
        ]
    else:
        return None
    # The working tree is what gets imported; whatever is already on the path stays there.
    pythonpath = os.pathsep.join(
        p for p in (str(root), os.environ.get("PYTHONPATH")) if p
    )
    env = dict(os.environ, PYTHONPATH=pythonpath, PYTHONDONTWRITEBYTECODE="1")
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(root),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    timed_out = False
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        timed_out = True
        proc.kill()
        out, _ = await proc.communicate()
    text = out.decode("utf-8", errors="replace")

    def count(word):
        found = re.search(rf"(\d+) {word}\b", text)
        return int(found.group(1)) if found else 0

    return {
        "command": " ".join(argv),
        "passed": count("passed"),
        "failed": count("failed"),
        "errors": count("errors?"),
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "seconds": round(time.monotonic() - t0, 1),
        "output_sha": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "output_tail": text[-TAIL:],
    }
