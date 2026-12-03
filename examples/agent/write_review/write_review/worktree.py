"""The writer's working tree: a copy of the repository with one baseline commit."""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess

# Never copied from the source repository
IGNORED = (
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
)
# Never part of the change under review, whatever the repository's own .gitignore says
EXCLUDED = "__pycache__/\n*.pyc\n.pytest_cache/\n.mypy_cache/\n.ruff_cache/\n"
AUTHOR = ("-c", "user.name=write-review", "-c", "user.email=write-review@localhost")


def git(repo, *args, env=None):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        input=None,
        check=False,
    )


def prepare(repo, dest):
    """Copy `repo` to `dest` and make it a git repository with one baseline commit, so
    that `git diff HEAD` is the writer's change and the original is never touched."""
    shutil.copytree(repo, dest, ignore=shutil.ignore_patterns(*IGNORED))
    if git(dest, "init", "-q", "-b", "main").returncode != 0:
        raise RuntimeError(f"git init failed in {dest}")
    git(dest, "add", "-A")
    committed = git(
        dest,
        *AUTHOR,
        "commit",
        "-q",
        "--allow-empty",
        "--no-gpg-sign",
        "-m",
        "baseline",
    )
    if committed.returncode != 0:
        raise RuntimeError(f"the baseline commit failed: {committed.stderr.strip()}")
    exclude = dest / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    exclude.write_text(EXCLUDED, encoding="utf-8")
    return dest


def export_diff(worktree):
    """`git diff HEAD` of the working tree, new files included, read through a temporary
    index so the repository's own index and files are not touched. None on error."""
    index = pathlib.Path(worktree) / ".git" / "write-review-index"
    env = dict(os.environ, GIT_INDEX_FILE=str(index))
    try:
        if git(worktree, "read-tree", "HEAD", env=env).returncode != 0:
            return None
        git(worktree, "add", "-A", env=env)
        out = git(worktree, "diff", "--cached", "--binary", "HEAD", env=env)
        return out.stdout if out.returncode == 0 else None
    finally:
        index.unlink(missing_ok=True)
