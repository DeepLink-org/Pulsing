"""Command line of the write-review team: ``python -m write_review run --help``."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import re
import sys
import time

import pulsing as pul

from . import config, director, dry_run, run_state
from .ledger import Ledger
from .mail import TeamMail
from .sessions import CodexSessions, ScriptedSessions
from .worktree import export_diff, prepare

EXAMPLE = pathlib.Path(__file__).resolve().parent.parent  # examples/agent/write_review
TASK = EXAMPLE / "tasks" / "interval_merge"  # the bundled task


async def acceptance(task_dir, worktree):
    """Run the task's acceptance tests on a working tree. The tests live outside the
    repository the writer changes, so the writer never sees them. None when the task has
    none."""
    tests = pathlib.Path(task_dir) / "acceptance"
    if not tests.is_dir():
        return None
    # The working tree is what gets imported; whatever is already on the path stays there.
    pythonpath = os.pathsep.join(
        p for p in (str(worktree), os.environ.get("PYTHONPATH")) if p
    )
    env = dict(os.environ, PYTHONPATH=pythonpath, PYTHONDONTWRITEBYTECODE="1")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "pytest",
        "-c",
        os.devnull,  # never a pytest configuration from a directory above the task
        str(tests),
        "-q",
        "-p",
        "no:cacheprovider",
        cwd=str(worktree),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    out, _ = await asyncio.wait_for(proc.communicate(), 900)
    text = out.decode("utf-8", errors="replace")

    def count(word):
        found = re.search(rf"(\d+) {word}\b", text)
        return int(found.group(1)) if found else 0

    return {
        "passed": count("passed"),
        "failed": count("failed"),
        "errors": count("errors?"),
        "exit_code": proc.returncode,
        "output_tail": text[-1500:],
    }


def task_paths(args):
    """(task directory, repository, task statement). The task directory is the place of
    the bundled task's layout: TASK.md, repo/ and, optionally, acceptance/."""
    task_dir = pathlib.Path(args.task or TASK).resolve()
    repo = pathlib.Path(args.repo).resolve() if args.repo else task_dir / "repo"
    task_file = (
        pathlib.Path(args.task_file).resolve()
        if args.task_file
        else task_dir / "TASK.md"
    )
    return task_dir, repo, task_file


def ledger_events(run_dir):
    path = pathlib.Path(run_dir) / "logs" / "events-director.jsonl"
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def resume_facts(run_dir):
    """(task statement, task directory) of the run in this directory, from its ledger:
    the task text and the task layout are what a resumed run cannot guess."""
    events = ledger_events(run_dir)
    task = next((e.get("body") for e in events if e.get("ev") == "user_input"), None)
    task_dir = next(
        (e.get("task_dir") for e in events if e.get("ev") == "config"), None
    )
    if not task:
        raise ValueError(f"no task statement in {run_dir}/logs/events-director.jsonl")
    return task, (pathlib.Path(task_dir) if task_dir else None)


async def run(args):
    cfg = config.load(args.config, model=args.model, addr=args.addr)
    items = config.items_of(cfg)
    resume = None
    resume_dir = getattr(args, "resume", None)
    if resume_dir:
        run_dir = pathlib.Path(resume_dir).resolve()
        try:
            resume = run_state.read(run_dir / "state.json")
        except run_state.StateError as error:
            sys.exit(f"cannot resume: {error}")
        if not resume:
            sys.exit(f"cannot resume: {run_dir}/state.json is missing")
        worktree = run_dir / "worktree"
        if not worktree.is_dir():
            sys.exit(f"cannot resume: {worktree} is missing")
        try:
            task, saved_task_dir = resume_facts(run_dir)
        except (OSError, ValueError) as error:
            sys.exit(f"cannot resume: {error}")
        task_dir = saved_task_dir or task_paths(args)[0]
        ledger = Ledger(run_dir)
        mode = resume.get("mode", "codex")
    else:
        task_dir, repo, task_file = task_paths(args)
        task = task_file.read_text(encoding="utf-8")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = pathlib.Path(args.out).resolve() / f"{stamp}-{repo.name}"
        while run_dir.exists():
            stamp += "b"
            run_dir = run_dir.with_name(f"{stamp}-{repo.name}")
        worktree = run_dir / "worktree"
        prepare(repo, worktree)
        ledger = Ledger(run_dir)
        ledger.emit(
            "config",
            team={k: v for k, v in cfg.items() if not k.startswith("_")},
            items=items,
            repo=str(repo),
            task_dir=str(task_dir),
            model=(cfg["model"] or "whatever Codex is configured with"),
        )
        ledger.emit("user_input", to="director", chars=len(task), body=task)
        mode = "dry" if args.dry_run else "codex"

    await pul.init(addr=cfg["addr"])
    try:
        mail = await TeamMail.start(run_dir)
        if resume_dir and not mail.durable:
            sys.exit(
                "cannot resume: this pulsing build has no durable mailboxes "
                "(mailbox_state_dir)"
            )
        if mode == "dry":
            sessions = ScriptedSessions(worktree, dry_run.script)
        else:
            sessions = CodexSessions(cfg, mail.seed, run_dir, worktree)
        res = await director.run_team(
            mail,
            sessions,
            cfg,
            task,
            worktree,
            ledger,
            items,
            resume=resume,
            state_path=run_dir / "state.json",
            mode=mode,
        )
    finally:
        await pul.shutdown()

    diff = export_diff(worktree)  # the change the team leaves in the working tree
    if diff:
        (run_dir / "patch.diff").write_text(diff, encoding="utf-8")
    if args.check:
        res["acceptance"] = await acceptance(task_dir, worktree)
    (run_dir / "result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    res["run_dir"] = str(run_dir)
    return res


def report(res):
    lines = [
        f"verdict: {res['verdict']}  rounds: {res['rounds']}  changes reviewed: {res['patches']}"
        f"  reminders: {res['reminders']}  wall: {res['wall_s']} s",
    ]
    for entry in res["round_log"]:
        verdicts = entry.get("verdicts", {})
        needs_fix = sum(1 for v in verdicts.values() if v == "NEEDS_FIX")
        clean = sum(1 for v in verdicts.values() if v == "CLEAN")
        lines.append(
            f"  round {entry['round']}: writer {entry.get('writer')}"
            + (f", {clean} clean / {needs_fix} needs fix" if verdicts else "")
            + (
                f", no reply from {', '.join(entry['no_reply'])}"
                if entry.get("no_reply")
                else ""
            )
        )
    if res.get("error"):
        lines.append(f"  error: {res['error']}")
    if "acceptance" in res:
        a = res["acceptance"]
        lines.append(
            f"  acceptance tests: {a['passed']} passed, {a['failed']} failed, {a['errors']} errors"
        )
    lines.append(f"run directory: {res['run_dir']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="write_review",
        description="A write-review team of coding agents on Pulsing mailboxes, driven by code.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="run one team on a task")
    run_p.add_argument(
        "--task", help="a directory with TASK.md and repo/ (default: the bundled task)"
    )
    run_p.add_argument(
        "--repo", help="the repository the writer changes (default: <task>/repo)"
    )
    run_p.add_argument(
        "--task-file", help="the task statement (default: <task>/TASK.md)"
    )
    run_p.add_argument("--config", help="a team.toml")
    run_p.add_argument(
        "--out", default="runs", help="where run directories go (default: runs)"
    )
    run_p.add_argument("--model", help="override the model named in team.toml")
    run_p.add_argument("--addr", help="override where the director's node listens")
    run_p.add_argument(
        "--check",
        action="store_true",
        help="after the run, run the task's acceptance tests",
    )
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="no model and no Codex: the workers follow a script (the bundled task only)",
    )
    run_p.add_argument(
        "--resume",
        metavar="RUN_DIR",
        help="continue the run in RUN_DIR after a crash (needs durable mailboxes)",
    )
    check_p = sub.add_parser(
        "check", help="run a task's acceptance tests on a working tree"
    )
    check_p.add_argument(
        "--task", help="the task directory (default: the bundled task)"
    )
    check_p.add_argument("--worktree", required=True, help="the working tree to test")
    args = parser.parse_args(argv)

    if args.command == "run":
        if args.dry_run and task_paths(args)[0] != TASK.resolve():
            parser.error("--dry-run only knows the bundled task")
        res = asyncio.run(run(args))
        print(report(res))
        return 0 if res["verdict"] not in ("team_failed",) else 1
    res = asyncio.run(
        acceptance(task_paths(args)[0], pathlib.Path(args.worktree).resolve())
    )
    if res is None:
        print("this task has no acceptance tests")
        return 0
    print(f"{res['passed']} passed, {res['failed']} failed, {res['errors']} errors")
    return res["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
