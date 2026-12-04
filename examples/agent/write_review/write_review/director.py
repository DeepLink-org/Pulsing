"""The director: code that drives the write-review team. The model only writes content.

Every "when" is decided here: when the change exists, when a review round is complete,
when to send the change back, when to stop. Each wait is a bounded wait on something that
happens (a reply in a mailbox, the end of a session, a timeout), so nothing polls a model
and nothing can deadlock. The model speaks in exactly one place: as the workers, it
writes the change and the reviews.

A run is resumable. The director writes a small checkpoint at every phase change, and
every letter is sent with a deterministic idempotency key: a resumed run either finds its
letters already delivered (and carries on) or sends them again without creating a second
copy. A letter a dead worker had claimed cannot be claimed again until its lease runs out,
so the resumed run sends the next attempt of that letter and leaves the old one in the
mailbox's records, named in the ledger, instead of pretending it never happened.

Three things are gates rather than suggestions: a plan has to exist before the writer
starts (when the team asks for it), the whole run has a wall-clock and letter budget, and
the final verdict is the acceptance command's exit code, not a reviewer's opinion.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import pathlib
import time
import uuid

from . import prompts, run_state
from .budget import Budget, BudgetExhausted
from .checklist import review_name
from .mail import DONE, PLANNER, WRITER
from .worktree import export_diff


class WorkerFailed(RuntimeError):
    """A worker could not be started."""


def letter_key(thread_id, role, subject, after=""):
    """The idempotency key of one letter. Same run, role, subject and predecessor always
    give the same key, so a re-send after a crash returns the letter that already exists
    instead of adding a second one."""
    raw = f"{thread_id}|{role}|{subject}|{after}".encode()
    return hashlib.sha256(raw).hexdigest()[:40]


def _write_plan(root, text):
    """Write the plan the gate accepted. The file, not the reply, is the artifact: its
    hash goes into the checkpoint and the ledger."""
    path = pathlib.Path(root) / "plan.md"
    temporary = path.with_suffix(".md.tmp")
    with temporary.open("w", encoding="utf-8") as sink:
        sink.write(text)
        sink.flush()
        os.fsync(sink.fileno())
    os.replace(temporary, path)
    return path, hashlib.sha256(text.encode()).hexdigest()[:16]


def _plan_text(root, plan):
    """The plan on disk, checked against the hash the checkpoint accepted."""
    path = pathlib.Path(root) / plan.get("path", "plan.md")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise WorkerFailed(f"the plan artifact is gone: {error}") from error
    if hashlib.sha256(text.encode()).hexdigest()[:16] != plan.get("sha"):
        raise WorkerFailed("the plan artifact changed since the gate accepted it")
    return text


def _budget_spent(budget):
    remaining = budget.remaining()
    return remaining is not None and remaining <= 0


async def observe(
    mail, session, letter_id, thread_id, timeout, cfg, ledger, reply_to=None
):
    """Watch one session until it has done its part: replied to the director.

    Returns "replied", "empty" (the session ended without a reply) or "timeout" (stopped
    by the director). The exit code is recorded, not judged: Codex exits with 1 after a
    finished turn that also reported a warning, so it cannot tell a session that crashed
    from one that worked and never wrote back. Both get the same next step.

    A reply is not the end of the letter: the worker is told to finish it too, and that
    is one more model turn. So after a reply the session goes on until it has finished
    the letter or has ended, and at most `settle_secs`; a reply in that time replaces the
    first. Then the session is stopped, because a worker may keep talking after its work
    is done. Replies are matched to the letter they answer, so a resumed run sees the
    ones delivered before it started."""
    t0 = time.monotonic()
    seen, replied_at = set(), None
    while True:
        for letter in await mail.replies(session.role, thread_id, since=0.0):
            if letter["id"] in seen:
                continue
            if reply_to is not None and letter.get("in_reply_to") != reply_to:
                continue
            seen.add(letter["id"])
            if ledger:
                ledger.inbound(session.role, letter["body"])
            if replied_at is None:
                replied_at = time.monotonic()
        if replied_at is not None:
            state = await mail.state(session.role, letter_id)
            if state in DONE or time.monotonic() - replied_at >= cfg["settle_secs"]:
                await session.stop()
                session.letter_state = state
                return "replied"
        if not session.running:
            await session.stop()
            if seen:
                session.letter_state = await mail.state(session.role, letter_id)
                return "replied"
            return "empty"
        if time.monotonic() - t0 >= timeout:
            await session.stop()
            return "timeout"
        await asyncio.sleep(cfg["poll_secs"])


async def _start(sessions, role, prompt, read_only, tag):
    try:
        return await sessions.start(role, prompt, read_only=read_only, tag=tag)
    except OSError as e:
        raise WorkerFailed(f"{role} could not be started: {e}") from e


async def _ensure_letter(mail, role, subject, body, thread_id, previous):
    """The letter this phase needs, as (id, state). `previous` is the id from the
    checkpoint, if any.

    A letter that is done or still waiting for a worker is reused. A letter a dead worker
    had claimed (processing) cannot be claimed again until its lease runs out, so the next
    attempt is sent as a new letter — keyed by the one it replaces, so that repeating the
    resume does not grow a chain."""
    if previous:
        try:
            state = await mail.state(role, previous)
        except ValueError:  # the mailbox no longer has it
            state = None
        if state in ("unread", "read") or state in DONE:
            return previous, state
        key = letter_key(thread_id, role, subject, after=previous)
    else:
        key = letter_key(thread_id, role, subject)
    letter = await mail.send(role, subject, body, thread_id, key=key)
    if letter["state"] == "processing":
        # the key names a letter a dead worker had claimed: send its successor
        key = letter_key(thread_id, role, subject, after=letter["id"])
        letter = await mail.send(role, subject, body, thread_id, key=key)
    return letter["id"], letter["state"]


async def wait_patch(
    mail, sessions, cfg, worktree, first, thread_id, res, ledger, tag, budget
):
    """The change of this round, or None (cap reached, or the writer kept ending
    sessions without a change past max_reminders).

    The writer's reply is only the signal "this round is done". The change that is
    reviewed is `git diff HEAD` of the working tree, exported by code: a model may
    describe a diff it never applied, and a reviewer cannot tell fiction from a real
    change. A reply without a change gets one reminder, like a session that ends
    without a reply."""
    t_round = time.monotonic()
    subject, body = first
    n = 0
    previous = None
    while True:
        remaining = budget.timeout(
            cfg["writer_timeout_secs"] - (time.monotonic() - t_round)
        )
        if remaining <= 0:
            res["writer_state"] = "timeout"
            return None
        n += 1
        letter_id, state = await _ensure_letter(
            mail, WRITER, subject, body, thread_id, previous
        )
        if state in DONE:
            # The writer already answered this letter (before the crash, or earlier):
            # the worktree carries whatever it changed.
            diff = export_diff(worktree)
            if diff and diff.strip():
                res["writer_state"] = "patch"
                return diff
            res["writer_state"] = "no_change"
            subject, body = "reminder", prompts.REMINDER_NO_CHANGE
        else:
            session = await _start(
                sessions, WRITER, prompts.WRITER, False, f"{tag}-writer-{n}"
            )
            outcome = await observe(
                mail,
                session,
                letter_id,
                thread_id,
                remaining,
                cfg,
                ledger,
                reply_to=letter_id,
            )
            session.outcome = outcome
            res["sessions"].append(session.record())
            if outcome == "timeout" and _budget_spent(budget):
                raise BudgetExhausted("wall-clock budget is spent")
            if outcome == "replied":
                diff = export_diff(worktree)
                if diff and diff.strip():
                    res["writer_state"] = "patch"
                    return diff
                res["writer_state"] = "no_change"
                subject, body = "reminder", prompts.REMINDER_NO_CHANGE
            elif outcome == "empty":
                res["writer_state"] = "empty_session"
                subject, body = "reminder", prompts.REMINDER_EMPTY
            else:
                res["writer_state"] = outcome  # timeout
                return None
        if res["reminders"] >= cfg["max_reminders"]:
            return None
        res["reminders"] += 1
        ledger.op("reminder", to=WRITER, reason=res["writer_state"])
        # The reminder replaces the letter this loop waits on; its number keeps the
        # idempotency keys of successive reminders apart.
        subject = f"reminder {n}"
        previous = None


async def review_round(
    mail,
    sessions,
    cfg,
    task,
    diff,
    round_no,
    thread_id,
    items,
    res,
    ledger,
    log,
    previous=None,
    budget=None,
):
    """One review round. The change goes to every reviewer by code, then one fresh
    session is started per reviewer; the round is over when every session has replied,
    ended or timed out. Returns the replies and the round's entry for the round log."""
    t_round = time.monotonic()
    roles = [review_name(item) for item in items]
    body = prompts.review_letter(diff, round_no)
    subject = f"review (round {round_no})"
    previous = previous or {}
    letters = {}
    for role in roles:  # the same letter, by code, to every reviewer
        letters[role] = None
        letters[role], _ = await _ensure_letter(
            mail, role, subject, body, thread_id, previous.get(role)
        )
    ledger.op(
        "fanout",
        to=roles,
        round=round_no,
        sha=hashlib.sha256(diff.encode()).hexdigest()[:16],
        bytes=len(diff),
        letters=letters,
    )
    live = []
    for role, item in zip(roles, items):
        if await mail.state(role, letters[role]) not in DONE:
            live.append((role, item))
    if budget is not None:
        budget.check()
        review_timeout = budget.timeout(cfg["reviewer_timeout_secs"])
    else:
        review_timeout = cfg["reviewer_timeout_secs"]
    started = await asyncio.gather(
        *(
            _start(
                sessions,
                role,
                prompts.REVIEWER.format(check=item["focus"], task=task),
                True,
                f"r{round_no}-{role}",
            )
            for role, item in live
        ),
        return_exceptions=True,
    )
    running = {}
    for (role, _item), session in zip(live, started):
        if isinstance(session, BaseException):
            log(f"{role} could not be started: {session!r}"[:200])
            res["sessions"].append(
                {"role": role, "outcome": "start_failed", "error": repr(session)[:200]}
            )
        else:
            running[role] = session
    outcomes = zip(
        running,
        await asyncio.gather(
            *(
                observe(
                    mail,
                    session,
                    letters[role],
                    thread_id,
                    review_timeout,
                    cfg,
                    ledger,
                    reply_to=letters[role],
                )
                for role, session in running.items()
            )
        ),
    )
    for role, outcome in outcomes:
        running[role].outcome = outcome
        res["sessions"].append(running[role].record())
    if budget is not None and _budget_spent(budget):
        raise BudgetExhausted("wall-clock budget is spent")
    replies = {}
    for role in roles:
        found = await mail.replies_to(role, letters[role], thread_id)
        replies[role] = found[-1]["body"] if found else None
    verdicts = {
        role: prompts.classify(body)
        for role, body in replies.items()
        if isinstance(body, str)
    }
    missing = [role for role, body in replies.items() if not isinstance(body, str)]
    res["stragglers"] += missing
    return replies, {
        "verdicts": verdicts,
        "no_reply": missing,
        "review_s": round(time.monotonic() - t_round, 1),
        "patch_sha": hashlib.sha256(diff.encode()).hexdigest()[:16],
        "letters": letters,
    }


def _diff_for(worktree, patch_sha):
    """The diff of the round being reviewed. On a resume the worktree still carries it,
    and the checkpoint's hash says which one it must be."""
    diff = export_diff(worktree)
    if not diff or not diff.strip():
        raise WorkerFailed("the reviewed change disappeared from the working tree")
    if patch_sha and hashlib.sha256(diff.encode()).hexdigest()[:16] != patch_sha:
        raise WorkerFailed("the working tree changed since the round was sent")
    return diff


async def run_team(
    mail,
    sessions,
    cfg,
    task,
    worktree,
    ledger,
    items,
    log=print,
    resume=None,
    state_path=None,
    mode="codex",
    run_dir=None,
    task_dir=None,
    acceptance_runner=None,
):
    """Drive one write-review run, from the start or from a checkpoint. Every session is
    stopped before returning, whatever happens.

    `acceptance_runner` is the async callable that runs the acceptance command; without
    it (as in most unit tests) the acceptance gate is skipped. `run_dir` is where plan.md
    goes; when it is not given, the parent of `state_path` is used."""
    t0 = time.monotonic()
    state = resume or {}
    root = (
        pathlib.Path(run_dir)
        if run_dir is not None
        else (pathlib.Path(state_path).parent if state_path else None)
    )
    if cfg.get("plan_required") and root is None:
        raise ValueError("plan_required needs a run directory (run_dir or state_path)")
    budget = Budget(
        cfg.get("run_budget_secs", 0),
        cfg.get("max_letters", 0),
        started=t0,
    )
    thread_id = state.get("thread_id") or uuid.uuid4().hex
    phase = state.get("phase", "team")
    round_no = state.get("round_no", 1)
    letter = state.get("letter")  # [subject, body] the writer is expected to answer
    patch_sha = state.get("patch_sha")
    res = state.get("res") or {
        "verdict": None,
        "rounds": 0,
        "round_log": [],
        "patches": 0,
        "first_patch_s": None,
        "reminders": 0,
        "stragglers": [],
        "items": items,
        "sessions": [],
    }
    res.setdefault("plan", None)
    res.setdefault("acceptance", None)
    res.setdefault("budget", None)
    # Letters already sent before a crash still count against the letter budget. The
    # wall clock starts again: the downtime of a killed process is not work.
    budget.letters = int((res.get("budget") or {}).get("letters", 0))
    mail.ledger = ledger  # the letters of this run go into its ledger
    mail.budget = budget  # every send is counted against the run's budget

    def save():
        if state_path:
            run_state.write(
                state_path,
                {
                    "version": 1,
                    "thread_id": thread_id,
                    "round_no": round_no,
                    "phase": phase,
                    "letter": letter,
                    "patch_sha": patch_sha,
                    "mode": mode,
                    "res": res,
                },
            )

    reviewers = [review_name(item) for item in items]
    try:
        # The directory's role registry is volatile: a resumed run must register the
        # roles again, which is also what makes the directory spawn the mailboxes and
        # let them recover from their journals.
        await mail.create_roles(items, plan=cfg.get("plan_required", False))
        if phase == "team":
            workers = [WRITER, *reviewers]
            if cfg.get("plan_required"):
                workers.append(PLANNER)
            ledger.op("team", workers=workers, items=items)
            if cfg.get("plan_required"):
                letter = ["plan", prompts.plan_letter(task)]
                phase = "plan"
            else:
                letter = ["task", task]
                phase = "writer"
            save()
        while True:
            if phase == "plan":
                plan = res.get("plan")
                if plan:
                    letter = [
                        "task",
                        prompts.writer_letter(task, _plan_text(root, plan)),
                    ]
                    phase = "writer"
                    save()
                else:
                    t_plan = time.monotonic()
                    subject, body = letter
                    letter_id, state_ = await _ensure_letter(
                        mail, PLANNER, subject, body, thread_id, None
                    )
                    if state_ not in DONE:
                        session = await _start(
                            sessions, PLANNER, prompts.PLANNER, True, "plan"
                        )
                        outcome = await observe(
                            mail,
                            session,
                            letter_id,
                            thread_id,
                            budget.timeout(cfg["writer_timeout_secs"]),
                            cfg,
                            ledger,
                            reply_to=letter_id,
                        )
                        session.outcome = outcome
                        res["sessions"].append(session.record())
                        if outcome == "timeout" and _budget_spent(budget):
                            raise BudgetExhausted("wall-clock budget is spent")
                    found = await mail.replies_to(PLANNER, letter_id, thread_id)
                    reply = found[-1]["body"] if found else ""
                    text = (reply or "").strip()
                    if len(text) < cfg["plan_min_chars"]:
                        res["verdict"] = "plan_missing"
                        res["error"] = (
                            f"the planner returned {len(text)} characters; "
                            f"the gate needs {cfg['plan_min_chars']}"
                        )
                        ledger.op("plan_missing", role=PLANNER, chars=len(text))
                        phase = "done"
                        save()
                        break
                    artifact = text + "\n"
                    _path, plan_sha = _write_plan(root, artifact)
                    res["plan"] = {
                        "sha": plan_sha,
                        "chars": len(text),
                        "path": "plan.md",
                    }
                    ledger.op(
                        "plan",
                        role=PLANNER,
                        sha=plan_sha,
                        chars=len(text),
                        seconds=round(time.monotonic() - t_plan, 1),
                    )
                    letter = ["task", prompts.writer_letter(task, text)]
                    phase = "writer"
                    save()
            if phase == "writer":
                res["rounds"] = round_no
                if len(res["round_log"]) < round_no:
                    entry = {"round": round_no}
                    res["round_log"].append(entry)
                else:
                    entry = res["round_log"][round_no - 1]
                t_w = time.monotonic()
                diff = await wait_patch(
                    mail,
                    sessions,
                    cfg,
                    worktree,
                    letter,
                    thread_id,
                    res,
                    ledger,
                    f"r{round_no}",
                    budget,
                )
                entry["writer"] = res.get("writer_state")
                if diff is None:
                    res["verdict"] = "no_patch"
                    phase = "done"
                    save()
                    break
                entry["writer_s"] = round(time.monotonic() - t_w, 1)
                res["patches"] = max(res["patches"], round_no)
                if res["first_patch_s"] is None:
                    res["first_patch_s"] = round(time.monotonic() - t0, 1)
                patch_sha = hashlib.sha256(diff.encode()).hexdigest()[:16]
                phase = "review"
                save()
            if phase == "review":
                entry = res["round_log"][round_no - 1]
                replies, record = await review_round(
                    mail,
                    sessions,
                    cfg,
                    task,
                    _diff_for(worktree, patch_sha),
                    round_no,
                    thread_id,
                    items,
                    res,
                    ledger,
                    log,
                    previous=entry.get("letters"),
                    budget=budget,
                )
                entry.update(record)
                phase = "decide"
                save()
            if phase == "decide":
                entry = res["round_log"][round_no - 1]
                verdicts = entry.get("verdicts", {})
                if len(verdicts) < cfg["min_reviews"]:
                    res["verdict"] = "no_reviews"
                    phase = "done"
                    save()
                    break
                if not any(v == "NEEDS_FIX" for v in verdicts.values()):
                    if any(v != "CLEAN" for v in verdicts.values()):
                        res["verdict"] = "unclear"
                        phase = "done"
                        save()
                        break
                    accept = None
                    if acceptance_runner is not None:
                        accept = await acceptance_runner(
                            task_dir,
                            worktree,
                            cfg,
                            timeout=budget.timeout(cfg["acceptance_timeout_secs"]),
                        )
                        entry["acceptance"] = accept
                        res["acceptance"] = accept
                        ledger.op(
                            "acceptance",
                            round=round_no,
                            patch_sha=entry.get("patch_sha", patch_sha),
                            exit_code=(accept or {}).get("exit_code"),
                            passed=(accept or {}).get("passed"),
                            failed=(accept or {}).get("failed"),
                            errors=(accept or {}).get("errors"),
                            timed_out=(accept or {}).get("timed_out"),
                            output_sha=(accept or {}).get("output_sha"),
                            seconds=(accept or {}).get("seconds"),
                        )
                    if accept is None:
                        if cfg["acceptance_required"]:
                            res["verdict"] = "acceptance_missing"
                            phase = "done"
                            save()
                            break
                        res["verdict"] = "clean"
                        phase = "done"
                        save()
                        break
                    if accept.get("timed_out") and _budget_spent(budget):
                        raise BudgetExhausted("wall-clock budget is spent")
                    if accept.get("exit_code") == 0 and not accept.get("timed_out"):
                        res["verdict"] = "clean"
                        phase = "done"
                        save()
                        break
                    if round_no == cfg["max_rounds"]:
                        res["verdict"] = "acceptance_failed"
                        phase = "done"
                        save()
                        break
                    letter = [
                        f"acceptance (round {round_no})",
                        prompts.acceptance_sendback(round_no, accept),
                    ]
                    ledger.op(
                        "sendback",
                        to=WRITER,
                        round=round_no,
                        reason="acceptance",
                        exit_code=accept.get("exit_code"),
                    )
                    round_no += 1
                    phase = "writer"
                    save()
                else:
                    if round_no == cfg["max_rounds"]:
                        res["verdict"] = "needs_fix_unresolved"
                        phase = "done"
                        save()
                        break
                    replies = {}
                    for role, letter_id in (entry.get("letters") or {}).items():
                        found = await mail.replies_to(role, letter_id, thread_id)
                        replies[role] = found[-1]["body"] if found else None
                    letter = [
                        f"send-back (round {round_no})",
                        prompts.sendback_letter(round_no, replies),
                    ]
                    ledger.op(
                        "sendback",
                        to=WRITER,
                        round=round_no,
                        reason="review",
                        needs_fix=sum(1 for v in verdicts.values() if v == "NEEDS_FIX"),
                    )
                    round_no += 1
                    phase = "writer"
                    save()
            if phase == "done":
                break
    except BudgetExhausted as e:
        res["verdict"] = "budget_exhausted"
        res["error"] = str(e)[:300]
        res["budget"] = budget.record()
        ledger.op("budget_exhausted", reason=str(e)[:200], **budget.record())
        log(f"budget exhausted: {e}")
        phase = "done"
    except WorkerFailed as e:
        res["verdict"] = "team_failed"
        res["error"] = str(e)[:300]
        log(f"team failed: {e}")
        phase = "done"
    except OSError as e:  # the mailboxes themselves failed
        res["verdict"] = "team_failed"
        res["error"] = f"the mailboxes failed: {e}"[:300]
        log(f"team failed: {e}")
        phase = "done"
    finally:
        await sessions.stop_all()
        res["wall_s"] = round(time.monotonic() - t0, 1)
        res["budget"] = budget.record()
        res["workers_stopped"] = not any(s.running for s in sessions.all)
        ledger.op(
            "end",
            verdict=res.get("verdict"),
            rounds=res["rounds"],
            wall_s=res["wall_s"],
            letters=budget.letters,
        )
        try:
            save()
        except run_state.StateError:
            pass
    return res
