"""The director: code that drives the write-review team. The model only writes content.

Every "when" is decided here: when the change exists, when a review round is complete,
when to send the change back, when to stop. Each wait is a bounded wait on something that
happens (a reply in a mailbox, the end of a session, a timeout), so nothing polls a model
and nothing can deadlock. The model speaks in exactly one place: as the workers, it
writes the change and the reviews.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid

from . import prompts
from .checklist import review_name
from .mail import DONE, WRITER
from .worktree import export_diff


class WorkerFailed(RuntimeError):
    """A worker could not be started."""


async def observe(mail, session, letter_id, thread_id, timeout, cfg, ledger):
    """Watch one session until it has done its part: replied to the director.

    Returns "replied", "empty" (the session ended without a reply) or "timeout" (stopped
    by the director). The exit code is recorded, not judged: Codex exits with 1 after a
    finished turn that also reported a warning, so it cannot tell a session that crashed
    from one that worked and never wrote back. Both get the same next step.

    A reply is not the end of the letter: the worker is told to finish it too, and that
    is one more model turn. So after a reply the session goes on until it has finished
    the letter or has ended, and at most `settle_secs`; a reply in that time replaces the
    first. Then the session is stopped, because a worker may keep talking after its work
    is done."""
    started = time.time()
    t0 = time.monotonic()
    seen, replied_at = set(), None
    while True:
        for letter in await mail.replies(session.role, thread_id, since=started):
            if letter["id"] not in seen:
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


async def wait_patch(mail, sessions, cfg, worktree, first, thread_id, res, ledger, tag):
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
    while True:
        remaining = cfg["writer_timeout_secs"] - (time.monotonic() - t_round)
        if remaining <= 0:
            res["writer_state"] = "timeout"
            return None
        n += 1
        letter = await mail.send(WRITER, subject, body, thread_id)
        session = await _start(
            sessions, WRITER, prompts.WRITER, False, f"{tag}-writer-{n}"
        )
        outcome = await observe(
            mail, session, letter["id"], thread_id, remaining, cfg, ledger
        )
        session.outcome = outcome
        res["sessions"].append(session.record())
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


async def review_round(
    mail, sessions, cfg, task, diff, round_no, thread_id, items, res, ledger, log
):
    """One review round. The change goes to every reviewer by code, then one fresh
    session is started per reviewer; the round is over when every session has replied,
    ended or timed out. Returns the replies and the round's entry for the round log."""
    t_round = time.monotonic()
    t_send = time.time()  # a reply counts when it was delivered after this
    roles = [review_name(item) for item in items]
    body = prompts.review_letter(diff, round_no)
    letters = {}
    for role in roles:  # the same letter, by code, to every reviewer
        letters[role] = await mail.send(
            role, f"review (round {round_no})", body, thread_id
        )
    ledger.op(
        "fanout",
        to=roles,
        round=round_no,
        sha=hashlib.sha256(diff.encode()).hexdigest()[:16],
        bytes=len(diff),
    )
    started = await asyncio.gather(
        *(
            sessions.start(
                role,
                prompts.REVIEWER.format(check=item["focus"], task=task),
                read_only=True,
                tag=f"r{round_no}-{role}",
            )
            for role, item in zip(roles, items)
        ),
        return_exceptions=True,
    )
    running = {}
    for role, session in zip(roles, started):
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
                    letters[role]["id"],
                    thread_id,
                    cfg["reviewer_timeout_secs"],
                    cfg,
                    ledger,
                )
                for role, session in running.items()
            )
        ),
    )
    for role, outcome in outcomes:
        running[role].outcome = outcome
        res["sessions"].append(running[role].record())
    replies = {}
    for role in roles:
        found = await mail.replies(role, thread_id, since=t_send)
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
    }


async def run_team(mail, sessions, cfg, task, worktree, ledger, items, log=print):
    """Drive one write-review run. Every session is stopped before returning, whatever
    happens."""
    t0 = time.monotonic()
    thread_id = uuid.uuid4().hex
    mail.ledger = ledger  # the letters of this run go into its ledger
    res = {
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
    reviewers = [review_name(item) for item in items]
    try:
        await mail.create_roles(items)
        ledger.op("team", workers=[WRITER, *reviewers], items=items)
        letter = ("task", task)
        for round_no in range(1, cfg["max_rounds"] + 1):
            res["rounds"] = round_no
            entry = {"round": round_no}
            res["round_log"].append(entry)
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
            )
            entry["writer"] = res.get("writer_state")
            if diff is None:
                res["verdict"] = "no_patch"
                break
            entry["writer_s"] = round(time.monotonic() - t_w, 1)
            res["patches"] += 1
            if res["first_patch_s"] is None:
                res["first_patch_s"] = round(time.monotonic() - t0, 1)
            replies, record = await review_round(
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
            )
            entry.update(record)
            verdicts = entry["verdicts"]
            if len(verdicts) < cfg["min_reviews"]:
                res["verdict"] = "no_reviews"
                break
            if not any(v == "NEEDS_FIX" for v in verdicts.values()):
                if all(v == "CLEAN" for v in verdicts.values()):
                    res["verdict"] = "clean"
                else:
                    res["verdict"] = "unclear"
                break
            if round_no == cfg["max_rounds"]:
                res["verdict"] = "needs_fix_unresolved"
                break
            letter = (
                f"send-back (round {round_no})",
                prompts.sendback_letter(round_no, replies),
            )
            ledger.op(
                "sendback",
                to=WRITER,
                round=round_no,
                needs_fix=sum(1 for v in verdicts.values() if v == "NEEDS_FIX"),
            )
    except WorkerFailed as e:
        res["verdict"] = "team_failed"
        res["error"] = str(e)[:300]
        log(f"team failed: {e}")
    except OSError as e:  # the mailboxes themselves failed
        res["verdict"] = "team_failed"
        res["error"] = f"the mailboxes failed: {e}"[:300]
        log(f"team failed: {e}")
    finally:
        await sessions.stop_all()
        res["wall_s"] = round(time.monotonic() - t0, 1)
        res["workers_stopped"] = not any(s.running for s in sessions.all)
        ledger.op(
            "end", verdict=res["verdict"], rounds=res["rounds"], wall_s=res["wall_s"]
        )
    return res
