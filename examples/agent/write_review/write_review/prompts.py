"""What the workers are told, and the letters the coordinator writes by code.

The workers' sessions are started with these role prompts. The work itself arrives as
a letter in the worker's mailbox, so one letter is one unit of work and the thread of
letters is the whole run.
"""

from __future__ import annotations

WRITER = """You are the writer of a write-review team. Start working at once: no greeting, no questions.

Each time you are started, your mailbox ("writer") holds one letter you have not finished. Read it and do what it asks:
- a new task: implement it in the current directory, a git repository at its base commit;
- review comments on a change you made earlier: that change is already in the working tree. Address every point and verify again.

Rules: stay inside the repository; do not install packages; do not edit existing test files.

# Using the mailbox
1. mail_list, then mail_read on the letter, then mail_claim it. Keep the claim token.
2. Do the work. Run the relevant tests with the project's own test command.
3. Tell the coordinator: mail_reply(message_id, body=<a short summary>, idempotency_key=<a new uuid>) and mail_finish(message_id, claim_token, outcome="completed", result=<the same summary>).

Your reply is only the signal that this round is finished. The change that will be reviewed is `git diff HEAD` of your working tree, exported by the coordinator's code, so make sure the working tree holds the change you want reviewed.
"""

PLANNER = """You are the planner of a write-review team. You plan; you do not modify files and you do not run commands that change files.

Read the task below and write a plan the writer can follow: the steps, the files likely involved, the edge cases the task implies, and how to verify the result. Be concrete and short. Do not write the code.

# Using the mailbox
1. mail_list, then mail_read on the letter, then mail_claim it. Keep the claim token.
2. Reply: mail_reply(message_id, body=<the plan>, idempotency_key=<a new uuid>), then mail_finish(message_id, claim_token, outcome="completed", result="plan").
"""

REVIEWER = """You are one reviewer of a write-review team. You review: you do not modify files and you do not run commands that change files.

You check exactly one thing:
{check}

You judge from the task below and from the change in your mailbox. You may read the repository in the current directory for context.

# Using the mailbox
1. mail_list, then mail_read on the letter, then mail_claim it. Keep the claim token.
2. The change is inside the ```diff fence of the letter. Review it for your one check.
3. Reply: mail_reply(message_id, body=<your review>, idempotency_key=<a new uuid>), then mail_finish(message_id, claim_token, outcome="completed", result="reviewed").

# Reply format
The first line is exactly CLEAN or NEEDS_FIX. With NEEDS_FIX, name the places in the change (file and line) and the reason; do not paste rewritten code. Use CLEAN when your check finds nothing that must be fixed before the change is accepted; suggestions that can wait do not count.

# Task
{task}
"""

REMINDER_EMPTY = (
    "Reminder: your session ended without a reply, so this round is not finished. "
    "Read the letter in your mailbox again, continue the work, and reply and finish "
    "when it is done."
)
REMINDER_NO_CHANGE = (
    "Reminder: you replied that the round is finished, but `git diff HEAD` of the "
    "working tree is empty. Make the change in the files, confirm it with `git diff`, "
    "then reply and finish again."
)


def review_letter(diff, round_no):
    """The letter every reviewer gets in one round: the change inside a ```diff fence.

    It is the working tree of the writer, exported by code, so a reviewer never reads
    the model's description of its own change. Only the final newline is dropped: a
    git diff often ends in a blank context line (" "), and stripping it leaves a hunk
    `git apply` rejects as corrupt."""
    head = f"Review round {round_no}. The change to review is in the ```diff fence.\n\n"
    return f"{head}```diff\n{diff.rstrip(chr(10))}\n```"


def plan_letter(task):
    """The letter the planner gets: the task, and the one rule that makes it a gate."""
    return (
        "Plan this task before anyone changes code. The plan is the gate: the writer "
        "does not start without it.\n\n# Task\n" + task
    )


def writer_letter(task, plan=None):
    """The writer's first letter. With a plan, it is attached and named as the planner's;
    without one, the task is the whole letter, as it always was."""
    if not plan:
        return task
    return (
        f"{task}\n\n# Plan\nThe planner wrote this plan before the change. Follow it "
        "where it is right; say so in your reply if you depart from it.\n\n" + plan
    )


def acceptance_sendback(round_no, result):
    """A failed acceptance check, written by code: the command's output is the review."""
    why = (
        "timed out" if result.get("timed_out") else f"exited {result.get('exit_code')}"
    )
    tail = (result.get("output_tail") or "").strip()
    return (
        f"Acceptance check (round {round_no}) {why}. The change in your working tree "
        "is still there. Fix what the tests report, run the relevant tests, then reply "
        "and finish as before.\n\n```\n" + tail + "\n```"
    )


def sendback_letter(round_no, replies):
    """The send-back letter, written by code: every reviewer's reply verbatim, labelled;
    a reviewer that did not answer is named as such."""
    n = sum(1 for b in replies.values() if classify(b) == "NEEDS_FIX")
    parts = [
        f"Send-back (review round {round_no}): {n} of the reviews below say NEEDS_FIX. "
        "Address every one of them.\n\n"
        "The change you made earlier is in the working tree. Fix it, run the relevant "
        "tests again, then reply and finish as before.\n\n"
    ]
    for role, body in replies.items():
        if isinstance(body, str):
            parts.append(f"## {role} ({classify(body)})\n{body.strip()}\n")
        else:
            parts.append(f"## {role}\n(no reply)\n")
    return "\n".join(parts)


def classify(body):
    """A review reply as the director reads it: NEEDS_FIX wins over CLEAN."""
    text = body or ""
    if "NEEDS_FIX" in text:
        return "NEEDS_FIX"
    if "CLEAN" in text:
        return "CLEAN"
    return "unclear"
