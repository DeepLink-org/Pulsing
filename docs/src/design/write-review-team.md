# Write-review team: agents scheduled by code

A small team of coding agents that reviews its own work: one **writer** implements a
change request, one **reviewer** per check of a checklist reviews the change, and a
**director** decides when to review, when to send the change back and when to stop.

The director is a program, not a model. The model only writes content: the change and
the reviews. The agents and the director talk through [actor mailboxes](agent-mailboxes.md).

The code, the prompts, the checklist and a public task are in
[`examples/agent/write_review`](https://github.com/DeepLink-org/Pulsing/tree/main/examples/agent/write_review).
It runs with any model the Codex CLI can reach.

## One round

1. The director creates a mailbox for the writer and one per check, with fixed identities,
   and hosts them in its own process.
2. It mails the task to the writer and starts one `codex exec` session for it. The session
   reads the letter through a mailbox MCP server that is added to Codex for this call only.
3. The writer's reply is only the signal that the round is done. The change under review
   is `git diff HEAD` of the writer's working tree, exported by code: a model may describe
   a change it never made, and a reviewer cannot tell that from a real one.
4. The director mails the same change to every reviewer, verbatim, and starts one session
   per reviewer, in a read-only sandbox.
5. All `CLEAN`: the acceptance command runs on the same working tree, and its exit code is
   the verdict. A failure is sent back to the writer like a review, within `max_rounds`.
   Any `NEEDS_FIX`: the director sends every review back to the writer, verbatim and
   labelled, and the next round begins. At most `max_rounds`.

Every wait is a bounded wait on something that happens: a reply in a mailbox, the end of
a session, a timeout. Nothing polls a model and nothing can deadlock. No review starts
before a real change exists; no send-back goes out before every reviewer has answered,
ended or timed out; every session is stopped before the run returns.

## Gates, not suggestions

Three things are enforced by code rather than asked for in a prompt.

**The plan gate.** With `plan_required`, the director creates a `planner` mailbox and
sends it the task before the writer exists. The planner is read-only and answers with a
plan; the director trims it, refuses anything shorter than `plan_min_chars`, writes it to
`plan.md`, records `sha256[:16]` in the ledger, and only then sends the writer the task
with the plan attached. A resume checks the hash of the file, not the reply. Without a
plan the verdict is `plan_missing` and no writer session starts.

**The budget.** `run_budget_secs` and `max_letters` cap the whole run; 0 means no cap.
The budget is checked before every letter, and every wait is cut to what is left, so a
slow worker cannot run past the deadline. A run that hits it stops all sessions and
reports `budget_exhausted`. It is wall-clock and letters, not tokens: a session's JSON
output is not parsed for usage.

**Acceptance is the arbiter.** After a review round is all `CLEAN`, the task's
`acceptance/` directory (or `acceptance_command`) runs on the writer's working tree.
Exit 0 and no timeout is `clean`; anything else is sent back to the writer with the
output tail, within `max_rounds`, and after the last round it is `acceptance_failed`.
`acceptance_required` makes a task with no acceptance check fail as
`acceptance_missing`. The round entry, `result.json` and the ledger all carry the exit
code, the duration and the hash of the output.

The three artifacts a run leaves are named by hash in the ledger: the patch
(`sha256[:16]` of `git diff HEAD`), the plan (`sha256[:16]` of `plan.md`) and the
acceptance output. A reviewer never reads the writer's description of the change; a
verdict never rests on a model's claim that the tests pass.

## Workers and mailboxes

A Codex session is not woken by a letter, so the director starts a session per letter:
reviewers are fresh every round, and the writer gets a new session for a send-back, with
its earlier change in the working tree. The mailbox tools are set to run without an
approval prompt, because nobody can answer one in a one-shot session. The address of a
worker never changes, so a thread of letters is the whole run, and the mailboxes' event
log reads back as one document with the mailbox replay tool.

## Resuming a killed run

The director writes a checkpoint (`state.json`) at every phase change and sends every
letter with a deterministic idempotency key; with `mailbox_state_dir` the mailboxes journal
their state. `python -m write_review run --resume <run>` therefore continues a run that was
killed: the mailboxes come back with their letters, states, leases, claim tokens and
idempotency keys, the phase is read from the checkpoint, and a re-sent letter returns the
one that already exists instead of a copy. A letter a dead worker had claimed keeps its
lease, so the resumed run sends the successor of that letter and completes the round; the
superseded letter remains as the record of that attempt.

It covers a process restart, not a power loss, and not a tool side effect twice. On a
pulsing build without `mailbox_state_dir`, the mailboxes stay in memory and `--resume`
refuses to start.

## The model

The director never calls a model. Every worker is a `codex exec` session: `model` in
`team.toml` is passed as `codex -m`, and where the model is served is Codex's own
setting, so any provider Codex can talk to works.

## What it does not promise

That the change is correct, that the reviews are right, or that a side effect happens
exactly once. One run is one run, not a success rate. A session runs in Codex's sandbox,
which lets it read the rest of the machine: the writer is told to stay inside the
repository, but nothing stops a model from looking further. The budget is wall-clock and
letters, not tokens. Without a mailbox state directory the mailboxes are in memory only,
with everything that follows from it.

## Where the home-page replay comes from

The replay on the project's home page was recorded on 2026-12-02 with an earlier,
internal version of the director: the same rounds and the same eight checks, with workers
that a letter could wake. The model was `deepseek-v4.1-flash`, served from an internal
endpoint, and the task was a private one.

The open version ran twice on the public task on 2026-12-03, with the same model and the
Codex build this project was tested with: `clean` in one round both times, acceptance
tests 7/7, in 256 s and 387 s. Two runs are two runs, not a success rate.
