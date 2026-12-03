# Write-review team

One writer implements a change request. One reviewer per check of a checklist reviews
the change. A coordinator decides when to review, when to send the change back and when
to stop. **The coordinator is a program, not a model**, and the agents talk to it through
Pulsing actor mailboxes.

```
director (a program)
   │ task ─────────────────────────────────────▶ writer ──▶ "done" (only a signal)
   │ `git diff HEAD` of the writer's working tree, exported by code
   ├── the same letter ──▶ review_relevance … review_regression   (one per check)
   ◀── CLEAN or NEEDS_FIX ──┘
   ├─ all CLEAN: stop
   └─ any NEEDS_FIX: every review, verbatim, back to the writer   (at most max_rounds)
```

## Requirements

- Python 3.10 or newer, with `pip install 'pulsing[mailbox]' pytest`
- The [Codex CLI](https://github.com/openai/codex), able to reach a model (`codex --version`).
  It must know the setting `mcp_servers.<id>.default_tools_approval_mode` (in the public
  source on `main` as of 2026-12-03): a one-shot session has nobody to approve a tool call,
  so without it a worker cannot use its mailbox, and its log ends with
  `MCP tool call requires approval, but approval policy is never`.
- `git`

## Run it

```bash
cd examples/agent/write_review

# 1. Without a model and without Codex: the workers follow a script (about ten seconds)
python -m write_review run --dry-run --check

# 2. With a model
python -m write_review run --check

# 3. After a crash: continue the run in its directory
python -m write_review run --resume runs/<time>-<repo> --check
```

Both run the bundled task in [`tasks/interval_merge`](tasks/interval_merge): three
defects in a fifteen-line function. The `--check` flag runs the task's acceptance tests
on what the team leaves behind.

A run writes `runs/<time>-<repo>/`:

| Path | What it holds |
|------|---------------|
| `result.json` | The verdict, every round, every session, the acceptance result |
| `patch.diff` | The change the team leaves in the working tree |
| `worktree/` | A copy of the repository with the change in it |
| `logs/events-director.jsonl` | The director's ledger: every letter with its delivery time, every step |
| `logs/*.log` | One Codex event log per session, with what its mailbox server printed if that failed |
| `mail/director/mail-events.jsonl` | The mailboxes' own event log |
| `state.json` | The director's checkpoint: phase, round, letters, verdicts so far |
| `mailboxes/*.jsonl` | One journal per mailbox: its letters, states, leases and claim tokens |

The mailboxes' log reads back as one document with the mailbox replay tool:

```bash
python -m pulsing.mailbox replay runs/<run>/mail/director/mail-events.jsonl \
  --format markdown --output runs/<run>/discussion.md
```

## Resuming after a crash

A run can be killed and continued in the same directory:

```bash
python -m write_review run --resume runs/<time>-<repo> --check
```

What makes that work:

- **The mailboxes journal their state.** Each mailbox writes every transition to
  `mailboxes/<identity>.jsonl` before publishing it, and rebuilds its letters, states,
  leases, claim tokens and idempotency keys from that journal when the new process starts
  (the `mailbox_state_dir` argument of `pulsing.mailbox`; on a pulsing build that does not
  have it, the mailboxes are memory-only and `--resume` refuses to start).
- **Every letter has a deterministic idempotency key.** A resumed director that re-sends
  the letter of the phase it was in gets the original letter back instead of a second copy.
- **The checkpoint says where it was.** `state.json` is replaced atomically at every phase
  change (team, writer, review, decide); the ledger stays the record of what happened.
- **A letter a dead worker had claimed gets a successor.** The claim's lease still belongs
  to the dead session, so the resumed run sends the next attempt of that letter (keyed by
  the one it replaces) and completes it; the superseded letter remains in the mailbox as
  the record of that attempt. Another session's claim cannot be released without its
  token, and this example does not pretend otherwise.

It does not promise that a side effect of a tool a worker ran happens exactly once, and a
recovered mailbox is still in memory until its next transition is journaled: the journal
covers a process restart, not a power loss.

## Which model answers

The director never calls a model itself. Every worker is a `codex exec` session, so the
model is decided in two places:

1. **Which model**, in [`team.toml`](team.toml): `model = "..."` is passed to every
   session as `codex -m`. Leave it empty to use whatever your Codex is configured with.
2. **Where it is served**, in Codex's own `config.toml`. Any provider Codex can talk to
   works, including an OpenAI-compatible endpoint:

```toml
model = "your-model"
model_provider = "your-endpoint"

[model_providers.your-endpoint]
name = "Your endpoint"
base_url = "https://your-endpoint.example/v1"
env_key = "YOUR_ENDPOINT_API_KEY"   # read from the environment; never written down
wire_api = "chat"                   # or "responses"
```

A different model per check is not supported; one setting applies to the whole team.

## How a worker gets its mailbox

The director's process hosts the mailboxes. It creates one for the writer and one per
check, all with fixed identities. When there is a letter for a worker, the director
starts one session for it and adds a mailbox MCP server to Codex for that call only:

```
codex exec --json --ephemeral --sandbox workspace-write \
  -c 'mcp_servers.pulsing-mailbox.command="/path/to/python"' \
  -c 'mcp_servers.pulsing-mailbox.args=["-m","pulsing.mailbox","mcp","--identity","writer","--seed","127.0.0.1:4100",…]' \
  -c 'mcp_servers.pulsing-mailbox.env.PYTHONPATH="…"' \
  -c 'mcp_servers.pulsing-mailbox.default_tools_approval_mode="approve"' \
  -c 'mcp_servers.pulsing-mailbox.required=true' \
  '<the role prompt>'
```

The user's Codex configuration is not touched, and a session cannot start without its
mailbox. Codex starts the mailbox server as a process of its own and does not pass the
director's `PYTHONPATH` on, so the command line also names the directories the director
imports from (`mcp_servers.pulsing-mailbox.env.PYTHONPATH`): the server runs with the
same packages as the director, whatever else is installed on the machine. Codex asks
before it runs an MCP tool, and nobody can answer in a one-shot session, so the mailbox
tools are set to run without a prompt (`default_tools_approval_mode`): they are the
worker's only way to its coordinator, and they reach nothing else. The worker
reads its letter with `mail_list`, `mail_read` and `mail_claim`,
works, and answers with `mail_reply` and `mail_finish`. Nothing wakes a session that is
not running, so the director starts one session per letter: reviewers are fresh every
round, and the writer gets a new session for a send-back, with its earlier change in the
working tree.

Reviewers run in a read-only sandbox and may read the repository for context.

## Configuration

Every key of `team.toml` is optional.

| Key | Default | Meaning |
|-----|---------|---------|
| `codex` | `"codex"` | The Codex executable |
| `model` | `""` | Passed as `codex -m`; empty means Codex's own setting |
| `addr` | `"127.0.0.1:0"` | The director's Pulsing node; port 0 picks a free one |
| `max_rounds` | `3` | Review rounds before the director gives up |
| `writer_timeout_secs` | `1800` | Cap for one writer round, reminders included |
| `reviewer_timeout_secs` | `600` | A reviewer silent longer than this is "no reply" |
| `min_reviews` | `1` | Fewer replies than this and a round cannot be judged |
| `max_reminders` | `2` | Reminders to the writer per run |
| `settle_secs` | `60` | After a reply, how long the worker gets to finish its letter before its session is stopped; a later reply in that time replaces the first |
| `items` | `"builtin"` | The checklist, or a path to a file of `[[items]]` |
| `max_items` | `8` | How many checks, at most |

The built-in checklist has eight checks, one reviewer each: `relevance`, `tests`,
`scope`, `logic`, `edge`, `api`, `deps`, `regression` (see
[`write_review/checklist.py`](write_review/checklist.py)). A file of your own looks like
this:

```toml
[[items]]
name = "security"
focus = "Does the change trust input it should not: paths, command strings, IDs from the request?"
```

## A task of your own

A task is a change request and a repository:

```bash
python -m write_review run --repo /path/to/repo --task-file request.md
```

The repository is copied for the run and the copy gets one baseline commit, so the
original is never touched and `git diff HEAD` is the writer's change. To have tests run
on the result, put them in an `acceptance/` directory next to `TASK.md` and `repo/`, as
the bundled task does. The writer's working tree is a copy of `repo/` alone, so the
acceptance tests are not among its files.

## What the director promises

- No review before a real change exists: the change under review is `git diff HEAD` of
  the writer's working tree, exported by code, never the writer's description of it.
- No send-back before every reviewer has answered, ended or timed out.
- No more than `max_rounds` rounds; a reply without a change gets a reminder, at most
  `max_reminders` times.
- Every session is stopped before the run returns.

It does not promise that the change is correct, that the reviews are right, or that any
side effect happens exactly once. A session runs in Codex's sandbox, which lets it read
the rest of the machine: the writer is told to stay inside the repository, but nothing
stops a model from looking further. Seen once, with its mailbox tools blocked: a writer
read the task from the director's ledger in the run directory and made the change
anyway. The mailboxes journal to `mailboxes/` when the pulsing build supports it, so a
killed run can be resumed; without that support they are in memory only and `--resume`
refuses to start. See [Agent Mailboxes](../../../docs/src/design/agent-mailboxes.md)
for the limits of the mailbox layer.

## Where the home-page replay comes from

The replay on the project's home page was recorded on 2026-12-02 with an earlier,
internal version of this director: the same rounds and the same eight checks, with
workers that a letter could wake. The model was `deepseek-v4.1-flash`, served from an
internal endpoint; the task was a private one. This version starts a session per letter
instead, and runs on the bundled task above with any model Codex can reach.

On 2026-12-03 it ran twice on the bundled task with `deepseek-v4.1-flash` and the Codex
build this project was tested with: `clean` in one round both times, acceptance tests
7 passed, in 256 s and 387 s. Two runs are two runs, not a success rate.

## Tests

No model and no Codex needed; the workers follow scripts on real Pulsing mailboxes.

```bash
python -m pytest examples/agent/write_review -q
```
