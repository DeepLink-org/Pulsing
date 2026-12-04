"""The director's flow, with scripted workers on real Pulsing mailboxes. No model, no Codex.

From the repository root: ``python -m pytest examples/agent/write_review -q``
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import pathlib
import sys
import types

import pytest

pytest.importorskip("pulsing.mailbox")

import pulsing as pul  # noqa: E402
from pulsing.mailbox import MailboxClient  # noqa: E402

from write_review import __main__, config, director, dry_run, prompts, run_state  # noqa: E402
from write_review.checklist import BUILTIN_ITEMS, sanitize_items  # noqa: E402
from write_review.ledger import Ledger  # noqa: E402
from write_review.mail import TeamMail  # noqa: E402
from write_review.sessions import (  # noqa: E402
    EMPTY,
    RUST_LOG,
    SERVER,
    CodexSessions,
    ScriptedSessions,
    search_path,
)
from write_review.worktree import export_diff, prepare  # noqa: E402

ITEMS = [{"name": "logic", "focus": "logic"}, {"name": "edge", "focus": "edge"}]
FABRICATED = "```diff\ndiff --git a/x.py b/x.py\n@@ -450,7 +450,8 @@\n-old\n+new\n```"


def server_overrides(sessions, role, *, read_only=False):
    """The `-c` settings of one session's command line, as Codex applies them."""
    cmd = sessions.command(role, "PROMPT", read_only=read_only)
    return [cmd[i + 1] for i, part in enumerate(cmd) if part == "-c"]


def cfg(**over):
    base = config.load(
        None,
        max_rounds=2,
        writer_timeout_secs=1.0,
        reviewer_timeout_secs=0.4,
        settle_secs=0.05,
        poll_secs=0.02,
    )
    base.update(over)
    return base


def source(tmp_path):
    """A tiny repository for the writer to change."""
    src = tmp_path / "source"
    src.mkdir()
    (src / "x.py").write_text("a = 1\n", encoding="utf-8")
    return src


def change(worktree, text):
    (pathlib.Path(worktree) / "x.py").write_text(text, encoding="utf-8")


def acting_writer(handle):
    """The writer changes x.py (differently every round) and says it is done."""
    change(handle.worktree, f"a = {handle.nth + 1}\n")
    return "done"


def all_say(reply):
    """A team whose writer changes x.py and whose reviewers all answer `reply`."""

    def script(handle):
        return acting_writer(handle) if handle.role == "writer" else reply

    return script


@pytest.fixture
async def team(tmp_path):
    await pul.init()
    mail = await TeamMail.start(tmp_path)
    yield mail
    await pul.shutdown()


async def drive(
    mail,
    tmp_path,
    script,
    items=ITEMS,
    sessions=None,
    run_dir=None,
    task_dir=None,
    acceptance_runner=None,
    **over,
):
    worktree = prepare(source(tmp_path), tmp_path / "worktree")
    sessions = sessions or ScriptedSessions(worktree, script)
    ledger = Ledger(tmp_path / "run")
    res = await director.run_team(
        mail,
        sessions,
        cfg(**over),
        "TASK",
        worktree,
        ledger,
        items,
        run_dir=run_dir or (tmp_path / "run"),
        task_dir=task_dir,
        acceptance_runner=acceptance_runner,
    )
    assert not any(s.running for s in sessions.all), "every session must be stopped"
    assert res["workers_stopped"] is True
    return res, ledger, worktree


async def letters_to(role):
    """The bodies of the letters a role received, oldest first."""
    client = await MailboxClient.connect(role)
    page = await client.inbox(limit=100)
    items = sorted(page["items"], key=lambda item: item["created_at"])
    return [(await client.read(item["id"]))["body"] for item in items]


def events(ledger):
    return [
        json.loads(line)
        for line in ledger.path.read_text(encoding="utf-8").splitlines()
    ]


def mail_indices(ledger, to):
    """Positions in the ledger of the letters mailed to `to`."""
    return [
        i for i, e in enumerate(events(ledger)) if e["ev"] == "mail" and e["to"] == to
    ]


class TestFlow:
    @pytest.mark.asyncio
    async def test_clean_in_one_round(self, team, tmp_path):
        res, _, worktree = await drive(team, tmp_path, all_say("CLEAN"))
        assert (res["verdict"], res["rounds"], res["patches"]) == ("clean", 1, 1)
        assert res["round_log"][0]["verdicts"] == {
            "review_logic": "CLEAN",
            "review_edge": "CLEAN",
        }
        assert await letters_to("review_logic") == [
            prompts.review_letter(export_diff(worktree), 1)
        ]
        assert await letters_to("writer") == ["TASK"], "no send-back on a clean round"

    @pytest.mark.asyncio
    async def test_reviewers_see_the_working_tree_not_the_reply(self, team, tmp_path):
        def script(handle):
            if handle.role == "writer":
                change(handle.worktree, "a = 2\n")
                return FABRICATED  # describes a change it never made
            return "CLEAN"

        res, _, worktree = await drive(team, tmp_path, script)
        letter = (await letters_to("review_logic"))[0]
        assert export_diff(worktree).rstrip("\n") in letter
        assert "450" not in letter, "the model's transcription never reaches a reviewer"
        assert res["verdict"] == "clean"

    @pytest.mark.asyncio
    async def test_reply_without_a_change_gets_one_reminder(self, team, tmp_path):
        def script(handle):
            if handle.role == "writer":
                if handle.nth == 1:
                    return "done"  # says it is finished, but nothing was changed
                change(handle.worktree, "a = 2\n")
                return "done"
            return "CLEAN"

        res, ledger, _ = await drive(team, tmp_path, script)
        assert (res["verdict"], res["reminders"], res["patches"]) == ("clean", 1, 1)
        assert await letters_to("writer") == ["TASK", prompts.REMINDER_NO_CHANGE]
        reminder, review = (
            mail_indices(ledger, "writer")[1],
            mail_indices(ledger, "review_logic")[0],
        )
        assert reminder < review, "no review before a real change exists"

    @pytest.mark.asyncio
    async def test_no_change_ever_never_becomes_a_round(self, team, tmp_path):
        res, _, _ = await drive(team, tmp_path, lambda handle: "done")
        assert (res["verdict"], res["patches"], res["reminders"]) == ("no_patch", 0, 2)
        assert await letters_to("review_logic") == []
        assert await letters_to("review_edge") == []

    @pytest.mark.asyncio
    async def test_sendback_after_all_reviews_then_clean(self, team, tmp_path):
        def script(handle):
            if handle.role == "review_logic":
                if handle.nth == 1:
                    return "NEEDS_FIX\nx.py: the condition is inverted"
                return "CLEAN"
            if handle.role == "review_edge":
                return (0.2, "CLEAN")  # the slow one of the round
            return acting_writer(handle)

        res, ledger, worktree = await drive(team, tmp_path, script)
        assert (res["verdict"], res["rounds"], res["patches"]) == ("clean", 2, 2)
        to_writer = await letters_to("writer")
        assert len(to_writer) == 2
        assert "1 of the reviews below say NEEDS_FIX" in to_writer[1]
        assert "NEEDS_FIX\nx.py: the condition is inverted" in to_writer[1]
        assert "## review_edge (CLEAN)" in to_writer[1]
        sendback = mail_indices(ledger, "writer")[1]
        replies_before = [e for e in ledger.events[:sendback] if e[0] == "inbound"]
        assert (
            len(replies_before) == 3
        ), "send-back only after the writer and both reviewers answered"
        assert ledger.events[-1][1] == "end"
        first, second = await letters_to("review_logic")
        assert first.startswith("Review round 1.") and "+a = 2" in first
        assert second == prompts.review_letter(export_diff(worktree), 2)
        assert "+a = 3" in second

    @pytest.mark.asyncio
    async def test_last_reply_of_a_reviewer_wins(self, team, tmp_path):
        async def script(handle):
            if handle.role == "review_logic":  # answers, then revises
                await handle.reply("CLEAN")
                await asyncio.sleep(0.02)
                await handle.reply("NEEDS_FIX\nx.py: changed my mind")
                return
            if handle.role == "writer":
                change(handle.worktree, "a = 2\n")
                await handle.reply("done")
                return
            return "CLEAN"  # a coroutine script may answer the plain way too

        res, _, _ = await drive(team, tmp_path, script)
        assert res["round_log"][0]["verdicts"] == {
            "review_logic": "NEEDS_FIX",
            "review_edge": "CLEAN",
        }
        assert "changed my mind" in (await letters_to("writer"))[1]

    @pytest.mark.asyncio
    async def test_after_a_reply_the_worker_gets_time_to_finish_its_letter(
        self, team, tmp_path
    ):
        """Replying is one model turn and finishing the letter is the next. The session
        goes on until the letter is done, and its last state is recorded."""

        async def script(handle):
            if handle.role == "writer":
                change(handle.worktree, "a = 2\n")
            await handle.reply("done" if handle.role == "writer" else "CLEAN")
            await asyncio.sleep(0.15)
            await handle.finish()

        res, _, _ = await drive(team, tmp_path, script, settle_secs=1.0)
        assert res["verdict"] == "clean"
        assert {s["role"]: s["letter"] for s in res["sessions"]} == {
            "writer": "completed",
            "review_logic": "completed",
            "review_edge": "completed",
        }

    @pytest.mark.asyncio
    async def test_a_worker_that_never_finishes_its_letter_is_stopped_at_the_cap(
        self, team, tmp_path
    ):
        """The wait for `mail_finish` is bounded: the round goes on, and the letter's
        state is recorded as it was left."""

        async def script(handle):
            if handle.role == "writer":
                return acting_writer(handle)
            await handle.reply("CLEAN")
            await asyncio.sleep(30)

        res, _, _ = await drive(
            team, tmp_path, script, settle_secs=0.3, reviewer_timeout_secs=2.0
        )
        assert res["verdict"] == "clean"
        reviewers = [s for s in res["sessions"] if s["role"] != "writer"]
        assert [s["letter"] for s in reviewers] == ["processing", "processing"]
        assert [s["outcome"] for s in reviewers] == ["replied", "replied"]
        assert min(s["seconds"] for s in reviewers) >= 0.3

    @pytest.mark.asyncio
    async def test_max_rounds(self, team, tmp_path):
        res, _, _ = await drive(
            team, tmp_path, all_say("NEEDS_FIX\nx.py: still not good")
        )
        assert (res["verdict"], res["rounds"]) == ("needs_fix_unresolved", 2)
        assert len(await letters_to("review_logic")) == 2, "one review per round"
        assert len(await letters_to("writer")) == 2, "no send-back after the last round"

    @pytest.mark.asyncio
    async def test_straggler_does_not_block(self, team, tmp_path):
        def script(handle):
            if handle.role == "review_edge":
                return None  # never answers
            if handle.role == "writer":
                return acting_writer(handle)
            return "NEEDS_FIX\nx.py"

        res, _, _ = await drive(team, tmp_path, script)
        assert res["stragglers"] == ["review_edge", "review_edge"], "once per round"
        assert res["round_log"][0]["no_reply"] == ["review_edge"]
        assert "## review_edge\n(no reply)" in (await letters_to("writer"))[1]
        assert res["wall_s"] < 4.0
        seconds = {s["role"]: s["seconds"] for s in res["sessions"]}
        assert (
            seconds["review_logic"] < 0.35 < seconds["review_edge"]
        ), "each session's own duration, not the round's"

    @pytest.mark.asyncio
    async def test_session_without_a_reply_gets_reminders_then_no_patch(
        self, team, tmp_path
    ):
        res, _, _ = await drive(team, tmp_path, lambda handle: EMPTY)
        assert (res["verdict"], res["writer_state"], res["reminders"]) == (
            "no_patch",
            "empty_session",
            2,
        )
        to_writer = await letters_to("writer")
        assert [body[:8] for body in to_writer[1:]] == ["Reminder", "Reminder"]
        assert await letters_to("review_logic") == [], "nobody reviews a non-change"

    @pytest.mark.asyncio
    async def test_empty_session_then_a_change(self, team, tmp_path):
        def script(handle):
            if handle.role == "writer":
                return EMPTY if handle.nth == 1 else acting_writer(handle)
            return "CLEAN"

        res, _, _ = await drive(team, tmp_path, script)
        assert (res["verdict"], res["reminders"], res["patches"]) == ("clean", 1, 1)

    @pytest.mark.asyncio
    async def test_writer_timeout(self, team, tmp_path):
        res, _, _ = await drive(team, tmp_path, lambda handle: None)
        assert (res["verdict"], res["writer_state"]) == ("no_patch", "timeout")
        assert res["wall_s"] < 3.0

    @pytest.mark.asyncio
    async def test_a_writer_that_crashes_gets_the_reminders_too(self, team, tmp_path):
        """The exit code decides nothing. Codex exits with 1 after a finished turn that
        also reported a warning, so a session that ends with an error and one that ends
        quietly get the same next step; the exit code is kept for the record."""

        def script(handle):
            if handle.role == "writer":
                raise RuntimeError("model endpoint unreachable")
            return "CLEAN"

        res, _, _ = await drive(team, tmp_path, script)
        assert (res["verdict"], res["writer_state"], res["reminders"]) == (
            "no_patch",
            "empty_session",
            2,
        )
        assert [s["exit_code"] for s in res["sessions"]] == [1, 1, 1]

    @pytest.mark.asyncio
    async def test_dead_reviewer_is_not_awaited(self, team, tmp_path):
        """A reviewer whose session dies right after the fan-out is reported at once:
        the round does not sit out the reviewer timeout for it."""

        def script(handle):
            if handle.role == "review_edge":
                raise RuntimeError("exit on start")
            return acting_writer(handle) if handle.role == "writer" else "CLEAN"

        res, _, _ = await drive(team, tmp_path, script, reviewer_timeout_secs=5.0)
        assert res["wall_s"] < 3.0
        assert (res["verdict"], res["round_log"][0]["no_reply"]) == (
            "clean",
            ["review_edge"],
        )

    @pytest.mark.asyncio
    async def test_codex_missing_is_a_team_failure(self, team, tmp_path):
        sessions = CodexSessions(
            cfg(codex="/no/such/codex"), team.seed, tmp_path / "run", tmp_path / "wt"
        )
        res, _, _ = await drive(team, tmp_path, None, sessions=sessions)
        assert res["verdict"] == "team_failed"
        assert "could not be started" in res["error"]
        assert res["rounds"] == 1 and res["sessions"] == []

    @pytest.mark.asyncio
    async def test_too_few_reviews(self, team, tmp_path):
        def script(handle):
            if handle.role == "review_edge":
                return None
            if handle.role == "writer":
                return acting_writer(handle)
            return "NEEDS_FIX\nx.py"

        res, _, _ = await drive(team, tmp_path, script, min_reviews=2)
        assert res["verdict"] == "no_reviews"
        assert await letters_to("writer") == ["TASK"]

    @pytest.mark.asyncio
    async def test_unclear_verdicts_do_not_trigger_sendback(self, team, tmp_path):
        res, _, _ = await drive(team, tmp_path, all_say("looks good to me"))
        assert res["verdict"] == "unclear"
        assert await letters_to("writer") == ["TASK"]

    @pytest.mark.asyncio
    async def test_builtin_checklist_gives_one_reviewer_per_check(self, team, tmp_path):
        res, _, _ = await drive(team, tmp_path, all_say("CLEAN"), items=BUILTIN_ITEMS)
        assert (res["verdict"], len(res["round_log"][0]["verdicts"])) == ("clean", 8)
        assert len(await letters_to("review_regression")) == 1
        roles = {role["identity"]: role for role in await team.client.roles()}
        assert roles["writer"]["kind"] == "worker"
        assert roles["review_regression"]["kind"] == "reviewer"
        assert (
            roles["writer"]["parent"]
            == roles["review_regression"]["parent"]
            == "director"
        )

    @pytest.mark.asyncio
    async def test_ledger_records_what_happened(self, team, tmp_path):
        def script(handle):
            if handle.role.startswith("review_") and handle.nth == 1:
                return "NEEDS_FIX\nx.py"
            return acting_writer(handle) if handle.role == "writer" else "CLEAN"

        _, ledger, _ = await drive(team, tmp_path, script)
        log = events(ledger)
        ops = [e["op"] for e in log if e["ev"] == "op"]
        assert ops[0] == "team" and ops[-1] == "end"
        assert ops[1:4] == ["fanout", "sendback", "fanout"]
        mails = [e for e in log if e["ev"] == "mail"]
        assert [m["to"] for m in mails[:3]] == ["writer", "review_logic", "review_edge"]
        assert all(isinstance(m["delivery_ms"], (int, float)) for m in mails)
        times = [e["t"] for e in log]
        assert times == sorted(times)
        inbound = [e for e in log if e["ev"] == "inbound"]
        assert {e["from"] for e in inbound} == {"writer", "review_logic", "review_edge"}


class TestCrossProcess:
    @pytest.mark.asyncio
    async def test_a_worker_reaches_its_mailbox_through_the_mcp_server(
        self, team, tmp_path
    ):
        """The path a Codex worker takes: a separate process running the mailbox MCP
        server on stdio, joined through the seed, bound to one identity."""
        pytest.importorskip("mcp")
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def call(mcp, name, arguments):
            response = await mcp.call_tool(name, arguments)
            if response.structuredContent is not None:
                return response.structuredContent["result"]
            return json.loads(response.content[0].text)

        sessions = CodexSessions(cfg(), team.seed, tmp_path / "run", tmp_path / "wt")
        await team.create_roles(ITEMS)
        letter = await team.send("writer", "task", "Add two numbers", "thread-1")
        command = sessions.server_command("writer")
        # Codex starts the MCP server without this process's PYTHONPATH, so it is started
        # here from a bare environment plus what the session's command line names
        env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"]}
        prefix = f"mcp_servers.{SERVER}.env."
        for override in server_overrides(sessions, "writer"):
            if override.startswith(prefix):
                key, value = override[len(prefix) :].split("=", 1)
                env[key] = json.loads(value)
        assert pathlib.Path(pul.__file__).resolve().parent.parent in [
            pathlib.Path(d) for d in env["PYTHONPATH"].split(os.pathsep)
        ]
        server = StdioServerParameters(command=command[0], args=command[1:], env=env)
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as mcp:
                await mcp.initialize()
                listing = await call(mcp, "mail_list", {})
                assert letter["id"] in [item["id"] for item in listing["items"]]
                body = await call(mcp, "mail_read", {"message_id": letter["id"]})
                assert body["body"] == "Add two numbers"
                claim = await call(mcp, "mail_claim", {"message_id": letter["id"]})
                await call(
                    mcp,
                    "mail_reply",
                    {"message_id": letter["id"], "body": "22", "idempotency_key": "k1"},
                )
                await call(
                    mcp,
                    "mail_finish",
                    {
                        "message_id": letter["id"],
                        "claim_token": claim["claim_token"],
                        "outcome": "completed",
                        "result": "22",
                    },
                )
        replies = await team.replies("writer", "thread-1")
        assert [r["body"] for r in replies] == ["22"]
        assert (await team.client.status("writer", letter["id"]))[
            "state"
        ] == "completed"


class TestUnits:
    def test_search_path(self):
        """What the mailbox server is given: this process's import directories, each
        once, without the current directory or anything that is not there."""
        dirs = search_path()
        assert pathlib.Path(pul.__file__).resolve().parent.parent in [
            pathlib.Path(d) for d in dirs
        ]
        assert len(dirs) == len(set(dirs))
        assert all(
            pathlib.Path(d).is_absolute() and pathlib.Path(d).is_dir() for d in dirs
        )

    def test_classify(self):
        assert prompts.classify("CLEAN") == "CLEAN"
        assert prompts.classify("CLEAN\nNEEDS_FIX x") == "NEEDS_FIX"
        assert prompts.classify("looks good") == "unclear"
        assert prompts.classify(None) == "unclear"

    def test_review_letter_drops_only_the_final_newline(self):
        letter = prompts.review_letter("diff --git a/x b/x\n@@ -1 +1 @@\n-a\n+b\n ", 2)
        assert letter.startswith("Review round 2.")
        assert letter.endswith("+b\n \n```"), "a blank context line is part of the hunk"

    def test_sendback_letter_is_verbatim(self):
        letter = prompts.sendback_letter(
            1, {"review_logic": "NEEDS_FIX\nx.py: inverted", "review_edge": None}
        )
        assert "1 of the reviews below say NEEDS_FIX" in letter
        assert "NEEDS_FIX\nx.py: inverted" in letter
        assert "## review_logic (NEEDS_FIX)" in letter
        assert "## review_edge\n(no reply)" in letter

    def test_config_defaults_and_validation(self, tmp_path):
        base = config.load(None)
        assert (base["max_rounds"], base["model"], base["items"]) == (3, "", "builtin")
        assert (base["run_budget_secs"], base["max_letters"]) == (0.0, 0)
        assert (base["plan_required"], base["acceptance_required"]) == (False, False)
        assert [item["name"] for item in config.items_of(base)] == [
            "relevance",
            "tests",
            "scope",
            "logic",
            "edge",
            "api",
            "deps",
            "regression",
        ]
        path = tmp_path / "team.toml"
        path.write_text('[team]\nmax_rounds = 5\nmodel = "m"\n', encoding="utf-8")
        assert (config.load(path)["max_rounds"], config.load(path)["model"]) == (5, "m")
        assert config.load(path, model="other")["model"] == "other"
        assert config.load(path, model=None)["model"] == "m"
        timeouts = config.load(path, reviewer_timeout_secs=0.4, max_rounds="7")
        assert (
            timeouts["reviewer_timeout_secs"] == 0.4
        ), "a fraction of a second is kept"
        assert timeouts["max_rounds"] == 7
        for text in (
            "[team]\nbogus = 1\n",
            "[team]\nmin_reviews = 99\n",
            "[team]\naddr = 'not an address'\n",
            "[team]\nmax_rounds = 0\n",
            "[team]\nwriter_timeout_secs = 0\n",
            "[team]\nrun_budget_secs = -1\n",
            "[team]\nplan_min_chars = 0\n",
            "[team]\nplan_required = 'yes'\n",
        ):
            path.write_text(text, encoding="utf-8")
            with pytest.raises(ValueError):
                config.load(path)

    def test_checks_from_a_file(self, tmp_path):
        checks = tmp_path / "checks.toml"
        checks.write_text(
            '[[items]]\nname = "Security"\nfocus = " Injection "\n', encoding="utf-8"
        )
        config_path = tmp_path / "team.toml"
        config_path.write_text('[team]\nitems = "checks.toml"\n', encoding="utf-8")
        assert config.items_of(config.load(config_path)) == [
            {"name": "security", "focus": "Injection"}
        ]

    def test_sanitize_items(self):
        items = sanitize_items(
            [
                {"name": "Edge Cases!", "focus": " edges "},
                {"name": "edge_cases", "focus": "y"},
            ],
            10,
        )
        assert [item["name"] for item in items] == ["edge_cases", "edge_cases_2"]
        with pytest.raises(ValueError):
            sanitize_items([{"name": "x", "focus": ""}], 10)
        with pytest.raises(ValueError):
            sanitize_items(BUILTIN_ITEMS, 3)

    def test_working_tree_copy_and_export(self, tmp_path):
        src = source(tmp_path)
        (src / "__pycache__").mkdir()
        (src / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"\x00")
        worktree = prepare(src, tmp_path / "worktree")
        assert not (worktree / "__pycache__").exists(), "caches are not copied"
        assert export_diff(worktree) == "", "a fresh copy holds no change"
        assert not (src / ".git").exists(), "the source is never touched"
        change(worktree, "a = 2\n")
        (worktree / "y.py").write_text("b = 1\n", encoding="utf-8")
        (worktree / "__pycache__").mkdir()
        (worktree / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"\x00")
        diff = export_diff(worktree)
        assert "-a = 1" in diff and "+a = 2" in diff
        assert "+++ b/y.py" in diff, "new files are part of the change"
        assert "pyc" not in diff, "caches the tests leave behind are not"

    def test_session_logging(self, tmp_path, monkeypatch):
        """A session's log gets what the mailbox server prints, unless the user has
        set RUST_LOG."""
        sessions = CodexSessions(cfg(), "127.0.0.1:4100", tmp_path, tmp_path)
        monkeypatch.delenv("RUST_LOG", raising=False)
        assert sessions.session_env()["RUST_LOG"] == RUST_LOG
        assert sessions.session_env()["PATH"] == os.environ["PATH"]
        monkeypatch.setenv("RUST_LOG", "debug")
        assert sessions.session_env()["RUST_LOG"] == "debug"

    def test_codex_command_binds_one_identity_for_one_call(self, tmp_path):
        sessions = CodexSessions(cfg(model="m"), "127.0.0.1:4100", tmp_path, tmp_path)
        cmd = sessions.command("review_logic", "PROMPT", read_only=True)
        assert cmd[:6] == [
            "codex",
            "exec",
            "--json",
            "--ephemeral",
            "--sandbox",
            "read-only",
        ]
        assert cmd[-3:] == ["-m", "m", "PROMPT"]
        overrides = server_overrides(sessions, "review_logic", read_only=True)
        assert "mcp_servers.pulsing-mailbox.required=true" in overrides
        # nobody can approve a tool call in a one-shot session
        assert (
            'mcp_servers.pulsing-mailbox.default_tools_approval_mode="approve"'
            in overrides
        )
        assert f"mcp_servers.{SERVER}.command={json.dumps(sys.executable)}" in overrides
        # the server process imports pulsing from where this process does
        named = next(
            o
            for o in overrides
            if o.startswith(f"mcp_servers.{SERVER}.env.PYTHONPATH=")
        )
        dirs = [
            pathlib.Path(d)
            for d in json.loads(named.split("=", 1)[1]).split(os.pathsep)
        ]
        assert pathlib.Path(pul.__file__).resolve().parent.parent in dirs
        assert set(server_overrides(sessions, "writer")) >= {named}
        args = next(o for o in overrides if o.startswith(f"mcp_servers.{SERVER}.args="))
        server = json.loads(args.split("=", 1)[1])
        assert server[:4] == ["-m", "pulsing.mailbox", "mcp", "--identity"]
        for flag, value in (
            ("--identity", "review_logic"),
            ("--seed", "127.0.0.1:4100"),
            ("--kind", "reviewer"),
        ):
            assert server[server.index(flag) + 1] == value
        writer = sessions.command("writer", "PROMPT", read_only=False)
        assert writer[5] == "workspace-write"
        args = next(
            writer[i + 1]
            for i, part in enumerate(writer)
            if part == "-c" and f"mcp_servers.{SERVER}.args=" in writer[i + 1]
        )
        server = json.loads(args.split("=", 1)[1])
        assert server[server.index("--identity") + 1] == "writer"
        assert server[server.index("--kind") + 1] == "worker"
        plain = CodexSessions(cfg(), "127.0.0.1:4100", tmp_path, tmp_path).command(
            "writer", "PROMPT", read_only=False
        )
        assert "-m" not in plain, "no model named: whatever Codex is configured with"
        assert plain[-1] == "PROMPT"

    def test_dry_run_script_makes_the_partial_then_the_final_change(self, tmp_path):
        (tmp_path / "intervals").mkdir()
        handle = types.SimpleNamespace(role="writer", nth=1, worktree=tmp_path)
        path = tmp_path / "intervals" / "merge.py"
        dry_run.script(handle)
        first = path.read_text(encoding="utf-8")
        assert "sorted(intervals)" in first and "ValueError" not in first
        handle.nth = 2
        dry_run.script(handle)
        assert "raise ValueError" in path.read_text(encoding="utf-8")
        assert dry_run.script(
            types.SimpleNamespace(role="review_logic", nth=1)
        ).startswith("NEEDS_FIX")
        assert (
            dry_run.script(types.SimpleNamespace(role="review_logic", nth=2)) == "CLEAN"
        )


class TestDryRun:
    @pytest.mark.asyncio
    async def test_the_bundled_task_without_a_model(self, tmp_path):
        """The whole command, with scripted workers: two rounds, then the acceptance
        tests pass on the change the team leaves behind."""
        bundled = __main__.TASK / "repo" / "intervals" / "merge.py"
        before = bundled.read_text(encoding="utf-8")
        args = argparse.Namespace(
            task=None,
            repo=None,
            task_file=None,
            config=None,
            out=str(tmp_path / "out"),
            model=None,
            addr=None,
            check=True,
            dry_run=True,
        )
        res = await __main__.run(args)
        assert (res["verdict"], res["rounds"], res["patches"]) == ("clean", 2, 2)
        first, second = res["round_log"]
        assert len(first["verdicts"]) == 8
        assert sum(1 for v in first["verdicts"].values() if v == "NEEDS_FIX") == 2
        assert all(v == "CLEAN" for v in second["verdicts"].values())
        assert (res["acceptance"]["passed"], res["acceptance"]["failed"]) == (7, 0)
        run_dir = pathlib.Path(res["run_dir"])
        assert (run_dir / "result.json").exists()
        assert not (run_dir / "plan.md").exists(), "planning is off by default"
        assert res["budget"]["letters"] > 0
        assert (
            (run_dir / "patch.diff")
            .read_text(encoding="utf-8")
            .startswith("diff --git")
        )
        left = run_dir / "worktree" / "intervals" / "merge.py"
        assert "raise ValueError" in left.read_text(encoding="utf-8")
        assert (
            bundled.read_text(encoding="utf-8") == before
        ), "the task is never changed"

    @pytest.mark.asyncio
    async def test_the_planning_gate_without_a_model(self, tmp_path):
        """The same command with plan_required: a scripted planner writes plan.md, the
        writer gets it, and the gate is visible in the ledger."""
        plan_toml = tmp_path / "plan.toml"
        plan_toml.write_text(
            "[team]\nplan_required = true\nplan_min_chars = 100\n", encoding="utf-8"
        )
        args = argparse.Namespace(
            task=None,
            repo=None,
            task_file=None,
            config=str(plan_toml),
            out=str(tmp_path / "out"),
            model=None,
            addr=None,
            check=True,
            dry_run=True,
        )
        res = await __main__.run(args)
        assert res["verdict"] == "clean"
        assert res["plan"]["chars"] >= 100
        run_dir = pathlib.Path(res["run_dir"])
        plan = (run_dir / "plan.md").read_text(encoding="utf-8")
        assert res["plan"]["sha"] == hashlib.sha256(plan.encode()).hexdigest()[:16]
        assert plan.strip() == dry_run.PLAN.strip()
        assert res["acceptance"]["passed"] == 7


class TestResume:
    @pytest.mark.asyncio
    async def test_a_run_continues_after_the_director_dies(self, tmp_path):
        """Kill the director while the reviewers hold their letters, then start a new one on
        the same run directory: the mailboxes come back from their journal and the run
        finishes, without a second copy of a letter that had already been delivered. A
        letter the dead worker had claimed stays processing until its lease would run out;
        the resumed run sends the successor that finishes the round, so each reviewer has
        at most the superseded letter plus the one that was answered."""

        def script(handle):
            if handle.role == "writer":
                (pathlib.Path(handle.worktree) / "intervals" / "merge.py").write_text(
                    dry_run.FINAL, encoding="utf-8"
                )
                return "done"
            return (0.25, "CLEAN")

        items = [{"name": "logic", "focus": "logic"}, {"name": "edge", "focus": "edge"}]
        await pul.init()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        worktree = run_dir / "worktree"
        prepare(__main__.TASK / "repo", worktree)
        state_path = run_dir / "state.json"
        mail = await TeamMail.start(run_dir)
        if not mail.durable:
            await pul.shutdown()
            pytest.skip("this pulsing build has no durable mailboxes")
        ledger = Ledger(run_dir)
        running = asyncio.create_task(
            director.run_team(
                mail,
                ScriptedSessions(worktree, script),
                cfg(max_rounds=1),
                "TASK",
                worktree,
                ledger,
                items,
                resume=None,
                state_path=state_path,
                mode="dry",
                log=lambda *_: None,
            )
        )
        for _ in range(500):
            if any(event[1] == "fanout" for event in ledger.events):
                break
            await asyncio.sleep(0.02)
        assert any(
            event[1] == "fanout" for event in ledger.events
        ), "the run never reached the review"
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        await (
            pul.shutdown()
        )  # the process dies: the mailboxes are gone, their journals remain

        await pul.init()  # the next process
        mail = await TeamMail.start(run_dir)
        assert mail.durable
        res = await director.run_team(
            mail,
            ScriptedSessions(worktree, script),
            cfg(max_rounds=1),
            "TASK",
            worktree,
            Ledger(run_dir),
            items,
            resume=run_state.read(state_path),
            state_path=state_path,
            mode="dry",
            log=lambda *_: None,
        )
        assert res["verdict"] == "clean"
        assert res["rounds"] == 1
        assert run_state.read(state_path)["phase"] == "done"
        for item in items:
            client = await MailboxClient.connect(f"review_{item['name']}")
            page = await client.inbox(limit=100)
            assert page["counts"]["completed"] >= 1
            assert page["counts"]["unread"] == 0
            assert len(page["items"]) <= 2
        await pul.shutdown()


PLAN = "1. Read x.py and change a.\n2. Verify the new value.\n" * 4


def acceptance_result(
    exit_code=0, passed=7, failed=0, errors=0, timed_out=False, tail="ok"
):
    return {
        "command": "pytest -q",
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "seconds": 0.1,
        "output_sha": "0" * 16,
        "output_tail": tail,
    }


def acceptance_script(*results):
    """A fake acceptance runner: each call takes the next result, the last one repeats."""
    calls = {"n": 0}

    async def runner(task_dir, worktree, cfg, *, timeout=None):
        result = results[min(calls["n"], len(results) - 1)]
        calls["n"] += 1
        return None if result is None else dict(result)

    return runner, calls


class TestPlanGate:
    @pytest.mark.asyncio
    async def test_a_plan_is_written_before_the_writer_starts(self, team, tmp_path):
        def script(handle):
            if handle.role == "planner":
                return PLAN
            if handle.role == "writer":
                change(handle.worktree, "a = 2\n")
                return "done"
            return "CLEAN"

        res, ledger, _ = await drive(
            team, tmp_path, script, plan_required=True, plan_min_chars=100
        )
        assert (res["verdict"], res["plan"]["chars"]) == ("clean", len(PLAN.strip()))
        artifact = (tmp_path / "run" / "plan.md").read_text(encoding="utf-8")
        assert artifact == PLAN.strip() + "\n"
        assert res["plan"]["sha"] == hashlib.sha256(artifact.encode()).hexdigest()[:16]
        assert await letters_to("writer") == [
            prompts.writer_letter("TASK", PLAN.strip())
        ]
        assert await letters_to("planner") == [prompts.plan_letter("TASK")]
        ops = [e["op"] for e in events(ledger) if e["ev"] == "op"]
        assert ops[:3] == ["team", "plan", "fanout"]

    @pytest.mark.asyncio
    async def test_no_plan_means_no_writer(self, team, tmp_path):
        def script(handle):
            return EMPTY if handle.role == "planner" else "CLEAN"

        res, ledger, _ = await drive(
            team, tmp_path, script, plan_required=True, plan_min_chars=10
        )
        assert res["verdict"] == "plan_missing"
        assert await letters_to("writer") == []
        assert [e for e in events(ledger) if e.get("op") == "plan_missing"]


class TestBudget:
    @pytest.mark.asyncio
    async def test_the_wall_clock_budget_stops_the_run(self, team, tmp_path):
        def script(handle):
            if handle.role == "writer":
                return (0.5, acting_writer(handle))
            return "CLEAN"

        res, ledger, _ = await drive(
            team,
            tmp_path,
            script,
            run_budget_secs=0.2,
            writer_timeout_secs=5.0,
        )
        assert res["verdict"] == "budget_exhausted"
        assert res["wall_s"] < 1.5
        assert res["budget"]["letters"] >= 1
        assert any(e.get("op") == "budget_exhausted" for e in events(ledger))

    @pytest.mark.asyncio
    async def test_the_letter_budget_stops_before_the_next_letter(self, team, tmp_path):
        res, _, _ = await drive(team, tmp_path, all_say("CLEAN"), max_letters=1)
        assert res["verdict"] == "budget_exhausted"
        assert res["budget"]["letters"] == 1
        assert await letters_to("writer") == ["TASK"]
        assert await letters_to("review_logic") == []


class TestAcceptanceGate:
    @pytest.mark.asyncio
    async def test_a_clean_round_needs_the_acceptance_command(self, team, tmp_path):
        runner, calls = acceptance_script(acceptance_result())
        res, ledger, _ = await drive(
            team, tmp_path, all_say("CLEAN"), acceptance_runner=runner
        )
        assert res["verdict"] == "clean"
        assert calls["n"] == 1
        assert res["acceptance"]["passed"] == 7
        assert res["round_log"][0]["acceptance"]["exit_code"] == 0
        assert any(e.get("op") == "acceptance" for e in events(ledger))

    @pytest.mark.asyncio
    async def test_a_failed_acceptance_sends_the_output_back(self, team, tmp_path):
        failed = acceptance_result(
            exit_code=1, passed=6, failed=1, tail="FAILED x.py: assert 1 == 2"
        )
        runner, calls = acceptance_script(failed, acceptance_result())
        res, _, _ = await drive(
            team,
            tmp_path,
            all_say("CLEAN"),
            acceptance_runner=runner,
            max_rounds=2,
        )
        assert (res["verdict"], res["rounds"]) == ("clean", 2)
        assert calls["n"] == 2
        writer = await letters_to("writer")
        assert len(writer) == 2
        assert "Acceptance check (round 1) exited 1" in writer[1]
        assert "assert 1 == 2" in writer[1]

    @pytest.mark.asyncio
    async def test_a_failed_acceptance_after_the_last_round_is_the_verdict(
        self, team, tmp_path
    ):
        failed = acceptance_result(exit_code=1, failed=1, tail="still failing")
        runner, calls = acceptance_script(failed)
        res, _, _ = await drive(
            team,
            tmp_path,
            all_say("CLEAN"),
            acceptance_runner=runner,
            max_rounds=2,
        )
        assert (res["verdict"], res["rounds"], calls["n"]) == (
            "acceptance_failed",
            2,
            2,
        )

    @pytest.mark.asyncio
    async def test_acceptance_required_without_a_check_is_a_failure(
        self, team, tmp_path
    ):
        async def nothing(task_dir, worktree, cfg, *, timeout=None):
            return None

        res, _, _ = await drive(
            team,
            tmp_path,
            all_say("CLEAN"),
            acceptance_runner=nothing,
            acceptance_required=True,
        )
        assert res["verdict"] == "acceptance_missing"


def test_the_plan_artifact_is_checked_against_its_hash(tmp_path):
    path = tmp_path / "plan.md"
    path.write_text("a plan\n", encoding="utf-8")
    plan = {"sha": hashlib.sha256(b"a plan\n").hexdigest()[:16], "path": "plan.md"}
    assert director._plan_text(tmp_path, plan) == "a plan\n"
    path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(director.WorkerFailed, match="changed"):
        director._plan_text(tmp_path, plan)
