"""Worker sessions: one session per piece of work, bound to a mailbox identity.

A session is started by the director when there is a letter for it, and ends by itself
when the worker is done. Nothing wakes a session that is not running, so nothing waits
for a model: the director starts the session it needs, and waits for a reply, for the
end of the session, or for a timeout, whichever comes first.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import pathlib
import sys
import uuid

from pulsing.mailbox import MailboxClient

SERVER = "pulsing-mailbox"  # the MCP server's name in Codex, for this one call
SERVER_KEY = f"mcp_servers.{SERVER}"
# Codex's own logging for a session: errors, and what the mailbox server prints. The
# server is a child of Codex and its stderr goes into Codex's log, not into the
# session's output; without this a server that fails to start leaves only "handshaking
# with MCP server failed" behind. Used only when RUST_LOG is not set already.
RUST_LOG = "error,codex_rmcp_client::stdio_server_launcher=info"


def search_path():
    """The directories this process imports from, to hand them to the mailbox server.

    The server is a separate process that Codex starts, and Codex does not pass this
    process's PYTHONPATH on. Started with the bare interpreter, the server then imports
    whatever copy of pulsing it finds first, or none, and the session dies before it
    begins with "handshaking with MCP server failed"."""
    seen, dirs = set(), []
    for entry in sys.path:
        if not entry or not os.path.isabs(entry) or entry in seen:
            continue
        if os.path.isdir(entry):
            seen.add(entry)
            dirs.append(entry)
    return dirs


class _Empty:
    def __repr__(self):
        return "EMPTY"


EMPTY = _Empty()  # a session that ends without a reply


class Session:
    """One worker session. `running` tells whether it is still going; `exit_code` is
    set once it has ended."""

    def __init__(self, role, tag):
        self.role = role
        self.tag = tag
        self.started = asyncio.get_running_loop().time()
        self.ended = None  # the moment the session stopped, once it has
        self.outcome = None  # filled in by the director
        self.letter_state = None  # the state of its letter when the session ended

    @property
    def running(self):
        raise NotImplementedError

    @property
    def exit_code(self):
        raise NotImplementedError

    @property
    def seconds(self):
        """How long the session ran. Fixed once it has stopped, so that a session
        recorded after a long round does not take the round's duration for its own."""
        now = self.ended or asyncio.get_running_loop().time()
        return round(now - self.started, 1)

    async def stop(self):
        """End the session if it is still going, and release what it holds."""
        raise NotImplementedError

    def record(self):
        record = {
            "role": self.role,
            "tag": self.tag,
            "outcome": self.outcome,
            "exit_code": self.exit_code,
            "seconds": self.seconds,
        }
        if self.letter_state is not None:
            record["letter"] = self.letter_state
        return record


class ProcessSession(Session):
    """A worker that is a process, started by `CodexSessions`."""

    def __init__(self, role, tag, proc, log):
        super().__init__(role, tag)
        self.proc = proc
        self.log = log

    @property
    def running(self):
        return self.proc.returncode is None

    @property
    def exit_code(self):
        return self.proc.returncode

    async def stop(self):
        if self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        if self.ended is None:
            self.ended = asyncio.get_running_loop().time()
        if not self.log.closed:
            self.log.close()


class TaskSession(Session):
    """A worker that is a task in this process: what the scripted sessions use."""

    def __init__(self, role, tag, task):
        super().__init__(role, tag)
        self.task = task

    @property
    def running(self):
        return not self.task.done()

    @property
    def exit_code(self):
        if not self.task.done():
            return None
        return 1 if self.task.cancelled() or self.task.exception() else 0

    async def stop(self):
        if not self.task.done():
            self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
        if self.ended is None:
            self.ended = asyncio.get_running_loop().time()


def server_command(python, role, seed, runtime_dir):
    """The mailbox MCP server of one worker: stdio, bound to the worker's identity,
    joined to the director's node through the seed. It is the documented entry point
    ``python -m pulsing.mailbox mcp``."""
    kind = "reviewer" if role.startswith("review_") else "worker"
    return [
        python,
        "-m",
        "pulsing.mailbox",
        "mcp",
        "--identity",
        role,
        "--seed",
        str(seed),
        "--kind",
        kind,
        "--runtime-dir",
        str(runtime_dir),
    ]


class CodexSessions:
    """Starts workers as ``codex exec`` sessions.

    The mailbox reaches a session through an MCP server that is added to Codex for this
    one call (``-c mcp_servers...``) and bound to the worker's identity; the user's Codex
    configuration is not touched. Which model answers is Codex's own setting, unless the
    team configuration names one.
    """

    def __init__(self, cfg, seed, run_dir, worktree):
        self.cfg = cfg
        self.seed = str(seed)
        self.worktree = pathlib.Path(worktree)
        self.runtime = pathlib.Path(run_dir) / "mail"
        self.logs = pathlib.Path(run_dir) / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.all = []

    def server_command(self, role):
        return server_command(sys.executable, role, self.seed, self.runtime / role)

    def server_env(self, role):
        """What the mailbox server's process needs in its environment, beyond what Codex
        passes on: where to import pulsing from, the same as this process."""
        env = {}
        dirs = search_path()
        if dirs:
            env["PYTHONPATH"] = os.pathsep.join(dirs)
        return env

    def command(self, role, prompt, *, read_only):
        """The command line of one session."""
        server = self.server_command(role)
        cmd = [
            self.cfg["codex"],
            "exec",
            "--json",
            "--ephemeral",
            "--sandbox",
            "read-only" if read_only else "workspace-write",
            "-c",
            f"mcp_servers.{SERVER}.command={json.dumps(server[0])}",
            "-c",
            f"mcp_servers.{SERVER}.args={json.dumps(server[1:])}",
        ]
        for key, value in sorted(self.server_env(role).items()):
            cmd += ["-c", f"mcp_servers.{SERVER}.env.{key}={json.dumps(value)}"]
        cmd += [
            "-c",
            # Nobody can answer a prompt in a one-shot session, and Codex asks before an
            # MCP tool runs unless the server says not to ("approve" is no prompt). The
            # mailbox tools are the worker's only way to its coordinator, and they reach
            # nothing else: the server is the one this command line starts.
            f'{SERVER_KEY}.default_tools_approval_mode="approve"',
            "-c",
            f"{SERVER_KEY}.required=true",
        ]
        if self.cfg["model"]:
            cmd += ["-m", self.cfg["model"]]
        return cmd + [prompt]

    def session_env(self):
        """The environment of a session: this process's, with Codex's logging set."""
        env = dict(os.environ)
        env.setdefault("RUST_LOG", RUST_LOG)
        return env

    async def start(self, role, prompt, *, read_only, tag):
        (self.runtime / role).mkdir(parents=True, exist_ok=True)
        cmd = self.command(role, prompt, read_only=read_only)
        log = open(self.logs / f"{tag}.log", "wb")
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.worktree),
                env=self.session_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
            )
        except BaseException:
            log.close()
            raise
        session = ProcessSession(role, tag, proc, log)
        self.all.append(session)
        return session

    async def stop_all(self):
        for session in self.all:
            await session.stop()


class Handle:
    """What a scripted worker may do: what a real worker is told to do."""

    def __init__(self, sessions, role, client, letter, claim, nth):
        self.sessions = sessions
        self.role = role
        self.client = client
        self.letter = letter
        self.claim = claim
        self.nth = nth  # the n-th session of this role in the run
        self.replied = False

    @property
    def worktree(self):
        return self.sessions.worktree

    async def reply(self, text):
        self.replied = True
        return await self.client.reply(self.letter["id"], text, uuid.uuid4().hex)

    async def finish(self, result=""):
        return await self.client.finish(
            self.letter["id"], self.claim["claim_token"], result=result
        )


class ScriptedSessions:
    """Sessions that follow a script instead of calling a model. Each one is a task in
    this process that uses the mailbox as a worker is told to: list, read, claim, reply,
    finish. For offline tests and for a model-free run of the bundled task.

    The script is called with a Handle and returns what the worker does: a str (reply
    with it), EMPTY (end without a reply), None (never answer), or (delay, any of these).
    A script may also be a coroutine function that drives the Handle itself; what it
    returns then counts the same way, except that None from a script that has already
    replied ends the session."""

    def __init__(self, worktree, script):
        self.worktree = pathlib.Path(worktree)
        self.script = script
        self.all = []
        self.count = {}

    async def start(self, role, prompt, *, read_only, tag):
        self.count[role] = self.count.get(role, 0) + 1
        task = asyncio.create_task(self._act(role, self.count[role]))
        session = TaskSession(role, tag, task)
        self.all.append(session)
        return session

    async def _act(self, role, nth):
        client = await MailboxClient.connect(role)
        while True:  # the session is started for a letter; wait until it has arrived
            inbox = await client.inbox(limit=100)
            todo = [
                item
                for item in inbox["items"]
                if item["state"] in ("unread", "read", "processing")
            ]
            if todo:
                break
            await asyncio.sleep(0.02)
        newest = max(todo, key=lambda item: item["created_at"])
        letter = await client.read(newest["id"])
        claim = await client.claim(letter["id"])
        handle = Handle(self, role, client, letter, claim, nth)
        action = self.script(handle)
        if inspect.isawaitable(action):
            action = await action
            if action is None and handle.replied:
                return  # the script did the talking itself
        if action is None:
            await asyncio.sleep(3600)
            return
        delay, content = action if isinstance(action, tuple) else (0, action)
        if delay:
            await asyncio.sleep(delay)
        if content is EMPTY:
            return
        await handle.reply(content)
        await handle.finish(content[:200])

    async def stop_all(self):
        for session in self.all:
            await session.stop()
