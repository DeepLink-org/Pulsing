"""The director's mailbox, and the roles it creates for the team.

This is the public mailbox API of ``pulsing.mailbox``: the director's process hosts the
directory, and every worker has its own fixed identity, so the director knows every
address from the start. A session never needs another worker's address: it answers the
letter it was sent, and the reply finds the director through the thread.
"""

from __future__ import annotations

import pathlib
import time
import uuid

import pulsing as pul
from pulsing.mailbox import DIRECTORY_NAME, MailboxClient, MailboxDirectory

from .checklist import review_name

DIRECTOR = "director"
WRITER = "writer"
PLANNER = "planner"
PAGE = 100  # the largest page the inbox listing returns
DONE = ("completed", "failed")  # the two states a letter never leaves


class TeamMail:
    def __init__(self, directory):
        self.directory = directory
        self.client = None
        self.ledger = None  # set by the director for the run in progress
        self.budget = None  # set by the director; every letter is counted against it
        self.durable = False  # mailboxes journal their state under run_dir/mailboxes

    @classmethod
    async def start(cls, run_dir):
        """Host the mailbox directory on this node and open the director's mailbox.
        ``pul.init()`` must have been called first."""
        root = pathlib.Path(run_dir)
        log = root / "mail" / "director" / "mail-events.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        # Durable mailboxes need a library that knows mailbox_state_dir (the journal added
        # for exactly this). On an older library the team runs in memory, and --resume
        # refuses to start rather than pretend.
        try:
            directory = await MailboxDirectory.spawn(
                name=DIRECTORY_NAME,
                event_log=str(log),
                mailbox_state_dir=str(root / "mailboxes"),
            )
            durable = True
        except TypeError:
            directory = await MailboxDirectory.spawn(
                name=DIRECTORY_NAME, event_log=str(log)
            )
            durable = False
        mail = cls(directory)
        mail.durable = durable
        mail.client = await MailboxClient.connect(DIRECTOR, register_kind="router")
        return mail

    async def create_roles(self, items, plan=False):
        """A mailbox for the writer, the planner when there is a planning gate, and one
        per review check, the director being their parent."""
        await self.client.create_role(WRITER, "worker")
        if plan:
            await self.client.create_role(PLANNER, "worker")
        for item in items:
            await self.client.create_role(review_name(item), "reviewer")

    @property
    def seed(self):
        """The address workers join the network through."""
        return str(pul.get_system().addr)

    async def send(self, to, subject, body, thread_id, key=None):
        """Mail one letter and return its record. The call returns once the letter is in
        the recipient's mailbox; the time that takes is what the ledger records. With
        `key`, sending the same letter again returns the original instead of a second
        one: that is what makes a resumed run safe to repeat."""
        if self.budget is not None:
            self.budget.spend_letter()
        t0 = time.monotonic()
        message = await self.client.send(
            to, subject, body, key or uuid.uuid4().hex, thread_id
        )
        if self.ledger:
            self.ledger.mail(to, body, (time.monotonic() - t0) * 1000, subject=subject)
        return message

    async def state(self, role, message_id):
        """The state of one letter in `role`'s mailbox: unread, read, processing, or done."""
        return (await self.client.status(role, message_id))["state"]

    async def lease(self, role, message_id):
        """When the claim on a processing letter runs out (wall-clock seconds). A
        resumed run waits for it before asking a worker to claim the letter again."""
        return (await self.client.status(role, message_id)).get("lease_until")

    async def replies(self, role, thread_id=None, since=0.0):
        """The letters `role` sent to the director, oldest first, with bodies. Only those
        of one thread, and those delivered at or after `since` (wall-clock seconds)."""
        found, offset = [], 0
        while True:
            page = await self.client.inbox(limit=PAGE, offset=offset)
            for item in page["items"]:
                if item["sender"] != role or item["created_at"] < since:
                    continue
                if thread_id is not None and item["thread_id"] != thread_id:
                    continue
                found.append(await self.client.read(item["id"]))
            if len(page["items"]) < PAGE:
                break
            offset += PAGE
        found.sort(key=lambda letter: letter["created_at"])
        return found

    async def replies_to(self, role, letter_id, thread_id=None):
        """The replies addressed to one letter, oldest first (a worker may answer the
        same letter twice; the last one counts)."""
        found = await self.replies(role, thread_id, since=0.0)
        return [letter for letter in found if letter.get("in_reply_to") == letter_id]

    async def latest_reply(self, role, thread_id=None, since=0.0):
        letters = await self.replies(role, thread_id, since)
        return letters[-1] if letters else None
