"""A mailbox with a state directory comes back with its letters after a restart."""

from __future__ import annotations

import json

import pytest

import pulsing as pul
from pulsing.mailbox import DIRECTORY_NAME, Mailbox, MailboxClient, MailboxDirectory


def deliver(box, key="task-1", body="Do work", **kwargs):
    return box.deliver("router", "Task", body, key, **kwargs)


def test_letters_states_leases_and_tokens_come_back(tmp_path):
    state = tmp_path / "mailboxes"
    box = Mailbox("worker", state_dir=str(state))
    first = deliver(box, "task-1", "first")
    second = deliver(box, "task-2", "second")
    third = deliver(box, "task-3", "third")
    box.read_message(second["id"])
    claim = box.claim(first["id"])
    done = box.claim(third["id"])
    box.finish(third["id"], done["claim_token"], result="verified")

    again = Mailbox("worker", state_dir=str(state))
    assert again.inbox()["counts"] == {
        "unread": 0,
        "read": 1,
        "processing": 1,
        "completed": 1,
        "failed": 0,
    }
    assert again.read_message(second["id"])["body"] == "second"
    # The claim token and its lease came back, so the worker that held the letter can
    # still finish it; a token minted elsewhere does not match.
    with pytest.raises(ValueError, match="does not match"):
        again.finish(first["id"], "someone-else", result="hijacked")
    finished = again.finish(first["id"], claim["claim_token"], result="done")
    assert (finished["state"], finished["result"]) == ("completed", "done")


def test_idempotency_keys_come_back(tmp_path):
    state = tmp_path / "mailboxes"
    first = deliver(Mailbox("worker", state_dir=str(state)), "task-1")
    again = Mailbox("worker", state_dir=str(state))
    assert deliver(again, "task-1")["id"] == first["id"]
    assert again.inbox()["counts"]["unread"] == 1
    with pytest.raises(ValueError, match="different content"):
        again.deliver("router", "Task", "Changed", "task-1")


def test_a_half_written_last_line_is_dropped(tmp_path):
    state = tmp_path / "mailboxes"
    box = Mailbox("worker", state_dir=str(state))
    deliver(box)
    path = state / "worker.jsonl"
    with path.open("a", encoding="utf-8") as sink:
        sink.write(
            '{"version": 1, "row": {"id": "half'
        )  # a crash in the middle of a write

    again = Mailbox("worker", state_dir=str(state))
    assert again.inbox()["counts"]["unread"] == 1
    deliver(again, "task-2")
    assert len((state / "worker.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_the_journal_is_compacted_on_start(tmp_path):
    state = tmp_path / "mailboxes"
    box = Mailbox("worker", state_dir=str(state))
    mail = deliver(box)
    box.read_message(mail["id"])
    box.claim(mail["id"])
    assert len((state / "worker.jsonl").read_text(encoding="utf-8").splitlines()) == 3

    Mailbox("worker", state_dir=str(state))
    assert len((state / "worker.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_damage_in_the_middle_is_reported(tmp_path):
    state = tmp_path / "mailboxes"
    box = Mailbox("worker", state_dir=str(state))
    deliver(box, "task-1")
    deliver(box, "task-2")
    path = state / "worker.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], "{oops"] + lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        Mailbox("worker", state_dir=str(state))


def test_without_a_state_dir_nothing_is_written(tmp_path):
    deliver(Mailbox("worker"))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_the_directory_hands_the_state_dir_to_its_mailboxes(tmp_path):
    await pul.init()
    directory = await MailboxDirectory.spawn(
        name=DIRECTORY_NAME, mailbox_state_dir=str(tmp_path / "mailboxes")
    )
    await directory.register("worker", "worker")
    path = tmp_path / "mailboxes" / "worker.jsonl"
    assert path.exists()

    client = await MailboxClient.connect("worker")
    sent = await client.send("worker", "Task", "Do work", "key-1", "thread-1")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])["row"]
    assert (row["id"], row["body"]) == (sent["id"], "Do work")
