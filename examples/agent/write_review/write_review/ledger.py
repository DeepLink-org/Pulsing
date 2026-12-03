"""The director's ledger: one JSON object per line, in time order.

It is the director's own record of a run, in ``<run>/logs/events-director.jsonl``:
every letter it sent and received (with delivery time) and every step it took. The
mailboxes keep their own event log under ``<run>/mail/``; this one is written by the
coordinator, for it.
"""

from __future__ import annotations

import json
import pathlib
import time


class Ledger:
    def __init__(self, run_dir):
        self.path = pathlib.Path(run_dir) / "logs" / "events-director.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.events = []  # (ev, op or None, seconds) in order, for tests and timelines

    def emit(self, ev, **fields):
        event = {
            "t": round(time.monotonic() - self.t0, 3),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "ev": ev,
            **fields,
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.events.append((ev, fields.get("op"), event["t"]))

    def op(self, op, **fields):
        self.emit("op", op=op, **fields)

    def mail(self, to, body, delivery_ms=0.0, **fields):
        self.emit(
            "mail",
            **{
                "from": "director",
                "to": to,
                "bytes": len(body.encode("utf-8")),
                "delivery_ms": round(delivery_ms, 2),
                "body": body,
            },
            **fields,
        )

    def inbound(self, frm, body, **fields):
        self.emit(
            "inbound",
            **{
                "from": frm,
                "to": "director",
                "bytes": len(body.encode("utf-8")),
                "body": body,
            },
            **fields,
        )
