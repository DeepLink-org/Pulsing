"""The director's budget: wall clock and letters, checked before the next thing starts.

It is deliberately two numbers, not a cost model. A run can be capped by time, by the
number of letters the director sends, or both; 0 means "no cap". The budget is checked
before a letter is sent and every wait is cut to what is left, so a slow worker cannot
run past the deadline and a model cannot be asked for "one more round" after the money
is gone.
"""

from __future__ import annotations

import time


class BudgetExhausted(RuntimeError):
    """The run reached its wall-clock or letter budget."""


class Budget:
    def __init__(self, wall_secs=0.0, max_letters=0, started=None):
        self.started = time.monotonic() if started is None else started
        self.wall_secs = float(wall_secs or 0)
        self.max_letters = int(max_letters or 0)
        self.letters = 0
        self.deadline = self.started + self.wall_secs if self.wall_secs > 0 else None

    def remaining(self):
        """Seconds left, or None when there is no wall-clock budget."""
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    def check(self):
        remaining = self.remaining()
        if remaining is not None and remaining <= 0:
            raise BudgetExhausted(f"wall-clock budget of {self.wall_secs:g}s is spent")

    def timeout(self, limit):
        """A wait's timeout, cut to what is left of the budget."""
        self.check()
        remaining = self.remaining()
        return limit if remaining is None else min(limit, remaining)

    def spend_letter(self):
        """Count one letter about to be sent, or refuse to send it."""
        self.check()
        if self.max_letters and self.letters >= self.max_letters:
            raise BudgetExhausted(f"letter budget of {self.max_letters} is spent")
        self.letters += 1

    def record(self):
        return {
            "wall_secs": self.wall_secs,
            "max_letters": self.max_letters,
            "letters": self.letters,
            "elapsed_s": round(time.monotonic() - self.started, 1),
        }
