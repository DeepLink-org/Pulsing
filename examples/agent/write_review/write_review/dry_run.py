"""A model-free run of the bundled task.

The workers follow a script, so the run needs neither a model nor Codex; the mailboxes,
the letters, the review rounds, the exported change and the acceptance tests are real.
It shows the plumbing in a minute, and it is what the tests are built on.
"""

from __future__ import annotations

DOC = '    """Merge overlapping closed intervals.\n\n    Takes an iterable of ``(start, end)`` pairs and returns a list of tuples,\n    each the merged range of the intervals that overlap or touch.\n    """\n'

# Round 1: the writer sorts the input and keeps zero-length intervals, but still
# accepts an inverted one.
PARTIAL = (
    "def merge_intervals(intervals):\n" + DOC + "    merged = []\n"
    "    for start, end in sorted(intervals):\n"
    "        if merged and start <= merged[-1][1]:\n"
    "            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))\n"
    "        else:\n"
    "            merged.append((start, end))\n"
    "    return merged\n"
)

# Round 2: after the send-back, the writer rejects inverted intervals.
FINAL = (
    "def merge_intervals(intervals):\n" + DOC + "    merged = []\n"
    "    for start, end in sorted(intervals):\n"
    "        if start > end:\n"
    '            raise ValueError(f"inverted interval: ({start}, {end})")\n'
    "        if merged and start <= merged[-1][1]:\n"
    "            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))\n"
    "        else:\n"
    "            merged.append((start, end))\n"
    "    return merged\n"
)

ROUND_ONE = {
    "review_logic": (
        "NEEDS_FIX\nintervals/merge.py: an inverted interval such as (7, 2) is still "
        "accepted and lands in the result; the task requires ValueError."
    ),
    "review_edge": (
        "NEEDS_FIX\nintervals/merge.py: the error path the task asks for is missing: an "
        "inverted interval such as (9, 4) must raise ValueError."
    ),
}

PLAN = (
    "1. Read intervals/merge.py and the task in TASK.md.\n"
    "2. Sort the input so the result does not depend on the order of the intervals.\n"
    "3. Merge overlapping and touching ranges, keeping a zero-length interval.\n"
    "4. Reject an inverted interval such as (7, 2) with ValueError, as the task asks.\n"
    "5. Run the project's tests and the acceptance command on the working tree.\n"
)


def script(handle):
    """What each scripted worker does with its letter."""

    def write(text):
        path = handle.worktree / "intervals" / "merge.py"
        path.write_text(text, encoding="utf-8")

    if handle.role == "planner":
        return PLAN
    if handle.role == "writer":
        if handle.nth == 1:
            write(PARTIAL)
            return "Sorted the input and kept zero-length intervals."
        write(FINAL)
        return "Inverted intervals now raise ValueError."
    if handle.nth == 1:  # the first round reviews the partial change
        return ROUND_ONE.get(handle.role, "CLEAN")
    return "CLEAN"
