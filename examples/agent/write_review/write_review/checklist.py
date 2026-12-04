"""The review checks: what each reviewer looks at, one check per reviewer."""

from __future__ import annotations

import re

# The built-in checklist, in the order the reviewers are started. Every check is about
# the change itself; a missing new test is deliberately not a failure.
BUILTIN_ITEMS = [
    {
        "name": "relevance",
        "focus": (
            "Does the change actually solve the problem the task describes, instead "
            "of answering beside the point, fixing only the surface, or working around it?"
        ),
    },
    {
        "name": "tests",
        "focus": (
            "Does the change weaken, skip, delete or hard-code existing tests so that "
            "they stop checking anything?"
        ),
    },
    {
        "name": "scope",
        "focus": (
            "Does the change contain anything unrelated to the task: unrelated files, "
            "renames, reformatting, reordering, drive-by refactors?"
        ),
    },
    {
        "name": "logic",
        "focus": (
            "Read the change line by line: inverted conditions, wrong variables, wrong "
            "return values, off-by-one errors, obvious typos."
        ),
    },
    {
        "name": "edge",
        "focus": (
            "Edge cases: empty input, None, invalid types, single-item and duplicate "
            "input, input that is valid but unusual, error paths."
        ),
    },
    {
        "name": "api",
        "focus": (
            "Does it break existing behaviour: function signatures, default values, "
            "return types, exceptions raised, public interfaces?"
        ),
    },
    {
        "name": "deps",
        "focus": (
            "Does it add undeclared dependencies, unused imports, debug output (print, "
            "breakpoint), or large commented-out blocks?"
        ),
    },
    {
        "name": "regression",
        "focus": (
            "Possible regressions in existing behaviour; is there a smaller, safer "
            "change that achieves the same?"
        ),
    },
]


def sanitize_items(raw, max_items):
    """Validate a list of review checks: 1..max_items entries with a short name and a
    non-empty focus. Names are made unique. Raises ValueError."""
    items, seen = [], set()
    for it in raw or []:
        if not isinstance(it, dict):
            raise ValueError("item is not an object")
        name = re.sub(r"[^a-z0-9]+", "_", str(it.get("name", "")).strip().lower())
        name = name.strip("_")[:32]
        focus = str(it.get("focus", "")).strip()
        if not name or not focus:
            raise ValueError(f"item needs a name and a focus: {it!r:.80}")
        base, k = name, 2
        while name in seen:
            name = f"{base[:29]}_{k}"
            k += 1
        seen.add(name)
        items.append({"name": name, "focus": focus})
        if len(items) > max_items:
            raise ValueError(f"more than {max_items} items")
    if not items:
        raise ValueError("empty item list")
    return items


def review_name(item):
    """The mailbox identity of the reviewer that owns one check."""
    return f"review_{item['name']}"
