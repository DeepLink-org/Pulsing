"""Team configuration: what the director drives, and where a model may be chosen.

Everything the director does step by step is fixed in code. A ``team.toml`` only sets
the numbers (rounds, timeouts) and the workers (which Codex, which model, which checks).
"""

from __future__ import annotations

import pathlib
import re

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

from .checklist import BUILTIN_ITEMS, sanitize_items

DEFAULTS = {
    "name": "write-review",
    # The Codex executable that runs every worker, and the model it is asked for. An
    # empty model means "whatever this Codex is configured with". Where a model is
    # served is Codex's own setting (model_providers in its config.toml), so any
    # provider Codex can talk to will do.
    "codex": "codex",
    "model": "",
    # Where the director's Pulsing node listens ("host:port"; port 0 picks a free one).
    # Workers join the mailboxes through it as their seed.
    "addr": "127.0.0.1:0",
    "max_rounds": 3,  # review rounds before the director gives up
    "writer_timeout_secs": 1800,  # hard cap for one writer round, reminders included
    "reviewer_timeout_secs": 600,  # a reviewer silent longer than this is "no reply"
    "min_reviews": 1,  # fewer replies than this and the round cannot be judged
    "items": "builtin",  # "builtin", or a path to a file of [[items]] name/focus
    "max_items": 8,
    "max_reminders": 2,  # reminders to the writer per run
    "settle_secs": 60,  # after a reply: how long the worker gets to finish its letter
    "poll_secs": 0.5,  # how often the director looks at its own mailbox
    # The whole run's budget. 0 means "no budget"; the director checks both before every
    # letter and cuts every wait to what is left.
    "run_budget_secs": 0.0,
    "max_letters": 0,
    # A planning gate: a planner writes a plan first, and the writer does not start
    # without it. Off by default; turn it on per team.
    "plan_required": False,
    "plan_min_chars": 200,
    # Acceptance is the arbiter: the task's own tests, or a command, run by code on the
    # writer's working tree. An empty command means <task>/acceptance, if it exists.
    "acceptance_command": "",
    "acceptance_timeout_secs": 900.0,
    "acceptance_required": False,
}
_INT_KEYS = (
    "max_rounds",
    "min_reviews",
    "max_items",
    "max_reminders",
    "max_letters",
    "plan_min_chars",
)
_FLOAT_KEYS = (
    "writer_timeout_secs",
    "reviewer_timeout_secs",
    "settle_secs",
    "poll_secs",
    "run_budget_secs",
    "acceptance_timeout_secs",
)


def load(path=None, **overrides):
    """Read team.toml over the defaults, apply `overrides` (None is ignored) and validate."""
    cfg = dict(DEFAULTS)
    base = pathlib.Path.cwd()
    if path is not None and pathlib.Path(path).exists():
        data = tomllib.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        data = data.get("team", {})
        unknown = set(data) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown [team] keys: {sorted(unknown)}")
        cfg.update(data)
        base = pathlib.Path(path).resolve().parent
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    for key in _INT_KEYS:
        cfg[key] = int(cfg[key])
    for key in _FLOAT_KEYS:  # timeouts may be fractions of a second
        cfg[key] = float(cfg[key])
    if not isinstance(cfg["codex"], str) or not cfg["codex"].strip():
        raise ValueError("codex must be the Codex executable")
    if not isinstance(cfg["model"], str):
        raise ValueError("model must be a model name, or empty")
    if not re.fullmatch(r"[A-Za-z0-9.:-]+", cfg["addr"]):
        raise ValueError("addr must be host:port")
    if cfg["max_rounds"] < 1 or cfg["max_items"] < 1:
        raise ValueError("max_rounds and max_items must be at least 1")
    if not 1 <= cfg["min_reviews"] <= cfg["max_items"]:
        raise ValueError("min_reviews must be between 1 and max_items")
    if cfg["max_reminders"] < 0:
        raise ValueError("max_reminders must not be negative")
    if (
        min(cfg["writer_timeout_secs"], cfg["reviewer_timeout_secs"], cfg["poll_secs"])
        <= 0
    ):
        raise ValueError("timeouts and poll_secs must be positive")
    if cfg["settle_secs"] < 0:
        raise ValueError("settle_secs must not be negative")
    if not isinstance(cfg["plan_required"], bool):
        raise ValueError("plan_required must be true or false")
    if not isinstance(cfg["acceptance_required"], bool):
        raise ValueError("acceptance_required must be true or false")
    if cfg["run_budget_secs"] < 0 or cfg["max_letters"] < 0:
        raise ValueError("run_budget_secs and max_letters must not be negative")
    if cfg["plan_min_chars"] < 1:
        raise ValueError("plan_min_chars must be at least 1")
    if cfg["acceptance_timeout_secs"] <= 0:
        raise ValueError("acceptance_timeout_secs must be positive")
    if not isinstance(cfg["acceptance_command"], str):
        raise ValueError("acceptance_command must be a string")
    cfg["_base"] = base
    return cfg


def items_of(cfg):
    """The review checks of this team: the built-in list, or a file of [[items]]."""
    spec = cfg["items"]
    if spec == "builtin":
        return sanitize_items(BUILTIN_ITEMS, cfg["max_items"])
    path = pathlib.Path(spec)
    if not path.is_absolute():
        path = cfg["_base"] / path
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return sanitize_items(data.get("items"), cfg["max_items"])
