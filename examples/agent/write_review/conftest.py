"""Test setup of the write-review example.

From the repository root: ``python -m pytest examples/agent/write_review -q``. The tests
use the published mailbox API of ``pulsing.mailbox`` and need no model and no Codex.
"""

import os
import pathlib
import sys

# The bundled task carries tests of its own; they run against a working tree of a run,
# not as part of this example. Run directories are not tests either.
collect_ignore = ["tasks", "runs"]

os.environ.setdefault("PULSING_TRACING", "0")
os.environ.setdefault("PULSING_PROBING_AUTO_TRACING", "0")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
