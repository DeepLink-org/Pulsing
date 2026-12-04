"""The director's checkpoint: the few facts a resumed run needs, written atomically.

The ledger is the record of what happened; this file is what the director reads to know
where it was. It is small, replaced as a whole at every phase change, and never the
source of truth for the letters. A crash before the replace leaves the previous
checkpoint intact, so a resumed run repeats at most the phase it was in — and repeating
is safe because every letter is sent with a deterministic idempotency key.
"""

from __future__ import annotations

import json
import os
import pathlib
import tempfile


class StateError(ValueError):
    pass


def read(path):
    path = pathlib.Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise StateError(f"cannot read run state {path}: {error}") from error
    if not isinstance(record, dict):
        raise StateError(f"run state {path} is not an object")
    return record


def write(path, record):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary = pathlib.Path(name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as sink:
            sink.write(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(temporary, path)  # the commit point
        temporary = None
    except (OSError, ValueError, TypeError) as error:
        raise StateError(f"cannot publish run state {path}: {error}") from error
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
