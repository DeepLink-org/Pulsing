# Interval merge

A small public task for a write-review team: three defects in a fifteen-line function,
each of a different kind, each stated in [`TASK.md`](TASK.md).

| Path | What it is |
|------|------------|
| `TASK.md` | The change request. It is the writer's first letter. |
| `repo/` | The repository at its base state, with the existing tests. |
| `acceptance/` | Tests the writer never sees; the director runs them on the result. |

The three defects:

1. The function assumes sorted input (logic).
2. It drops zero-length intervals (edge case).
3. It accepts an inverted interval instead of raising (error path).

The repository is copied for every run, so nothing here is changed by a run.

```bash
# without a model: the workers follow a script
python -m write_review run --dry-run --check

# with a model
python -m write_review run --check
```

To use a repository of your own: `--repo <path> --task-file <statement>`; the director
copies the repository and makes one baseline commit in the copy.
