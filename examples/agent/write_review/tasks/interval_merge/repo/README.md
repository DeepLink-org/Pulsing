# intervals

A tiny library with one function, `merge_intervals(intervals)`, which merges overlapping closed intervals.

```python
>>> from intervals import merge_intervals
>>> merge_intervals([(1, 3), (2, 6), (8, 10)])
[(1, 6), (8, 10)]
```

Run the tests with `python -m pytest -q`.
