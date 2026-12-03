# Fix `merge_intervals`

`intervals/merge.py` contains `merge_intervals(intervals)`, which merges overlapping closed intervals. Three things about it are wrong:

1. **It assumes the input is sorted.** Merging must not depend on the order of the input, and the result must be sorted by start.
2. **It drops zero-length intervals** such as `(5, 5)`. A zero-length interval is kept, unless another interval covers it.
3. **It silently accepts an inverted interval** such as `(7, 2)`. It must raise `ValueError` instead.

What must stay as it is: the function takes any iterable of `(start, end)` pairs and returns a list of tuples; the signature is still `merge_intervals(intervals)`; intervals that touch, such as `(1, 3)` and `(3, 5)`, are merged, as before.

An acceptance test suite you do not see is run on the result. The existing tests in `tests/` must keep passing and must not be edited.
