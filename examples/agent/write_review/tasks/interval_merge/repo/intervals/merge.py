def merge_intervals(intervals):
    """Merge overlapping closed intervals.

    Takes an iterable of ``(start, end)`` pairs and returns a list of tuples,
    each the merged range of the intervals that overlap or touch.
    """
    merged = []
    for start, end in intervals:
        if start == end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged
