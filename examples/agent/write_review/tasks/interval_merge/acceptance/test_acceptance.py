"""Acceptance tests for the interval-merge task.

They live outside the repository the writer changes, and are run on the result by:
``python -m write_review check --worktree <run>/worktree``
"""

import pytest

from intervals import merge_intervals


def test_result_does_not_depend_on_the_order_of_the_input():
    assert merge_intervals([(8, 10), (1, 3), (15, 18), (2, 6)]) == [
        (1, 6),
        (8, 10),
        (15, 18),
    ]


def test_a_zero_length_interval_is_kept():
    assert merge_intervals([(5, 5)]) == [(5, 5)]
    assert merge_intervals([(1, 3), (5, 5), (7, 9)]) == [(1, 3), (5, 5), (7, 9)]


def test_a_zero_length_interval_covered_by_another_is_merged():
    assert merge_intervals([(1, 10), (5, 5)]) == [(1, 10)]


def test_an_inverted_interval_raises_value_error():
    with pytest.raises(ValueError):
        merge_intervals([(7, 2)])
    with pytest.raises(ValueError):
        merge_intervals([(1, 3), (9, 4)])


def test_takes_any_iterable_including_a_generator():
    intervals = ((start, start + 1) for start in (5, 1, 3))
    assert merge_intervals(intervals) == [(1, 2), (3, 4), (5, 6)]


def test_returns_a_list_of_tuples():
    assert merge_intervals([[1, 4], [2, 3]]) == [(1, 4)]


def test_what_worked_before_still_works():
    assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [
        (1, 6),
        (8, 10),
        (15, 18),
    ]
    assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]
    assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]
    assert merge_intervals([]) == []
