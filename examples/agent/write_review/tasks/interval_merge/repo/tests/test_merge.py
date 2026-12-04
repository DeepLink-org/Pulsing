from intervals import merge_intervals


def test_merges_overlapping_intervals():
    assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [
        (1, 6),
        (8, 10),
        (15, 18),
    ]


def test_merges_touching_intervals():
    assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]


def test_keeps_the_outer_of_a_nested_interval():
    assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]


def test_empty_input_gives_an_empty_result():
    assert merge_intervals([]) == []
