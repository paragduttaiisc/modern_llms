from scheduler.intervals import free_slots, merge, overlaps, total_minutes


def test_overlaps():
    assert overlaps((0, 10), (5, 15))
    assert not overlaps((0, 10), (10, 20))


def test_merge():
    assert merge([(5, 8), (1, 3), (2, 4), (8, 9)]) == [(1, 4), (5, 9)]
    assert merge([]) == []


def test_free_slots():
    busy = [(60, 120), (100, 180), (300, 360)]
    assert free_slots(busy, 0, 480) == [(0, 60), (180, 300), (360, 480)]
    assert free_slots(busy, 0, 480, min_length=100) == [(180, 300), (360, 480)]
    assert free_slots([], 10, 20) == [(10, 20)]


def test_total():
    assert total_minutes([(0, 30), (20, 40), (50, 60)]) == 50
