import pytest

from scheduler.queue import JobQueue


def test_order():
    q = JobQueue()
    q.push("low", priority=9)
    q.push("a", priority=1)
    q.push("b", priority=1)
    assert [q.pop().name for _ in range(3)] == ["a", "b", "low"]
    with pytest.raises(IndexError):
        q.pop()


def test_plan():
    q = JobQueue()
    q.push("x", 1, 60)
    q.push("y", 2, 45)
    q.push("z", 3, 30)
    assert q.plan(540, 650) == [("x", 540), ("y", 600)]
    assert len(q) == 1


def test_bad_minutes():
    with pytest.raises(ValueError):
        JobQueue().push("x", minutes=0)
