import pytest

from geometry.collide import bounding_box, circle_rect_overlap, circles_overlap, rects_overlap
from geometry.shapes import Circle, Rect
from geometry.vector import Vec


def test_circles():
    assert circles_overlap(Circle(Vec(0, 0), 1), Circle(Vec(1.5, 0), 1))
    assert not circles_overlap(Circle(Vec(0, 0), 1), Circle(Vec(2, 0), 1))


def test_rects():
    assert rects_overlap(Rect(0, 0, 2, 2), Rect(1, 1, 3, 3))
    assert not rects_overlap(Rect(0, 0, 1, 1), Rect(1, 0, 2, 1))
    assert not rects_overlap(Rect(0, 0, 1, 1), Rect(0, 2, 1, 3))


def test_circle_rect():
    assert circle_rect_overlap(Circle(Vec(3, 1), 1.5), Rect(0, 0, 2, 2))
    assert not circle_rect_overlap(Circle(Vec(4, 4), 1), Rect(0, 0, 2, 2))
    assert circle_rect_overlap(Circle(Vec(1, 1), 0.1), Rect(0, 0, 2, 2))


def test_bounding_box():
    b = bounding_box([Vec(1, 5), Vec(-2, 3), Vec(4, -1)])
    assert (b.x0, b.y0, b.x1, b.y1) == (-2, -1, 4, 5)
    with pytest.raises(ValueError):
        bounding_box([])
