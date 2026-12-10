import math

import pytest

from geometry.shapes import Circle, Rect, polygon_area
from geometry.vector import Vec


def test_circle():
    c = Circle(Vec(0, 0), 2)
    assert math.isclose(c.area(), 4 * math.pi)
    assert c.contains(Vec(2, 0))
    assert not c.contains(Vec(2, 1))
    with pytest.raises(ValueError):
        Circle(Vec(0, 0), -1)


def test_rect():
    r = Rect(4, 3, 1, 1)
    assert (r.x0, r.y0, r.x1, r.y1) == (1, 1, 4, 3)
    assert r.width() == 3 and r.height() == 2 and r.area() == 6
    assert r.contains(Vec(1, 3))
    assert not r.contains(Vec(0, 2))


def test_polygon_area():
    square = [Vec(0, 0), Vec(2, 0), Vec(2, 2), Vec(0, 2)]
    assert polygon_area(square) == 4
    assert polygon_area(square[::-1]) == 4
    assert polygon_area([Vec(0, 0), Vec(4, 0), Vec(0, 3)]) == 6
    assert polygon_area(square[:2]) == 0
