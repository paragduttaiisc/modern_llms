import math

import pytest

from geometry.vector import Vec, angle_between, distance


def test_arith():
    assert Vec(1, 2) + Vec(3, 4) == Vec(4, 6)
    assert Vec(1, 2) - Vec(3, 5) == Vec(-2, -3)
    assert Vec(1, -2).scale(3) == Vec(3, -6)


def test_products():
    assert Vec(1, 2).dot(Vec(3, 4)) == 11
    assert Vec(1, 0).cross(Vec(0, 1)) == 1
    assert Vec(0, 1).cross(Vec(1, 0)) == -1


def test_length():
    assert Vec(3, 4).length() == 5
    assert Vec(3, 4).normalized() == Vec(0.6, 0.8)
    with pytest.raises(ValueError):
        Vec(0, 0).normalized()


def test_distance_angle():
    assert distance(Vec(0, 0), Vec(6, 8)) == 10
    assert math.isclose(angle_between(Vec(1, 0), Vec(0, 2)), 90)
    assert math.isclose(angle_between(Vec(1, 0), Vec(-1, 0)), 180)
