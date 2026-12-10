import math

from .vector import Vec, distance


class Circle:
    def __init__(self, center: Vec, radius: float):
        if radius < 0:
            raise ValueError("radius must be non-negative")
        self.center = center
        self.radius = radius

    def area(self) -> float:
        return math.pi * self.radius ** 2

    def contains(self, p: Vec) -> bool:
        return distance(self.center, p) <= self.radius


class Rect:
    def __init__(self, x0: float, y0: float, x1: float, y1: float):
        self.x0, self.x1 = min(x0, x1), max(x0, x1)
        self.y0, self.y1 = min(y0, y1), max(y0, y1)

    def width(self) -> float:
        return self.x1 - self.x0

    def height(self) -> float:
        return self.y1 - self.y0

    def area(self) -> float:
        return self.width() * self.height()

    def contains(self, p: Vec) -> bool:
        return self.x0 <= p.x <= self.x1 and self.y0 <= p.y <= self.y1


def polygon_area(points: list[Vec]) -> float:
    """Shoelace formula; positive for any vertex order."""
    if len(points) < 3:
        return 0.0
    total = 0.0
    for i in range(len(points)):
        total += points[i].cross(points[(i + 1) % len(points)])
    return abs(total) / 2
