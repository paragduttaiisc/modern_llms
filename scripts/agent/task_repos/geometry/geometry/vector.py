import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Vec:
    x: float
    y: float

    def __add__(self, other: "Vec") -> "Vec":
        return Vec(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec") -> "Vec":
        return Vec(self.x - other.x, self.y - other.y)

    def scale(self, k: float) -> "Vec":
        return Vec(self.x * k, self.y * k)

    def dot(self, other: "Vec") -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: "Vec") -> float:
        return self.x * other.y - self.y * other.x

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec":
        n = self.length()
        if n == 0:
            raise ValueError("cannot normalize the zero vector")
        return Vec(self.x / n, self.y / n)


def distance(a: Vec, b: Vec) -> float:
    return (a - b).length()


def angle_between(a: Vec, b: Vec) -> float:
    """Angle in degrees, 0..180."""
    cos = a.dot(b) / (a.length() * b.length())
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))
