from .shapes import Circle, Rect
from .vector import Vec, distance


def circles_overlap(a: Circle, b: Circle) -> bool:
    return distance(a.center, b.center) < a.radius + b.radius


def rects_overlap(a: Rect, b: Rect) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def circle_rect_overlap(c: Circle, r: Rect) -> bool:
    nearest = Vec(min(max(c.center.x, r.x0), r.x1), min(max(c.center.y, r.y0), r.y1))
    return distance(nearest, c.center) < c.radius


def bounding_box(points: list[Vec]) -> Rect:
    if not points:
        raise ValueError("no points")
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return Rect(min(xs), min(ys), max(xs), max(ys))
