Interval = tuple[int, int]      # [start, end) in minutes


def overlaps(a: Interval, b: Interval) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def merge(intervals: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def free_slots(busy: list[Interval], day_start: int, day_end: int, min_length: int = 1) -> list[Interval]:
    slots, t = [], day_start
    for start, end in merge(busy):
        if start - t >= min_length:
            slots.append((t, start))
        t = max(t, end)
    if day_end - t >= min_length:
        slots.append((t, day_end))
    return slots


def total_minutes(intervals: list[Interval]) -> int:
    return sum(end - start for start, end in merge(intervals))
