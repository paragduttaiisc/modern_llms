import heapq
from dataclasses import dataclass, field


@dataclass(order=True)
class Job:
    priority: int
    seq: int
    name: str = field(compare=False)
    minutes: int = field(compare=False, default=30)


class JobQueue:
    """Lower priority number runs first; ties run in insertion order."""

    def __init__(self):
        self._heap: list[Job] = []
        self._seq = 0

    def push(self, name: str, priority: int = 5, minutes: int = 30) -> None:
        if minutes <= 0:
            raise ValueError("minutes must be positive")
        heapq.heappush(self._heap, Job(priority, self._seq, name, minutes))
        self._seq += 1

    def pop(self) -> Job:
        if not self._heap:
            raise IndexError("queue is empty")
        return heapq.heappop(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def plan(self, start: int, end: int) -> list[tuple[str, int]]:
        """Pop jobs in order while they fit before `end`; returns (name, start minute)."""
        out, t = [], start
        while self._heap and t + self._heap[0].minutes <= end:
            job = self.pop()
            out.append((job.name, t))
            t += job.minutes
        return out
