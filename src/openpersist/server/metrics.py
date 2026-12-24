"""Numbers about the running service, for whatever watches it."""

from collections import defaultdict

BUCKETS = (0.25, 0.5, 1, 2, 4, 8, 16, 32)  # seconds
Labels = tuple[tuple[str, str], ...]


class Metrics:
    def __init__(self):
        self.values: dict[tuple[str, Labels], float] = defaultdict(float)
        self.times: dict[tuple[str, Labels], list[float]] = {}

    def add(self, name: str, value: float = 1, **labels: str) -> None:
        self.values[name, tuple(sorted(labels.items()))] += value

    def time(self, name: str, seconds: float, **labels: str) -> None:
        """Keeps a count for each bucket, then the sum."""
        counts = self.times.setdefault((name, tuple(sorted(labels.items()))), [0.0] * (len(BUCKETS) + 2))
        for i, most in enumerate((*BUCKETS, float("inf"))):
            counts[i] += seconds <= most
        counts[-1] += seconds


metrics = Metrics()
