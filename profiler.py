from collections import defaultdict, deque
from contextlib import contextmanager
from statistics import fmean
from time import perf_counter


class FrameProfiler:
    """Collects short rolling timing windows for real-time pipeline stages."""

    def __init__(self, enabled: bool = False, history: int = 240, report_every: float = 1.5):
        self.enabled = enabled
        self.report_every = report_every
        self.samples = defaultdict(lambda: deque(maxlen=history))
        self.last_report = perf_counter()

    @contextmanager
    def measure(self, stage: str):
        if not self.enabled:
            yield
            return

        started = perf_counter()
        try:
            yield
        finally:
            self.samples[stage].append((perf_counter() - started) * 1000.0)

    def add_sample(self, stage: str, elapsed_ms: float):
        if self.enabled:
            self.samples[stage].append(elapsed_ms)

    def maybe_report(self, fps: float, effect: str):
        if not self.enabled:
            return

        now = perf_counter()
        if now - self.last_report < self.report_every:
            return

        self.last_report = now
        metrics = []
        for stage, values in sorted(self.samples.items()):
            if not values:
                continue

            ordered = sorted(values)
            p95_index = min(len(ordered) - 1, int(len(ordered) * 0.95))
            metrics.append(f"{stage}={fmean(values):.1f}/{ordered[p95_index]:.1f}ms")

        suffix = "  ".join(metrics)
        print(f"[profile] effect={effect} fps={fps:.1f}  {suffix}")
