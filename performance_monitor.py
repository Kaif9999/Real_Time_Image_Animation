import time
import psutil
import torch
from contextlib import contextmanager
from typing import Dict, Optional

class PerformanceMonitor:
    def __init__(self):
        self.metrics = {}
        self.start_times = {}

    def start_timer(self, name: str):
        self.start_times[name] = time.time()

    def stop_timer(self, name: str) -> float:
        if name not in self.start_times:
            raise ValueError(f"Timer '{name}' was not started")

        elapsed = time.time() - self.start_times[name]
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append(elapsed)

        del self.start_times[name]
        return elapsed

    @contextmanager
    def measure(self, name: str):
        self.start_timer(name)
        try:
            yield
        finally:
            self.stop_timer(name)

    def get_average(self, name: str) -> Optional[float]:
        if name not in self.metrics or not self.metrics[name]:
            return None
        return sum(self.metrics[name]) / len(self.metrics[name])

    def get_total(self, name: str) -> Optional[float]:
        if name not in self.metrics:
            return None
        return sum(self.metrics[name])

    def get_system_metrics(self) -> Dict[str, float]:
        metrics = {
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_available_mb': psutil.virtual_memory().available / (1024 * 1024)
        }

        if torch.cuda.is_available():
            metrics['gpu_memory_allocated_mb'] = torch.cuda.memory_allocated() / (1024 * 1024)
            metrics['gpu_memory_reserved_mb'] = torch.cuda.memory_reserved() / (1024 * 1024)

        return metrics

    def print_summary(self):
        print("\nPerformance Summary:")
        print("-" * 60)

        for name, times in self.metrics.items():
            avg_time = sum(times) / len(times)
            total_time = sum(times)
            count = len(times)

            print(f"{name}:")
            print(f"  Count: {count}")
            print(f"  Average: {avg_time:.4f}s")
            print(f"  Total: {total_time:.4f}s")
            print(f"  Min: {min(times):.4f}s")
            print(f"  Max: {max(times):.4f}s")
            print()

        system_metrics = self.get_system_metrics()
        print("System Metrics:")
        for key, value in system_metrics.items():
            print(f"  {key}: {value:.2f}")

    def reset(self):
        self.metrics.clear()
        self.start_times.clear()

    def get_fps(self, name: str) -> Optional[float]:
        if name not in self.metrics or not self.metrics[name]:
            return None
        avg_time = sum(self.metrics[name]) / len(self.metrics[name])
        if avg_time == 0:
            return None
        return 1.0 / avg_time
