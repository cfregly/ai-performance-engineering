#!/usr/bin/env python3
"""Measure an in-memory data loader and its optional CUDA transfer."""

from __future__ import annotations

from itertools import islice
from statistics import fmean
import threading
import time

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, Dataset


class OptimizedDataset(Dataset):
    """Use the same tensors with a contiguous or shuffled row order."""

    def __init__(
        self,
        size: int = 10000,
        feature_dim: int = 1024,
        use_sequential_access: bool = True,
        *,
        source: OptimizedDataset | None = None,
    ):
        if source is None:
            self.data = torch.randn(size, feature_dim)
            self.labels = torch.randint(0, 10, (size,))
        else:
            self.data = source.data
            self.labels = source.labels
        self.size, self.feature_dim = self.data.shape
        self.use_sequential_access = use_sequential_access
        if use_sequential_access:
            self.indices = list(range(self.size))
        else:
            self.indices = np.random.default_rng(42).permutation(self.size).tolist()

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        real_idx = self.indices[idx]
        return self.data[real_idx], self.labels[real_idx]


class StorageIOMonitor:
    """Sample resource use while the loader runs."""

    def __init__(self) -> None:
        self.start_time = None
        self.end_time = None
        self.gpu_utilization = []
        self.cpu_utilization = []
        self.memory_usage = []
        self._stop = threading.Event()

    def start_monitoring(self) -> None:
        self.start_time = time.perf_counter()
        self.end_time = None
        self.gpu_utilization.clear()
        self.cpu_utilization.clear()
        self.memory_usage.clear()
        self._stop.clear()
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.start()

    def _monitor_loop(self) -> None:
        psutil.cpu_percent(interval=None)
        while not self._stop.wait(1.0):
            if torch.cuda.is_available():
                self.gpu_utilization.append(torch.cuda.utilization())
            self.cpu_utilization.append(psutil.cpu_percent(interval=None))
            self.memory_usage.append(psutil.virtual_memory().percent)

    def stop_monitoring(self) -> None:
        self.end_time = time.perf_counter()
        self._stop.set()
        self.monitor_thread.join()

    def get_metrics(self) -> dict[str, float | None]:
        return {
            "avg_gpu_utilization": fmean(self.gpu_utilization) if self.gpu_utilization else None,
            "avg_cpu_utilization": fmean(self.cpu_utilization) if self.cpu_utilization else None,
            "avg_memory_usage": fmean(self.memory_usage) if self.memory_usage else None,
            "peak_gpu_utilization": max(self.gpu_utilization, default=None),
            "peak_memory_usage": max(self.memory_usage, default=None),
        }


class OptimizedDataLoader:
    """Load batches in the dataset's selected order, optionally pinning memory."""

    def __init__(
        self,
        dataset: OptimizedDataset,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        prefetch_factor: int = 2,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.prefetch_factor = prefetch_factor
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            prefetch_factor=prefetch_factor if num_workers else None,
            persistent_workers=num_workers > 0,
            shuffle=False,
        )

    def benchmark_throughput(self, num_batches: int = 100) -> dict[str, float | None]:
        """Time loading and transfer with warm workers from the first requested row."""
        if num_batches <= 0 or len(self.dataset) == 0:
            raise ValueError("The throughput test requires batches and a nonempty dataset")
        cuda_available = torch.cuda.is_available()
        # Start persistent loader workers before timing. The measured pass
        # resets the iterator and checks the same requested rows in both arms.
        warmup_data, warmup_labels = next(iter(self.loader))
        if cuda_available:
            warmup_data.cuda(non_blocking=self.pin_memory)
            warmup_labels.cuda(non_blocking=self.pin_memory)
            torch.cuda.synchronize()
        monitor = StorageIOMonitor()
        monitor.start_monitoring()
        outputs = []
        try:
            if cuda_available:
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            for data, target in islice(self.loader, num_batches):
                if cuda_available:
                    data = data.cuda(non_blocking=self.pin_memory)
                    target = target.cuda(non_blocking=self.pin_memory)
                outputs.append((data, target))
            if cuda_available:
                torch.cuda.synchronize()
            end_time = time.perf_counter()
        finally:
            monitor.stop_monitoring()

        expected_count = min(len(self.dataset), num_batches * self.batch_size)
        selection = self.dataset.indices[:expected_count]
        actual_data = torch.cat([data.cpu() for data, _ in outputs])
        actual_labels = torch.cat([target.cpu() for _, target in outputs])
        torch.testing.assert_close(actual_data, self.dataset.data[selection], rtol=0, atol=0)
        torch.testing.assert_close(actual_labels, self.dataset.labels[selection], rtol=0, atol=0)
        elapsed_time = end_time - start_time
        return {
            **monitor.get_metrics(),
            "samples_per_second": expected_count / elapsed_time,
            "total_samples": expected_count,
            "elapsed_time": elapsed_time,
        }


def demonstrate_sequential_vs_random_access() -> None:
    """Measure the effect of row order on the same in-memory data."""
    print("=== In-memory Access Order With Warm Loader Workers ===")
    sequential = OptimizedDataset(size=1000, use_sequential_access=True)
    random = OptimizedDataset(use_sequential_access=False, source=sequential)
    rates = {}
    for name, dataset in (("Sequential", sequential), ("Random", random)):
        metrics = OptimizedDataLoader(dataset).benchmark_throughput(num_batches=50)
        rates[name] = metrics["samples_per_second"]
        print(f"{name}: {rates[name]:.2f} samples/s, {metrics['total_samples']} rows verified")
    print(f"Sequential-to-random throughput: {rates['Sequential'] / rates['Random']:.2f}x")


def demonstrate_worker_scaling() -> None:
    print("\n=== Worker Scaling ===")
    dataset = OptimizedDataset(size=2000)
    for workers in (1, 2, 4, 8):
        metrics = OptimizedDataLoader(dataset, num_workers=workers).benchmark_throughput(num_batches=30)
        print(f"{workers} workers: {metrics['samples_per_second']:.2f} samples/s")


def demonstrate_memory_optimization() -> None:
    print("\n=== Host Memory and Prefetch ===")
    dataset = OptimizedDataset(size=1000)
    for pin_memory, prefetch_factor in ((False, 1), (True, 1), (True, 2), (True, 4)):
        loader = OptimizedDataLoader(dataset, pin_memory=pin_memory, prefetch_factor=prefetch_factor)
        metrics = loader.benchmark_throughput(num_batches=20)
        print(
            f"Pinned host memory {pin_memory}, prefetch {prefetch_factor}: "
            f"{metrics['samples_per_second']:.2f} samples/s"
        )


def demonstrate_gpudirect_storage_concepts() -> None:
    print("\nGPUDirect Storage can read from a supported mount into GPU memory.")
    print("Run make -C ch10 test-gds for a verified file-read comparison.")


def demonstrate_storage_monitoring() -> None:
    print("\nFor disk tests, inspect iostat throughput alongside CPU and GPU utilization.")


def main() -> None:
    target = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Chapter 5 data loader on {target}")
    demonstrate_sequential_vs_random_access()
    demonstrate_worker_scaling()
    demonstrate_memory_optimization()
    demonstrate_gpudirect_storage_concepts()
    demonstrate_storage_monitoring()


if __name__ == "__main__":
    main()
