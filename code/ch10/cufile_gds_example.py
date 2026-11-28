#!/usr/bin/env python3
"""Measure host-staged and cuFile reads on a GDS-capable Linux mount.

Both paths read the same file with O_DIRECT and write the same number of
bytes to a CUDA buffer. Each path is warmed and verified independently.
Allocation, registration, warmup and verification are outside the measured
interval. TMPDIR selects the mount for the test file.
"""

from __future__ import annotations

from contextlib import contextmanager
import errno
import hashlib
import mmap
import os
from pathlib import Path
import tempfile
import time

import numpy as np

try:
    import torch
except ImportError:
    torch = None

try:
    from cuda.bindings import cufile
except ImportError:
    cufile = None


class CuFileError(RuntimeError):
    """A cuFile operation or its output verification failed."""


class GDSUnavailable(CuFileError):
    """The direct storage route cannot run on the current configuration."""


def _require_complete_transfer(transferred: int, expected: int, operation: str) -> None:
    if transferred != expected:
        raise CuFileError(f"{operation} transferred {transferred} of {expected} bytes")


def _resolve_num_bytes(filepath: str | Path, num_bytes: int | None) -> int:
    file_size = os.path.getsize(filepath)
    if num_bytes is None:
        return file_size
    if num_bytes <= 0:
        raise ValueError("num_bytes must be positive")
    if num_bytes > file_size:
        raise ValueError(
            f"num_bytes ({num_bytes}) exceeds the input file size ({file_size})"
        )
    return num_bytes


def _file_digest(filepath: str | Path, num_bytes: int | None = None) -> bytes:
    remaining = _resolve_num_bytes(filepath, num_bytes)
    digest = hashlib.sha256()
    with open(filepath, "rb") as source:
        while remaining:
            block = source.read(min(remaining, 1024 * 1024))
            if not block:
                raise CuFileError("The input file ended before the requested prefix")
            digest.update(block)
            remaining -= len(block)
    return digest.digest()


def _tensor_digest(buffer: torch.Tensor) -> bytes:
    return hashlib.sha256(buffer.detach().reshape(-1).view(torch.uint8).cpu().numpy()).digest()


def _verify_read(output: torch.Tensor, expected_digest: bytes) -> None:
    if _tensor_digest(output) != expected_digest:
        raise CuFileError("The complete GPU buffer differs from the input file")


def _poison_warmup_bytes(buffer: torch.Tensor) -> None:
    """Replace every warmup byte with a value guaranteed to differ from it."""
    buffer.bitwise_not_()


def _timing(size: int, seconds: float) -> tuple[float, float]:
    return size / seconds / 1e9, seconds * 1000


_DIRECT_IO_UNAVAILABLE_ERRNOS = {
    errno.EINVAL,
    errno.EOPNOTSUPP,
    errno.ENOTSUP,
}


def _raise_if_direct_io_unavailable(
    exc: OSError,
    filepath: str | Path,
    operation: str,
) -> None:
    if exc.errno in _DIRECT_IO_UNAVAILABLE_ERRNOS:
        raise GDSUnavailable(
            f"O_DIRECT {operation} is unavailable for '{filepath}': {exc.strerror or exc}"
        ) from exc


def _open_direct(filepath: str | Path, flags: int, mode: int | None = None) -> int:
    if not hasattr(os, "O_DIRECT"):
        raise GDSUnavailable("This platform does not expose O_DIRECT")
    try:
        if mode is None:
            return os.open(filepath, flags | os.O_DIRECT)
        return os.open(filepath, flags | os.O_DIRECT, mode)
    except OSError as exc:
        _raise_if_direct_io_unavailable(exc, filepath, "open")
        raise


def _readv_direct(fd: int, buffer: mmap.mmap, filepath: str | Path) -> int:
    try:
        return os.readv(fd, [buffer])
    except OSError as exc:
        _raise_if_direct_io_unavailable(exc, filepath, "read")
        raise


def _prefault_host_buffer(buffer: mmap.mmap, size: int) -> None:
    """Materialize every host page before either measured transfer."""
    for offset in range(0, size, mmap.PAGESIZE):
        buffer[offset] = 0
    if size:
        buffer[size - 1] = 0


class GPUDirectStorageDemo:
    """Read a file through either path and validate the bytes in GPU memory."""

    def __init__(self, use_gds: bool = True):
        self.use_gds = use_gds
        self.driver_initialized = False

    def require_direct_gds(self) -> None:
        """Require an effective direct cuFile route without compatibility I/O."""
        if not self.use_gds:
            raise GDSUnavailable("The cuFile path is disabled")
        if cufile is None:
            raise GDSUnavailable("cuda.bindings.cufile is unavailable")
        if not self.driver_initialized:
            try:
                cufile.driver_open()
            except cufile.cuFileError as exc:
                if exc.status == cufile.OpError.PLATFORM_NOT_SUPPORTED:
                    raise GDSUnavailable(str(exc)) from exc
                raise
            self.driver_initialized = True
        config = cufile.BoolConfigParameter
        if any(cufile.get_parameter_bool(option) for option in (
            config.PROPERTIES_ALLOW_COMPAT_MODE, config.FORCE_COMPAT_MODE,
        )):
            raise GDSUnavailable("The effective cuFile configuration allows CPU compatibility I/O")

    @contextmanager
    def _file_handle(self, fd: int):
        descriptor = cufile.Descr()
        descriptor.type = cufile.FileHandleType.OPAQUE_FD
        descriptor.handle.fd = fd
        try:
            handle = cufile.handle_register(descriptor.ptr)
        except cufile.cuFileError as exc:
            if exc.status in {
                cufile.OpError.DEVICE_NOT_SUPPORTED,
                cufile.OpError.IO_NOT_SUPPORTED,
                cufile.OpError.PLATFORM_NOT_SUPPORTED,
            }:
                raise GDSUnavailable(str(exc)) from exc
            raise
        try:
            yield handle
        finally:
            cufile.handle_deregister(handle)

    def create_test_file(self, size_mb: int = 256) -> str:
        """Create a seeded, non-sparse file and flush it before either read."""
        if size_mb <= 0:
            raise ValueError("size_mb must be positive")
        generator = np.random.default_rng(0)
        with tempfile.NamedTemporaryFile(prefix="cufile_test_", delete=False) as output:
            path = Path(output.name)
            try:
                for _ in range(size_mb):
                    block = generator.integers(0, 256, 1024 * 1024, dtype=np.uint8)
                    output.write(block.tobytes())
                output.flush()
                os.fsync(output.fileno())
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return str(path)

    def _read_traditional(self, filepath: str, device: int) -> tuple[torch.Tensor, float]:
        size = os.path.getsize(filepath)
        cuda_device = torch.device("cuda", device)
        target = torch.empty(size, dtype=torch.uint8, device=cuda_device)
        fd = _open_direct(filepath, os.O_RDONLY)
        try:
            with mmap.mmap(-1, size) as aligned_host_buffer:
                _prefault_host_buffer(aligned_host_buffer, size)
                host_tensor = torch.frombuffer(aligned_host_buffer, dtype=torch.uint8)
                try:
                    warmup_count = _readv_direct(fd, aligned_host_buffer, filepath)
                    if warmup_count == size:
                        target.copy_(host_tensor)
                    torch.cuda.synchronize(cuda_device)
                    _require_complete_transfer(warmup_count, size, "POSIX warmup read")
                    os.lseek(fd, 0, os.SEEK_SET)
                    _poison_warmup_bytes(host_tensor)
                    _poison_warmup_bytes(target)

                    torch.cuda.synchronize(cuda_device)
                    start = time.perf_counter()
                    count = _readv_direct(fd, aligned_host_buffer, filepath)
                    if count == size:
                        target.copy_(host_tensor)
                    torch.cuda.synchronize(cuda_device)
                    elapsed = time.perf_counter() - start
                    _require_complete_transfer(count, size, "POSIX read")
                    return target, elapsed
                finally:
                    del host_tensor
        finally:
            os.close(fd)

    def _read_gds(
        self,
        filepath: str,
        device: int,
        num_bytes: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        size = _resolve_num_bytes(filepath, num_bytes)
        cuda_device = torch.device("cuda", device)
        with torch.cuda.device(cuda_device):
            self.require_direct_gds()
            target = torch.empty(size, dtype=torch.uint8, device=cuda_device)
            fd = _open_direct(filepath, os.O_RDONLY)
            try:
                with self._file_handle(fd) as handle:
                    warmup_count = cufile.read(handle, target.data_ptr(), size, 0, 0)
                    torch.cuda.synchronize(cuda_device)
                    _require_complete_transfer(warmup_count, size, "cuFile warmup read")
                    _poison_warmup_bytes(target)

                    torch.cuda.synchronize(cuda_device)
                    start = time.perf_counter()
                    count = cufile.read(handle, target.data_ptr(), size, 0, 0)
                    torch.cuda.synchronize(cuda_device)
                    elapsed = time.perf_counter() - start
                    _require_complete_transfer(count, size, "cuFile read")
                    return target, elapsed
            finally:
                os.close(fd)

    def read_traditional(self, filepath: str, device: int = 0) -> tuple[float, float]:
        output, elapsed = self._read_traditional(filepath, device)
        _verify_read(output, _file_digest(filepath))
        return _timing(output.numel(), elapsed)

    def read_gds(
        self,
        filepath: str,
        device: int = 0,
        num_bytes: int | None = None,
    ) -> tuple[float, float]:
        """Read and verify the whole file or an exact requested prefix."""
        output, elapsed = self._read_gds(filepath, device, num_bytes)
        _verify_read(output, _file_digest(filepath, num_bytes))
        return _timing(output.numel(), elapsed)

    def write_gds(self, filepath: str, data: torch.Tensor) -> tuple[float, float]:
        """Write the full CUDA tensor and verify it before replacing the destination."""
        if not data.is_cuda or not data.is_contiguous():
            raise ValueError("cuFile write requires a contiguous CUDA tensor")
        destination = Path(filepath)
        size = data.numel() * data.element_size()
        with torch.cuda.device(data.device):
            self.require_direct_gds()
            with tempfile.TemporaryDirectory(dir=destination.parent) as workdir:
                temporary = Path(workdir) / "write.bin"
                fd = _open_direct(temporary, os.O_WRONLY | os.O_CREAT, 0o600)
                try:
                    with self._file_handle(fd) as handle:
                        torch.cuda.synchronize(data.device)
                        start = time.perf_counter()
                        count = cufile.write(handle, data.data_ptr(), size, 0, 0)
                        torch.cuda.synchronize(data.device)
                        elapsed = time.perf_counter() - start
                        _require_complete_transfer(count, size, "cuFile write")
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if _tensor_digest(data) != _file_digest(temporary):
                    raise CuFileError("The file differs from the complete GPU source buffer")
                temporary.replace(destination)
        return _timing(size, elapsed)

    def benchmark_comparison(self, size_mb: int = 256) -> dict:
        """Return separate verified measurements without a fixed-order ratio."""
        filepath = self.create_test_file(size_mb)
        try:
            expected_digest = _file_digest(filepath)
            results = {"traditional": None, "gds": None}

            try:
                baseline, baseline_elapsed = self._read_traditional(filepath, 0)
            except GDSUnavailable as exc:
                results["traditional_unavailable_reason"] = str(exc)
            else:
                _verify_read(baseline, expected_digest)
                throughput, latency = _timing(baseline.numel(), baseline_elapsed)
                results["traditional"] = {
                    "throughput_gbps": throughput,
                    "latency_ms": latency,
                    "verified_bytes": baseline.numel(),
                }

            try:
                direct, direct_elapsed = self._read_gds(filepath, 0)
            except GDSUnavailable as exc:
                results["gds_unavailable_reason"] = str(exc)
            else:
                _verify_read(direct, expected_digest)
                gds_throughput, gds_latency = _timing(direct.numel(), direct_elapsed)
                results["gds"] = {
                    "throughput_gbps": gds_throughput,
                    "latency_ms": gds_latency,
                    "verified_bytes": direct.numel(),
                }
            return results
        finally:
            Path(filepath).unlink()

    def print_results(self, results: dict) -> None:
        for key, label in (("traditional", "Host-staged"), ("gds", "cuFile")):
            result = results[key]
            if result is not None:
                print(
                    f"{label} O_DIRECT read verified {result['verified_bytes']:,} bytes "
                    f"in {result['latency_ms']:.3f} ms ({result['throughput_gbps']:.3f} GB/s)"
                )
            else:
                reason = results[f"{key}_unavailable_reason"]
                print(f"{label} measurement unavailable. {reason}.")
        print("Measurements are reported independently. No fixed-order speedup is computed.")

    def cleanup(self) -> None:
        if self.driver_initialized:
            cufile.driver_close()
            self.driver_initialized = False


def main() -> None:
    if torch is None or not torch.cuda.is_available() or not hasattr(os, "O_DIRECT"):
        print("SKIPPED: The storage demo requires CUDA and O_DIRECT.")
        return

    print(f"Chapter 10 storage read on {torch.cuda.get_device_name(0)}")
    demo = GPUDirectStorageDemo()
    try:
        demo.print_results(demo.benchmark_comparison())
    finally:
        demo.cleanup()


if __name__ == "__main__":
    main()
