from contextlib import contextmanager, nullcontext
import ctypes
import errno
import mmap
from types import SimpleNamespace

import pytest
import torch

from ch10 import cufile_gds_example as storage


def test_measurements_check_each_complete_buffer_without_a_fixed_order_ratio(
    tmp_path,
    monkeypatch,
    capsys,
):
    filepath = tmp_path / "source.bin"
    actual = torch.arange(64, dtype=torch.uint8)
    filepath.write_bytes(actual.numpy().tobytes())
    demo = storage.GPUDirectStorageDemo()

    monkeypatch.setattr(demo, "create_test_file", lambda size_mb: str(filepath))
    monkeypatch.setattr(demo, "_read_traditional", lambda path, device: (actual, 2.0))

    corrupted = actual.clone()
    corrupted[-1] = 255
    monkeypatch.setattr(demo, "_read_gds", lambda path, device: (corrupted, 1.0))

    with pytest.raises(storage.CuFileError, match="complete GPU buffer"):
        demo.benchmark_comparison()
    assert not filepath.exists()

    filepath.write_bytes(actual.numpy().tobytes())
    monkeypatch.setattr(demo, "_read_gds", lambda path, device: (actual.clone(), 1.0))
    result = demo.benchmark_comparison()
    assert result["traditional"]["verified_bytes"] == result["gds"]["verified_bytes"] == 64
    assert "improvement" not in result

    demo.print_results(result)
    output = capsys.readouterr().out
    assert "Host-staged O_DIRECT read verified 64 bytes" in output
    assert "cuFile O_DIRECT read verified 64 bytes" in output
    assert "No fixed-order speedup is computed" in output
    assert "%" not in output


def test_compatibility_io_cannot_supply_the_direct_result(monkeypatch):
    calls = []
    config = SimpleNamespace(PROPERTIES_ALLOW_COMPAT_MODE=1, FORCE_COMPAT_MODE=2)
    bindings = SimpleNamespace(
        BoolConfigParameter=config,
        driver_open=lambda: calls.append("open"),
        driver_close=lambda: calls.append("close"),
        get_parameter_bool=lambda option: option == config.PROPERTIES_ALLOW_COMPAT_MODE,
    )
    monkeypatch.setattr(storage, "cufile", bindings)
    demo = storage.GPUDirectStorageDemo()

    try:
        with pytest.raises(storage.GDSUnavailable, match="CPU compatibility I/O"):
            demo.require_direct_gds()
    finally:
        demo.cleanup()
    assert calls == ["open", "close"]


def test_unavailable_direct_path_keeps_the_verified_host_measurement(
    tmp_path,
    monkeypatch,
    capsys,
):
    filepath = tmp_path / "source.bin"
    actual = torch.arange(64, dtype=torch.uint8)
    filepath.write_bytes(actual.numpy().tobytes())
    demo = storage.GPUDirectStorageDemo()

    monkeypatch.setattr(demo, "create_test_file", lambda size_mb: str(filepath))
    monkeypatch.setattr(demo, "_read_traditional", lambda path, device: (actual, 2.0))
    monkeypatch.setattr(
        demo,
        "_read_gds",
        lambda path, device: (_ for _ in ()).throw(
            storage.GDSUnavailable("physical direct storage is unavailable")
        ),
    )

    result = demo.benchmark_comparison()
    assert result["traditional"]["verified_bytes"] == 64
    assert result["gds"] is None
    assert result["gds_unavailable_reason"] == "physical direct storage is unavailable"
    assert "improvement" not in result

    demo.print_results(result)
    output = capsys.readouterr().out
    assert "Host-staged O_DIRECT read verified 64 bytes" in output
    assert "cuFile measurement unavailable" in output
    assert "No fixed-order speedup is computed" in output


def test_registered_handle_is_released_after_short_io(monkeypatch):
    descriptor = SimpleNamespace(type=None, handle=SimpleNamespace(fd=None), ptr=123)
    calls = []
    bindings = SimpleNamespace(
        Descr=lambda: descriptor,
        FileHandleType=SimpleNamespace(OPAQUE_FD=1),
        handle_register=lambda pointer: calls.append(("register", pointer)) or 7,
        handle_deregister=lambda handle: calls.append(("deregister", handle)),
    )
    monkeypatch.setattr(storage, "cufile", bindings)
    demo = storage.GPUDirectStorageDemo()

    with pytest.raises(storage.CuFileError, match="transferred 15 of 16 bytes"):
        with demo._file_handle(42) as handle:
            assert handle == 7
            assert descriptor.handle.fd == 42
            storage._require_complete_transfer(15, 16, "cuFile read")
    assert calls == [("register", 123), ("deregister", 7)]


@pytest.mark.parametrize("error_number", (errno.EINVAL, errno.EOPNOTSUPP))
def test_direct_open_maps_only_unsupported_mount_errors(monkeypatch, error_number):
    def unsupported_open(*args, **kwargs):
        raise OSError(error_number, "unsupported direct I/O")

    monkeypatch.setattr(storage.os, "O_DIRECT", 0x4000, raising=False)
    monkeypatch.setattr(storage.os, "open", unsupported_open)

    with pytest.raises(storage.GDSUnavailable, match="O_DIRECT open is unavailable"):
        storage._open_direct("/tmp/not-direct", storage.os.O_RDONLY)


@pytest.mark.parametrize("error_number", (errno.EACCES, errno.ENOENT, errno.EIO))
def test_direct_open_preserves_real_io_errors(monkeypatch, error_number):
    def failed_open(*args, **kwargs):
        raise OSError(error_number, "real I/O failure")

    monkeypatch.setattr(storage.os, "O_DIRECT", 0x4000, raising=False)
    monkeypatch.setattr(storage.os, "open", failed_open)

    with pytest.raises(OSError) as raised:
        storage._open_direct("/tmp/io-error", storage.os.O_RDONLY)
    assert raised.value.errno == error_number
    assert not isinstance(raised.value, storage.GDSUnavailable)


def test_direct_read_maps_unsupported_operation_and_prefaults_pages(monkeypatch):
    size = mmap.PAGESIZE * 2 + 1
    with mmap.mmap(-1, size) as host_buffer:
        host_buffer[:] = b"\x7f" * size
        storage._prefault_host_buffer(host_buffer, size)
        assert host_buffer[0] == 0
        assert host_buffer[mmap.PAGESIZE] == 0
        assert host_buffer[-1] == 0
        assert host_buffer[1] == 0x7F

        monkeypatch.setattr(
            storage.os,
            "readv",
            lambda *args: (_ for _ in ()).throw(
                OSError(errno.EINVAL, "unsupported direct read")
            ),
        )
        with pytest.raises(storage.GDSUnavailable, match="O_DIRECT read is unavailable"):
            storage._readv_direct(7, host_buffer, "/tmp/not-direct")


def test_both_readers_warm_their_reused_buffers_before_timing(tmp_path, monkeypatch):
    path = tmp_path / "payload.bin"
    path.write_bytes(bytes(range(16)))
    demo = storage.GPUDirectStorageDemo()
    events: list[str] = []
    real_empty = torch.empty

    monkeypatch.setattr(
        storage.torch,
        "empty",
        lambda size, *, dtype, device: real_empty(size, dtype=dtype),
    )
    monkeypatch.setattr(storage.torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(storage, "_open_direct", lambda *args, **kwargs: 7)
    monkeypatch.setattr(storage.os, "close", lambda fd: events.append("close"))
    monkeypatch.setattr(storage.os, "lseek", lambda *args: events.append("rewind"))

    def host_read(fd, buffer, filepath):
        events.append("host_read")
        buffer[:] = path.read_bytes()
        return len(buffer)

    monkeypatch.setattr(storage, "_readv_direct", host_read)
    host_output, _ = demo._read_traditional(str(path), 0)
    assert events == ["host_read", "rewind", "host_read", "close"]
    assert torch.equal(host_output, torch.tensor(list(range(16)), dtype=torch.uint8))

    events.clear()
    monkeypatch.setattr(storage.torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(demo, "require_direct_gds", lambda: None)

    @contextmanager
    def direct_handle(fd):
        events.append("register")
        try:
            yield 11
        finally:
            events.append("deregister")

    def direct_read(handle, pointer, size, file_offset, buffer_offset):
        events.append("gds_read")
        return size

    monkeypatch.setattr(demo, "_file_handle", direct_handle)
    monkeypatch.setattr(storage, "cufile", SimpleNamespace(read=direct_read))
    demo._read_gds(str(path), 0)
    assert events == ["register", "gds_read", "gds_read", "deregister", "close"]


def test_both_readers_poison_warmup_bytes_before_a_lost_timed_read(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "payload.bin"
    payload = bytes(range(16))
    path.write_bytes(payload)
    expected_poison = torch.tensor(
        [value ^ 0xFF for value in payload],
        dtype=torch.uint8,
    )
    demo = storage.GPUDirectStorageDemo()
    real_empty = torch.empty

    monkeypatch.setattr(
        storage.torch,
        "empty",
        lambda size, *, dtype, device: real_empty(size, dtype=dtype),
    )
    monkeypatch.setattr(storage.torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(storage, "_open_direct", lambda *args, **kwargs: 7)
    monkeypatch.setattr(storage.os, "close", lambda fd: None)
    monkeypatch.setattr(storage.os, "lseek", lambda *args: None)

    host_reads = 0

    def host_read(fd, buffer, filepath):
        nonlocal host_reads
        host_reads += 1
        if host_reads == 1:
            buffer[:] = payload
        return len(buffer)

    monkeypatch.setattr(storage, "_readv_direct", host_read)
    host_output, _ = demo._read_traditional(str(path), 0)
    assert host_reads == 2
    assert torch.equal(host_output, expected_poison)
    with pytest.raises(storage.CuFileError, match="complete GPU buffer"):
        storage._verify_read(host_output, storage._file_digest(path))

    monkeypatch.setattr(storage.torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(demo, "require_direct_gds", lambda: None)

    @contextmanager
    def direct_handle(fd):
        yield 11

    direct_reads = 0

    def direct_read(handle, pointer, size, file_offset, buffer_offset):
        nonlocal direct_reads
        direct_reads += 1
        if direct_reads == 1:
            ctypes.memmove(pointer, payload, size)
        return size

    monkeypatch.setattr(demo, "_file_handle", direct_handle)
    monkeypatch.setattr(storage, "cufile", SimpleNamespace(read=direct_read))
    gds_output, _ = demo._read_gds(str(path), 0)
    assert direct_reads == 2
    assert torch.equal(gds_output, expected_poison)
    with pytest.raises(storage.CuFileError, match="complete GPU buffer"):
        storage._verify_read(gds_output, storage._file_digest(path))
