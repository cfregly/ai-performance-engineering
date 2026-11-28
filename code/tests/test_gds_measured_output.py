from types import SimpleNamespace

import pytest
import torch

from ch10 import cufile_gds_example as storage


def test_comparison_checks_the_tail_of_the_measured_buffers(tmp_path, monkeypatch):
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
    assert result["improvement"] == {"throughput_pct": 100.0, "latency_pct": 50.0}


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
            demo._require_direct_gds()
    finally:
        demo.cleanup()
    assert calls == ["open", "close"]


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
