"""Regressions for the strict Ch05 cuFile capability probe."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ch05 import gds_cufile_minimal as probe
from ch10 import cufile_gds_example as storage


def test_ch10_read_gds_verifies_exact_requested_prefix(tmp_path, monkeypatch) -> None:
    path = tmp_path / "payload.bin"
    expected = torch.arange(64, dtype=torch.uint8)
    path.write_bytes(expected.numpy().tobytes())
    demo = storage.GPUDirectStorageDemo()
    calls: list[tuple[str, int, int | None]] = []

    def read_prefix(filepath: str, device: int, num_bytes: int | None = None):
        calls.append((filepath, device, num_bytes))
        count = expected.numel() if num_bytes is None else num_bytes
        return expected[:count].clone(), 2.0

    monkeypatch.setattr(demo, "_read_gds", read_prefix)

    throughput, latency = demo.read_gds(str(path), device=1, num_bytes=17)
    assert calls == [(str(path), 1, 17)]
    assert throughput == pytest.approx(17 / 2.0 / 1e9)
    assert latency == 2000.0

    calls.clear()
    demo.read_gds(str(path))
    assert calls == [(str(path), 0, None)]

    def corrupt_prefix(filepath: str, device: int, num_bytes: int | None = None):
        output = expected[:17].clone()
        output[-1].add_(1)
        return output, 1.0

    monkeypatch.setattr(demo, "_read_gds", corrupt_prefix)
    with pytest.raises(storage.CuFileError, match="complete GPU buffer"):
        demo.read_gds(str(path), num_bytes=17)


@pytest.mark.parametrize("num_bytes", (0, -1, 65))
def test_ch10_exact_read_rejects_invalid_or_short_sizes(tmp_path, num_bytes: int) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(bytes(range(64)))

    with pytest.raises(ValueError, match="num_bytes"):
        storage._resolve_num_bytes(path, num_bytes)
    with pytest.raises(ValueError, match="num_bytes"):
        storage.GPUDirectStorageDemo(use_gds=False)._read_gds(
            str(path),
            0,
            num_bytes,
        )


def test_ch05_compatibility_mode_exits_unsupported_before_file_creation(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    path = tmp_path / "must-not-be-created.bin"
    calls: list[str] = []
    config = SimpleNamespace(PROPERTIES_ALLOW_COMPAT_MODE=1, FORCE_COMPAT_MODE=2)
    bindings = SimpleNamespace(
        BoolConfigParameter=config,
        driver_open=lambda: calls.append("open"),
        driver_close=lambda: calls.append("close"),
        get_parameter_bool=lambda option: option == config.PROPERTIES_ALLOW_COMPAT_MODE,
    )
    monkeypatch.setattr(storage, "cufile", bindings)
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: True)

    assert probe.main([str(path), "4096", "--generate"]) == 3
    assert not path.exists()
    assert calls == ["open", "close"]
    output = capsys.readouterr().out
    assert "SKIPPED:" in output
    assert "CPU compatibility I/O" in output


def test_ch05_probe_uses_public_exact_read_without_publishing_throughput(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(bytes(range(32)))
    calls: list[tuple[str, int, int] | str] = []

    class Demo:
        def read_gds(self, filepath: str, device: int, num_bytes: int):
            calls.append((filepath, device, num_bytes))
            return 999.0, 0.001

        def cleanup(self) -> None:
            calls.append("cleanup")

    monkeypatch.setattr(probe, "_require_gds_support", lambda: "13.0")
    monkeypatch.setattr(storage, "GPUDirectStorageDemo", Demo)

    assert probe.main([str(path), "13", "--profile-output-dir", str(tmp_path)]) == 0
    assert calls == [(str(path), 0, 13), "cleanup"]
    output = capsys.readouterr().out
    assert "GDS read verified" in output
    assert "13 bytes" in output
    assert "999" not in output
    assert "GB/s" not in output


def test_ch05_short_file_fails_without_generation(tmp_path, monkeypatch, capsys) -> None:
    path = tmp_path / "short.bin"
    path.write_bytes(b"short")
    monkeypatch.setattr(probe, "_require_gds_support", lambda: "13.0")

    assert probe.main([str(path), "16"]) == 2
    assert path.read_bytes() == b"short"
    assert "has 5 bytes, but 16 were requested" in capsys.readouterr().out


def test_ch05_invalid_size_fails_before_the_capability_probe(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    def unexpected_probe() -> str:
        raise AssertionError("capability probe must not run for an invalid size")

    monkeypatch.setattr(probe, "_require_gds_support", unexpected_probe)

    assert probe.main([str(tmp_path / "unused.bin"), "0", "--generate"]) == 2
    assert "num_bytes must be positive" in capsys.readouterr().out


def test_ch05_probe_cleans_up_after_a_verified_read_failure(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(bytes(range(32)))
    calls: list[str] = []

    class Demo:
        def read_gds(self, filepath: str, device: int, num_bytes: int):
            raise storage.CuFileError("The complete GPU buffer differs from the input file")

        def cleanup(self) -> None:
            calls.append("cleanup")

    monkeypatch.setattr(storage, "GPUDirectStorageDemo", Demo)

    with pytest.raises(storage.CuFileError, match="complete GPU buffer"):
        probe.run_gds_probe(path, 17, version="13.0")
    assert calls == ["cleanup"]
