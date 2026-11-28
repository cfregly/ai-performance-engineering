from __future__ import annotations

import sys
from pathlib import Path
from textwrap import dedent

import pytest
import torch

from ch02.baseline_memory_transfer_multigpu import (
    BaselineMemoryTransferMultigpuBenchmark,
)
from ch02.memory_transfer_multigpu_common import (
    MemoryTransferMultiGPUBenchmark,
    load_complete_transfer_output,
    validate_transfer_pattern,
)
from ch02.optimized_memory_transfer_multigpu import (
    OptimizedMemoryTransferMultigpuBenchmark,
)
from core.benchmark.cuda_binary_benchmark import NativeCaptureSpec, NativeTensorCaptureSpec
from core.profiling import gpu_telemetry

CODE_ROOT = Path(__file__).resolve().parents[1]


def _write_pattern(path: Path, elements: int) -> torch.Tensor:
    values = torch.arange(elements, dtype=torch.float32)
    values.remainder_(4093).sub_(2046).mul_(1.0 / 256.0)
    path.write_bytes(values.numpy().tobytes())
    return values


def test_complete_output_loader_rejects_corrupt_final_destination_element(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "destination.f32"
    expected = _write_pattern(output_path, 4100)
    output = load_complete_transfer_output(output_path, expected_elements=4100)

    assert torch.equal(output, expected)
    validate_transfer_pattern(output)

    corrupted = expected.clone()
    corrupted[-1] += 1.0
    output_path.write_bytes(corrupted.numpy().tobytes())
    output = load_complete_transfer_output(output_path, expected_elements=4100)

    with pytest.raises(RuntimeError, match=r"element 4099"):
        validate_transfer_pattern(output)


def test_complete_output_loader_rejects_truncated_destination(tmp_path: Path) -> None:
    output_path = tmp_path / "destination.f32"
    _write_pattern(output_path, 36)

    with pytest.raises(RuntimeError, match=r"144 bytes; expected 148"):
        load_complete_transfer_output(output_path, expected_elements=37)


@pytest.mark.parametrize(
    ("filename", "benchmark_type"),
    (
        (
            "baseline_memory_transfer_multigpu.cu",
            BaselineMemoryTransferMultigpuBenchmark,
        ),
        (
            "optimized_memory_transfer_multigpu.cu",
            OptimizedMemoryTransferMultigpuBenchmark,
        ),
    ),
)
def test_transfer_pair_validates_full_timed_destination_after_timing(
    filename: str,
    benchmark_type: type,
) -> None:
    source = (CODE_ROOT / "ch02" / filename).read_text(encoding="utf-8")

    assert issubclass(benchmark_type, MemoryTransferMultiGPUBenchmark)
    assert "constexpr size_t kElementCount = 100 * 1024 * 1024;" in source
    assert "constexpr int kIterations = 100;" in source
    assert "cudaMemset(d_src, 1, bytes)" not in source
    assert source.index("cudaMemset(d_dst, 0xff, bytes)") < source.index("const auto start")
    assert source.index("transfer_capture::observe(d_src, src_device") < source.index("const auto start")
    assert source.index("transfer_capture::observe(d_dst, dst_device") < source.index("const auto start")
    assert source.index('std::printf("TIME_MS:') < source.index('transfer_capture::emit("source"')
    assert source.index('std::printf("TIME_MS:') < source.index('transfer_capture::emit("destination"')
    assert source.index('std::printf("TIME_MS:') < source.index('"input", "source", "float32"')
    spec = benchmark_type().capture_spec
    assert spec.inputs[0].name == "source"
    assert spec.inputs[0].shape == spec.outputs[0].shape == (100 * 1024 * 1024,)
    validation = source.split("static void validate_and_dump_destination(", maxsplit=1)[1].split(
        "int main(", maxsplit=1
    )[0]
    assert "output.data(), d_dst" in validation
    assert "for (size_t i = 0; i < count; ++i)" in validation
    assert source.index('std::printf("TIME_MS:') < source.index(
        "validate_and_dump_destination(d_dst"
    )


def _mock_transfer_binary(tmp_path: Path, case: str) -> MemoryTransferMultiGPUBenchmark:
    script = tmp_path / "transfer_capture.py"
    script.write_text(dedent('''\
        import os
        import struct
        import sys
        from pathlib import Path

        case, counter_path = sys.argv[1:]
        counter = Path(counter_path)
        count = int(counter.read_text()) + 1 if counter.exists() else 1
        counter.write_text(str(count))
        directory = Path(os.environ['AISP_CAPTURE_DIR'])

        def identity(role, ordinal, identifier, model):
            print('AISP_TRANSFER_DEVICE_V1 role=' + role + ' ordinal=' + str(ordinal)
                  + ' uuid=00000000-0000-0000-0000-0000000000' + identifier
                  + ' model_hex=' + model.encode().hex())

        if case != 'early':
            print(f'TIME_MS: {count + 0.25}')
        print('AISP_TIMED_REPEATS: 100')
        if case != 'legacy' and not (case == 'later_missing' and count == 2):
            destination_id = '10' if case == 'duplicate' else '30' if case == 'changed' and count == 2 else '20'
            if case == 'reordered' and count == 2:
                identity('destination', 1, destination_id, 'NVIDIA B200')
                identity('source', 0, '10', 'NVIDIA B200')
            else:
                identity('source', 0, '10', 'NVIDIA B200')
                if case != 'partial':
                    identity('destination', 1, destination_id, 'NVIDIA B200')
        if case == 'early':
            print(f'TIME_MS: {count + 0.25}')

        for role, name in (('input', 'source'), ('output', 'destination')):
            filename = f'{role}_{name}.bin'
            data = struct.pack('<3f', *[(i - 2046) / 256 for i in range(3)])
            (directory / filename).write_bytes(data)
            print(f'AISP_CAPTURE_V1 role={role} name={name} dtype=float32 shape=3 bytes=12 '
                  f'file={filename} phase=post_timing build=perf')
        '''), encoding="utf-8")
    benchmark = MemoryTransferMultiGPUBenchmark(
        chapter_dir=tmp_path, binary_name="transfer_capture", friendly_name="Transfer receipt CPU control",
    )
    benchmark.exec_path = Path(sys.executable)
    benchmark.run_args = [str(script), case, str(tmp_path / "invocations.txt")]
    benchmark.capture_spec = NativeCaptureSpec(
        inputs=(NativeTensorCaptureSpec("source", "float32", (3,)),),
        outputs=(NativeTensorCaptureSpec("destination", "float32", (3,)),),
    )
    return benchmark


class _FakeNvml:
    class NVMLError(RuntimeError):
        pass

    def __init__(self, *, full_gpu: bool) -> None:
        self.full_gpu = full_gpu
        self.requested = []

    def nvmlDeviceGetHandleByUUID(self, uuid: str) -> str:
        self.requested.append(uuid)
        if not self.full_gpu:
            raise self.NVMLError("full GPU UUID not found")
        return uuid

    def nvmlDeviceGetUUID(self, handle: str) -> bytes:
        return handle.encode()


@pytest.mark.parametrize("full_gpu", [True, False], ids=["full-gpu", "unconfirmed"])
def test_native_subprocess_device_identity_is_stable_and_reaches_raw_story(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_gpu: bool,
) -> None:
    benchmark = _mock_transfer_binary(tmp_path, "reordered")
    nvml = _FakeNvml(full_gpu=full_gpu)
    monkeypatch.setattr(gpu_telemetry, "pynvml", nvml)
    monkeypatch.setattr(gpu_telemetry, "_ensure_nvml_initialized", lambda: None)

    try:
        for _ in range(2):
            benchmark.prepare_timed_iteration()
            benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        receipt = benchmark.get_native_capture_receipt()
        story = benchmark.get_story_metadata()["transfer_cuda_devices"]
    finally:
        benchmark.teardown()

    assert receipt["measured_times_ms"] == [1.25, 2.25]
    assert "transfer_cuda_devices" not in receipt
    expected = ["00000000-0000-0000-0000-000000000010", "00000000-0000-0000-0000-000000000020"]
    prefixed = [f"GPU-{uuid}" for uuid in expected]
    assert nvml.requested == (prefixed if full_gpu else prefixed[:1])
    assert [device["uuid"] for device in story] == (prefixed if full_gpu else expected)
    assert [device["role"] for device in story] == ["source", "destination"]
    assert [device["ordinal"] for device in story] == [0, 1]
    assert {device["model"] for device in story} == {"NVIDIA B200"}


def test_legacy_native_tensor_capture_is_readable_but_has_no_device_proof(tmp_path: Path) -> None:
    benchmark = _mock_transfer_binary(tmp_path, "legacy")
    try:
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.capture_verification_payload()
        assert benchmark.get_story_metadata()["transfer_cuda_devices"] == []
    finally:
        benchmark.teardown()


@pytest.mark.parametrize("case", ["changed", "later_missing"])
def test_native_subprocess_rejects_device_identity_drift_between_samples(tmp_path: Path, case: str) -> None:
    benchmark = _mock_transfer_binary(tmp_path, case)
    try:
        benchmark.prepare_timed_iteration()
        benchmark.benchmark_fn()
        benchmark.prepare_timed_iteration()
        with pytest.raises(RuntimeError, match="device identities changed across timed samples"):
            benchmark.benchmark_fn()
        assert benchmark.get_native_capture_receipt() is None
        assert benchmark.get_story_metadata() is None
    finally:
        benchmark.teardown()


@pytest.mark.parametrize("case", ["early", "duplicate", "partial"])
def test_native_subprocess_rejects_invalid_device_roster(tmp_path: Path, case: str) -> None:
    benchmark = _mock_transfer_binary(tmp_path, case)
    try:
        benchmark.prepare_timed_iteration()
        with pytest.raises(RuntimeError, match="timing must be reported before|requires two distinct devices"):
            benchmark.benchmark_fn()
    finally:
        benchmark.teardown()
