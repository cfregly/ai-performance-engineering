from pathlib import Path

import pytest
import torch

from ch11.baseline_tensor_cores_streams import BaselineTensorCoresStreamsBenchmark
from ch11.baseline_streams import BaselineStreamsBenchmark
from ch11.optimized_tensor_cores_streams import OptimizedTensorCoresStreamsBenchmark
from ch11.optimized_streams import OptimizedStreamsBenchmark
from ch11.stream_overlap_base import ConcurrentStreamOptimized


REPO_ROOT = Path(__file__).resolve().parents[1]


class _PublishingStream:
    """Publish a pending host result only when its CUDA boundary is synchronized."""

    def __init__(self, host_output: torch.Tensor, expected: torch.Tensor) -> None:
        self.host_output = host_output
        self.expected = expected
        self.synchronized = False

    def synchronize(self) -> None:
        self.host_output.copy_(self.expected)
        self.synchronized = True


def test_multistream_capture_waits_for_complete_pinned_host_output(monkeypatch) -> None:
    benchmark = object.__new__(ConcurrentStreamOptimized)
    benchmark.device = torch.device("cuda")
    benchmark.host_input = torch.arange(8, dtype=torch.float32)
    benchmark.host_output = torch.full((8,), float("nan"), dtype=torch.float32)
    benchmark._verify_output_buffer = torch.empty_like(benchmark.host_output)
    expected = (benchmark.host_input * 2.0 + 1.0) * 1.1 + 0.5
    publishing_stream = _PublishingStream(benchmark.host_output, expected)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: publishing_stream)

    benchmark.capture_verification_payload()

    assert publishing_stream.synchronized
    torch.testing.assert_close(benchmark.get_verify_output(), expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "benchmark_type",
    (BaselineTensorCoresStreamsBenchmark, OptimizedTensorCoresStreamsBenchmark),
)
def test_tensor_core_stream_capture_waits_for_complete_pinned_host_output(
    monkeypatch,
    benchmark_type,
) -> None:
    benchmark = object.__new__(benchmark_type)
    benchmark.device = torch.device("cuda")
    benchmark.dtype = torch.float16
    benchmark.host_A = torch.ones((2, 2), dtype=torch.float16)
    benchmark.host_B = torch.ones((2, 2), dtype=torch.float16)
    benchmark.host_output = torch.full((2,), float("nan"), dtype=torch.float16)
    benchmark._verify_output_buffer = torch.empty_like(benchmark.host_output)
    expected = torch.tensor([2.0, 2.0], dtype=torch.float16)
    publishing_stream = _PublishingStream(benchmark.host_output, expected)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: publishing_stream)

    benchmark.capture_verification_payload()

    assert publishing_stream.synchronized
    torch.testing.assert_close(benchmark.get_verify_output(), expected, rtol=0.0, atol=0.0)


def test_multistream_completion_sync_stays_outside_timed_work() -> None:
    overlap_source = (REPO_ROOT / "ch11" / "stream_overlap_base.py").read_text(encoding="utf-8")
    optimized_source = overlap_source.split("class ConcurrentStreamOptimized", maxsplit=1)[1]
    optimized_benchmark = optimized_source.split("def benchmark_fn", maxsplit=1)[1].split(
        "def capture_verification_payload",
        maxsplit=1,
    )[0]
    optimized_capture = optimized_source.split("def capture_verification_payload", maxsplit=1)[1].split(
        "def teardown",
        maxsplit=1,
    )[0]

    assert "current.wait_stream(stream)" in optimized_benchmark
    assert ".synchronize()" not in optimized_benchmark
    assert "torch.cuda.current_stream(self.device).synchronize()" in optimized_capture

    for filename in ("baseline_tensor_cores_streams.py", "optimized_tensor_cores_streams.py"):
        source = (REPO_ROOT / "ch11" / filename).read_text(encoding="utf-8")
        benchmark_section = source.split("def benchmark_fn", maxsplit=1)[1].split(
            "def capture_verification_payload",
            maxsplit=1,
        )[0]
        capture_section = source.split("def capture_verification_payload", maxsplit=1)[1].split(
            "def teardown",
            maxsplit=1,
        )[0]

        assert "current.wait_stream(" in benchmark_section
        assert ".synchronize()" not in benchmark_section
        assert "torch.cuda.current_stream(self.device).synchronize()" in capture_section


def test_optimized_streams_compute_reuses_preallocated_result_buffers() -> None:
    source = (REPO_ROOT / "ch11" / "optimized_streams.py").read_text(encoding="utf-8")
    benchmark_section = source.split("def benchmark_fn", maxsplit=1)[1].split(
        "def teardown",
        maxsplit=1,
    )[0]
    compute_section = source.split("def _compute", maxsplit=1)[1].split(
        "def benchmark_fn",
        maxsplit=1,
    )[0]

    assert "self._scratch0: Optional[torch.Tensor] = None" in source
    assert "self._scratch1: Optional[torch.Tensor] = None" in source
    assert "self._scratch_pair: Optional[tuple[torch.Tensor, torch.Tensor]] = None" in source
    assert "self._chunk_triplets: List[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []" in source
    assert "self._pipeline_steps: List[" in source
    assert "self._scratch0 = torch.empty(self.N, dtype=torch.float32, device=self.device)" in source
    assert "self._scratch1 = torch.empty(self.N, dtype=torch.float32, device=self.device)" in source
    assert "self._scratch_pair = (self._scratch0, self._scratch1)" in source
    assert "self._chunk_triplets = list(zip(self.host_data, self.device_data, self.results, strict=True))" in source
    assert "self._pipeline_steps.append((device_chunk, result_chunk, next_transfer))" in source
    assert "with torch.inference_mode(), self._nvtx_range(\"streams_pipelined\"):" in benchmark_section
    assert "chunks = self._chunk_triplets" in benchmark_section
    assert "pipeline_steps = self._pipeline_steps" in benchmark_section
    assert "first_device.copy_(first_host, non_blocking=True)" in benchmark_section
    assert "for device_chunk, result_chunk, next_transfer in pipeline_steps:" in benchmark_section
    assert "next_device.copy_(next_host, non_blocking=True)" in benchmark_section
    assert "self._compute(device_chunk, result_chunk)" in benchmark_section
    assert "enumerate(chunks)" not in benchmark_section
    assert "self.device_data[i]" not in benchmark_section
    assert "self.host_data[i]" not in benchmark_section
    assert "self.results[i]" not in benchmark_section
    assert "self.results[i] = self._compute" not in benchmark_section
    assert "scratch0, scratch1 = self._scratch_pair" in compute_section
    assert ".view_as(data)" not in compute_section
    assert "torch.sin(result, out=scratch0)" in compute_section
    assert "torch.cos(result, out=scratch1)" in compute_section
    assert "torch.tanh(scratch0, out=out)" in compute_section
    assert "torch.sigmoid(scratch0, out=scratch1)" in compute_section

    bench = OptimizedStreamsBenchmark()
    data = torch.linspace(-0.25, 0.25, 32, dtype=torch.float32)
    out = torch.empty_like(data)
    bench._scratch0 = torch.empty_like(data)
    bench._scratch1 = torch.empty_like(data)
    bench._scratch_pair = (bench._scratch0, bench._scratch1)

    expected = data
    for _ in range(3):
        expected = torch.sin(expected) * torch.cos(expected) + expected * 0.1
        expected = torch.tanh(expected) + torch.sigmoid(expected) * 0.5

    actual = bench._compute(data, out)

    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected)


def test_baseline_streams_compute_reuses_preallocated_result_buffers() -> None:
    source = (REPO_ROOT / "ch11" / "baseline_streams.py").read_text(encoding="utf-8")
    benchmark_section = source.split("def benchmark_fn", maxsplit=1)[1].split(
        "def teardown",
        maxsplit=1,
    )[0]
    compute_section = source.split("def _compute", maxsplit=1)[1].split(
        "def benchmark_fn",
        maxsplit=1,
    )[0]

    assert "self._scratch0: Optional[torch.Tensor] = None" in source
    assert "self._scratch1: Optional[torch.Tensor] = None" in source
    assert "self._scratch_pair: Optional[tuple[torch.Tensor, torch.Tensor]] = None" in source
    assert "self._chunk_triplets: List[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []" in source
    assert "self._scratch0 = torch.empty(self.N, dtype=torch.float32, device=self.device)" in source
    assert "self._scratch1 = torch.empty(self.N, dtype=torch.float32, device=self.device)" in source
    assert "self._scratch_pair = (self._scratch0, self._scratch1)" in source
    assert "self._chunk_triplets = list(zip(self.host_data, self.device_data, self.results, strict=True))" in source
    assert "with torch.inference_mode(), self._nvtx_range(\"baseline_streams_sequential\"):" in benchmark_section
    assert "for host_chunk, device_chunk, result_chunk in self._chunk_triplets:" in benchmark_section
    assert "device_chunk.copy_(host_chunk)" in benchmark_section
    assert "self._compute(device_chunk, result_chunk)" in benchmark_section
    assert "self.device_data[i]" not in benchmark_section
    assert "self.host_data[i]" not in benchmark_section
    assert "self.results[i]" not in benchmark_section
    assert "self.results[i] = self._compute" not in benchmark_section
    assert "scratch0, scratch1 = self._scratch_pair" in compute_section
    assert ".view_as(data)" not in compute_section
    assert "torch.sin(result, out=scratch0)" in compute_section
    assert "torch.cos(result, out=scratch1)" in compute_section
    assert "torch.tanh(scratch0, out=out)" in compute_section
    assert "torch.sigmoid(scratch0, out=scratch1)" in compute_section

    bench = BaselineStreamsBenchmark()
    data = torch.linspace(-0.25, 0.25, 32, dtype=torch.float32)
    out = torch.empty_like(data)
    bench._scratch0 = torch.empty_like(data)
    bench._scratch1 = torch.empty_like(data)
    bench._scratch_pair = (bench._scratch0, bench._scratch1)

    expected = data
    for _ in range(3):
        expected = torch.sin(expected) * torch.cos(expected) + expected * 0.1
        expected = torch.tanh(expected) + torch.sigmoid(expected) * 0.5

    actual = bench._compute(data, out)

    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("filename", "benchmark_type"),
    (
        ("baseline_streams.py", BaselineStreamsBenchmark),
        ("optimized_streams.py", OptimizedStreamsBenchmark),
    ),
)
def test_streams_verification_captures_all_inputs_and_output(
    filename: str,
    benchmark_type: type[BaselineStreamsBenchmark] | type[OptimizedStreamsBenchmark],
) -> None:
    source = (REPO_ROOT / "ch11" / filename).read_text(encoding="utf-8")
    setup_section = source.split("def setup", maxsplit=1)[1].split(
        "def _compute",
        maxsplit=1,
    )[0]
    capture_section = source.split("def capture_verification_payload", maxsplit=1)[1].split(
        "def get_benchmark",
        maxsplit=1,
    )[0]
    teardown_section = source.split("def teardown", maxsplit=1)[1].split(
        "def get_config",
        maxsplit=1,
    )[0]

    assert "self._verify_output: Optional[torch.Tensor] = None" in source
    assert "self._verify_output = torch.empty(" in setup_section
    assert "self.N * self.num_chunks" in setup_section
    assert "torch.cat(" not in capture_section
    assert "for chunk_idx, result_chunk in enumerate(self.results):" in capture_section
    assert "self._verify_output[start : start + self.N].copy_(result_chunk)" in capture_section
    assert 'f"host_data_{chunk_idx:02d}": host_chunk' in capture_section
    assert "output=self._verify_output" in capture_section
    assert "self._verify_output = None" in teardown_section

    benchmark = object.__new__(benchmark_type)
    benchmark.N = 4
    benchmark.num_chunks = 3
    benchmark.host_data = [
        torch.arange(4, dtype=torch.float32) + 10 * chunk_idx
        for chunk_idx in range(benchmark.num_chunks)
    ]
    benchmark.results = [host_chunk.square() for host_chunk in benchmark.host_data]
    benchmark._verify_output = torch.empty(benchmark.N * benchmark.num_chunks)
    benchmark._verification_payload = None

    benchmark.capture_verification_payload()

    inputs = benchmark.get_verify_inputs()
    assert list(inputs) == ["host_data_00", "host_data_01", "host_data_02"]
    for chunk_idx, host_chunk in enumerate(benchmark.host_data):
        assert inputs[f"host_data_{chunk_idx:02d}"].data_ptr() == host_chunk.data_ptr()
    torch.testing.assert_close(
        benchmark.get_verify_output(),
        torch.cat(benchmark.results),
        rtol=0.0,
        atol=0.0,
    )
