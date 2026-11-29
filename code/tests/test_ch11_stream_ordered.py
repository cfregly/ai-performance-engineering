from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ch11 import baseline_stream_ordered, optimized_stream_ordered

from ch11.baseline_stream_ordered import BaselineStreamOrderedBenchmark
from ch11.optimized_stream_ordered import OptimizedStreamOrderedBenchmark
from core.harness.benchmark_harness import BenchmarkConfig, BenchmarkHarness, ReadOnlyBenchmarkConfigView

REPO_ROOT = Path(__file__).resolve().parents[1]


class _RecordingWorkspace:
    def __init__(self, elements: int, stream_ordered: bool) -> None:
        self.stream_ordered = stream_ordered
        self.calls: list[int | str] = []
        self.input = torch.zeros((8, elements), dtype=torch.float32)
        self.output = torch.ones_like(self.input)

    def initial_input(self) -> torch.Tensor:
        return self.input

    def poison_output(self) -> None:
        self.calls.append("poison")

    def run(self, iterations: int) -> torch.Tensor:
        self.calls.append(iterations)
        return self.output


def test_stream_ordered_benchmarks_prefer_kernel_replay_for_ncu() -> None:
    baseline = BaselineStreamOrderedBenchmark()
    optimized = OptimizedStreamOrderedBenchmark()

    assert baseline.preferred_ncu_replay_mode == "kernel"
    assert optimized.preferred_ncu_replay_mode == "kernel"
    assert baseline.preferred_ncu_metric_set == "minimal"
    assert optimized.preferred_ncu_metric_set == "minimal"
    assert baseline.get_config().ncu_replay_mode == "application"
    assert optimized.get_config().ncu_replay_mode == "application"


def test_stream_ordered_allocator_benchmarks_declare_deterministic_output() -> None:
    baseline = BaselineStreamOrderedBenchmark()
    optimized = OptimizedStreamOrderedBenchmark()

    assert baseline._is_deterministic is True
    assert optimized._is_deterministic is True


def test_stream_ordered_reduces_inner_iterations_only_during_profiling() -> None:
    baseline = BaselineStreamOrderedBenchmark()
    optimized = OptimizedStreamOrderedBenchmark()

    assert baseline._active_inner_iterations() == 500
    assert optimized._active_inner_iterations() == 500

    profiling_config = BenchmarkConfig(enable_profiling=True, enable_ncu=True, enable_nvtx=True)
    baseline._config = ReadOnlyBenchmarkConfigView.from_config(profiling_config)
    optimized._config = ReadOnlyBenchmarkConfigView.from_config(profiling_config)

    assert baseline._active_inner_iterations() == 8
    assert optimized._active_inner_iterations() == 8


@pytest.mark.parametrize(
    ("module", "benchmark_cls", "stream_ordered"),
    (
        (baseline_stream_ordered, BaselineStreamOrderedBenchmark, False),
        (optimized_stream_ordered, OptimizedStreamOrderedBenchmark, True),
    ),
)
@pytest.mark.parametrize("profile", (False, True))
def test_stream_ordered_prepares_real_shape_before_timed_entry(
    monkeypatch, capsys, module, benchmark_cls, stream_ordered, profile
) -> None:
    benchmark = benchmark_cls()
    benchmark.device = torch.device("cuda:0")
    benchmark._config = ReadOnlyBenchmarkConfigView.from_config(
        BenchmarkConfig(enable_profiling=profile, enable_ncu=profile, enable_nvtx=profile)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    fake_module = SimpleNamespace(AllocationWorkspace=_RecordingWorkspace)
    monkeypatch.setattr(module, "load_stream_ordered_module", lambda: fake_module)

    benchmark.setup()
    setup_log = capsys.readouterr().out
    if profile:
        assert "profile covers 8 allocation cycles" in setup_log
        assert "Unprofiled timing uses 500" in setup_log
    else:
        assert "profile covers" not in setup_log
    workspace = benchmark._workspace
    assert workspace.stream_ordered is stream_ordered
    assert workspace.input.shape == (benchmark.num_streams, benchmark.elements)
    assert workspace.calls == [1, "poison"]
    assert benchmark.output is None

    def fail_tensor(*args, **kwargs):
        raise AssertionError("benchmark_fn() and capture should reuse verification tensors")

    monkeypatch.setattr(torch, "tensor", fail_tensor)
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()

    expected_iterations = benchmark.profile_inner_iterations if profile else benchmark.inner_iterations
    assert workspace.calls == [1, "poison", "poison", expected_iterations]
    workload = benchmark.get_workload_metadata()
    assert workload is not None
    assert workload.requests_per_iteration == expected_iterations
    assert benchmark.get_custom_metrics()["stream_ordered.allocation_cycles_per_sample"] == expected_iterations
    bytes_per_iteration = expected_iterations * workspace.input.numel() * workspace.input.element_size() * 2
    assert workload.bytes_per_iteration == bytes_per_iteration
    inputs = benchmark.get_verify_inputs()
    assert inputs["input"] is workspace.input
    assert inputs["elements"].item() == benchmark.elements
    assert inputs["inner_iterations"].item() == expected_iterations
    assert benchmark.get_verify_output().shape == (benchmark.num_streams, benchmark.elements)
    benchmark.teardown()


def test_stream_ordered_benchmark_fn_uses_setup_cached_iteration_count() -> None:
    for relative in (
        "ch11/baseline_stream_ordered.py",
        "ch11/optimized_stream_ordered.py",
    ):
        source = (REPO_ROOT / relative).read_text(encoding="utf-8")
        setup_section = source.split("def setup", maxsplit=1)[1].split("def benchmark_fn", maxsplit=1)[0]
        benchmark_section = source.split("def benchmark_fn", maxsplit=1)[1].split(
            "def capture_verification_payload", maxsplit=1
        )[0]
        capture_section = source.split("def capture_verification_payload", maxsplit=1)[1].split(
            "def get_config", maxsplit=1
        )[0]

        assert "self._elements_tensor = torch.tensor([self.elements], dtype=torch.int64)" in source
        assert "self._inner_iterations_tensor = torch.empty((1,), dtype=torch.int64)" in source
        assert "self._inner_iterations_tensor[0] = self.inner_iterations" in source
        assert "self._active_inner_iterations_count = self._active_inner_iterations()" in setup_section
        assert "inner_iterations = self._active_inner_iterations_count" in benchmark_section
        assert "with torch.inference_mode(), self._nvtx_range(" in benchmark_section
        assert "self._inner_iterations_tensor[0] = inner_iterations" in benchmark_section
        assert '"elements": self._elements_tensor' in capture_section
        assert '"inner_iterations": self._inner_iterations_tensor' in capture_section
        assert "torch.tensor([self.elements]" not in capture_section
        assert "torch.tensor([self._last_inner_iterations]" not in capture_section
        assert "torch.no_grad()" not in benchmark_section
        assert "with self._nvtx_range(" not in benchmark_section
        assert "_active_inner_iterations()" not in benchmark_section
        assert "getattr(self, \"_config\"" not in benchmark_section


def test_stream_ordered_native_allocates_workspace_before_run() -> None:
    path = REPO_ROOT / "core/profiling/cuda/stream_ordered_extension.cu"
    source = path.read_text(encoding="utf-8")
    constructor, run = source.split("torch::Tensor run(int iterations)", maxsplit=1)
    assert "cudaStreamCreateWithFlags" in constructor
    assert "pinned_memory(true)" in constructor
    assert "cudaStreamCreate" not in run
    assert "cudaMallocHost" not in run
    assert "torch::empty" not in run
    assert "cudaMallocAsync" in run
    assert "cudaMemcpyAsync(output + offset, d_out[s], bytes" in run
    assert "return output_;" in run


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and the extension toolchain")
def test_stream_ordered_native_captures_all_live_outputs() -> None:
    outputs = []
    for benchmark in (BaselineStreamOrderedBenchmark(), OptimizedStreamOrderedBenchmark()):
        benchmark.inner_iterations = 2
        try:
            benchmark.setup()
            # Change a value outside the old element-zero slice and ensure the
            # timed result reflects the actual native input after both rounds.
            input_tensor = benchmark._workspace.initial_input()
            input_tensor[-1, -1] = -10.0
            benchmark.prepare_timed_iteration()
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            output = benchmark.get_verify_output()
            assert output.shape == (benchmark.num_streams, benchmark.elements)
            assert benchmark.get_verify_inputs()["input"].data_ptr() == input_tensor.data_ptr()
            expected = input_tensor.double()
            for _ in range(8 * benchmark.inner_iterations):
                expected.mul_(1.0001).add_(0.1)
            torch.testing.assert_close(output, expected.float(), rtol=3e-6, atol=2e-3)
            outputs.append(output)
        finally:
            benchmark.teardown()
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)



@pytest.mark.parametrize(
    "benchmark_type", (BaselineStreamOrderedBenchmark, OptimizedStreamOrderedBenchmark)
)
def test_stream_ordered_harness_rejects_an_early_unwritten_stream(benchmark_type) -> None:
    class OmissionWorkspace(_RecordingWorkspace):
        def __init__(self, elements, stream_ordered):
            super().__init__(elements, stream_ordered)
            self.prepares = 0

        def poison_output(self):
            super().poison_output()
            self.prepares += 1
            self.output.fill_(float("nan"))

        def run(self, iterations):
            output = super().run(iterations)
            if self.prepares == 1:
                output[:-1].fill_(2.0)
            else:
                output.fill_(2.0)
            return output

    class CpuStreamOrdered(benchmark_type):
        allow_cpu = True

        def setup(self) -> None:
            self.elements = 16
            self._elements_tensor[0] = self.elements
            self.workspace = OmissionWorkspace(self.elements, False)
            self._workspace = self.workspace

    benchmark = CpuStreamOrdered()
    benchmark.device = torch.device("cpu")
    harness = BenchmarkHarness(config=BenchmarkConfig(
        device=torch.device("cpu"),
        iterations=3,
        warmup=5,
        use_subprocess=False,
        enable_profiling=False,
        enable_memory_tracking=False,
        enforce_environment_validation=False,
    ))
    result = harness.benchmark(benchmark)

    assert benchmark.workspace.prepares == 1
    assert result.timing.iterations == 0
    assert any("left unwritten or non-finite output values" in error for error in result.errors)

    # A later fully written invocation would hide the omission under final-only checks.
    benchmark._workspace = benchmark.workspace
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    assert benchmark.finalize_iteration_metrics() is None
    benchmark.capture_verification_payload()
    torch.testing.assert_close(benchmark.get_verify_output(), torch.full((8, 16), 2.0))
