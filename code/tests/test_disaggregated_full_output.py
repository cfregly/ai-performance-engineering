"""Execute both inference phases; verification must retain every phase output."""

from pathlib import Path
import sys

import pytest
import torch
import torch.distributed as dist

from ch04.baseline_disaggregated import BaselineDisaggregatedBenchmark
from ch04.optimized_disaggregated import OptimizedDisaggregatedBenchmark
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verified_comparison import VerifiedComparisonError, require_matching_python_inputs
from core.harness.benchmark_harness import BenchmarkHarness
from tests.protection_test_utils import preserve_rng_state


PHASES = ("prefill", "decode")
INPUT_NAMES = {
    *PHASES,
    *(f"{phase}.fc{layer}.{kind}" for phase in PHASES for layer in (1, 2) for kind in ("weight", "bias")),
}


@pytest.fixture(autouse=True)
def _restore_rng_after_test(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with preserve_rng_state():
        yield


def _setup_cpu_benchmark(benchmark, seed: int) -> None:
    benchmark.device = torch.device("cpu")
    benchmark.batch_size = 1
    benchmark.prefill_len = 3
    torch.manual_seed(seed)
    benchmark.setup()


def _run_and_capture(benchmark) -> None:
    prepare = getattr(benchmark, "prepare_timed_iteration", None)
    if prepare is not None:
        prepare()
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()
    inputs = benchmark.get_verify_inputs()
    assert inputs.keys() == INPUT_NAMES
    benchmark._verification_input_hashes = hash_verification_inputs(inputs)


@pytest.mark.parametrize("seed", [42, 1042])
def test_full_prefill_and_decode_outputs_match_and_refresh(seed):
    benchmarks = [BaselineDisaggregatedBenchmark(), OptimizedDisaggregatedBenchmark()]
    try:
        for benchmark in benchmarks:
            _setup_cpu_benchmark(benchmark, seed)
            _run_and_capture(benchmark)
        baseline, optimized = benchmarks
        assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True
        assert not optimized.get_config().enable_cuda_graph
        assert "fixed-shape CUDA graph replay" in optimized.get_story_metadata()["comparison_reason"]
        for benchmark, same_storage in ((baseline, True), (optimized, False)):
            inputs = benchmark.get_verify_inputs()
            prefill_ptr = inputs["prefill.fc1.weight"].data_ptr()
            decode_ptr = inputs["decode.fc1.weight"].data_ptr()
            assert (prefill_ptr == decode_ptr) == same_storage
        left, right = [benchmark.get_verify_output() for benchmark in benchmarks]
        assert left.shape == right.shape == (1, 4, 256)
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-5)
        original = left.clone()
        for benchmark in benchmarks:
            benchmark.prefill_input.add_(1)
            benchmark.benchmark_fn()
            benchmark.capture_verification_payload()
            actual = benchmark.get_verify_output()
            assert not torch.equal(actual[:, :3], original[:, :3])
            torch.testing.assert_close(actual[:, 3:], original[:, 3:], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            benchmarks[0].get_verify_output(), benchmarks[1].get_verify_output(),
            rtol=1e-5, atol=1e-5,
        )
    finally:
        for benchmark in benchmarks:
            benchmark.teardown()


@pytest.mark.parametrize("changed_phase", PHASES)
def test_disaggregated_comparison_rejects_masked_weight_change(changed_phase: str) -> None:
    baseline, optimized = BaselineDisaggregatedBenchmark(), OptimizedDisaggregatedBenchmark()
    try:
        for benchmark in (baseline, optimized):
            _setup_cpu_benchmark(benchmark, seed=42)
        with torch.no_grad():
            for model in (baseline.model, optimized.prefill_model, optimized.decode_model):
                model.fc2.weight[:, 0].zero_()
        for benchmark in (baseline, optimized):
            _run_and_capture(benchmark)
        assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True

        replica = optimized.prefill_model if changed_phase == "prefill" else optimized.decode_model
        with torch.no_grad():
            replica.fc1.weight[0, 0].add_(4)
        for benchmark in (baseline, optimized):
            _run_and_capture(benchmark)

        torch.testing.assert_close(baseline.get_verify_output(), optimized.get_verify_output(), rtol=0.0, atol=0.0)
        with pytest.raises(VerifiedComparisonError) as error:
            require_matching_python_inputs(baseline, optimized)
        assert error.value.code == "input_values_mismatch"
        assert error.value.evidence["mismatched_inputs"] == [f"{changed_phase}.fc1.weight"]
    finally:
        baseline.teardown()
        optimized.teardown()


def test_disaggregated_receipt_keeps_the_consumed_cached_weight() -> None:
    benchmark = OptimizedDisaggregatedBenchmark()
    try:
        _setup_cpu_benchmark(benchmark, seed=42)
        _run_and_capture(benchmark)
        expected_output = benchmark.get_verify_output()
        original_weight = benchmark.prefill_model.fc1.weight.detach()
        replacement = torch.nn.Parameter(torch.zeros_like(original_weight))
        benchmark.prefill_model.fc1.weight = replacement

        _run_and_capture(benchmark)

        receipt = benchmark.get_verify_inputs()["prefill.fc1.weight"]
        assert receipt.data_ptr() == original_weight.data_ptr()
        assert receipt.data_ptr() != replacement.data_ptr()
        torch.testing.assert_close(benchmark.get_verify_output(), expected_output, rtol=0.0, atol=0.0)
    finally:
        benchmark.teardown()


def test_setup_warmup_cannot_publish_phase_outputs() -> None:
    optimized = OptimizedDisaggregatedBenchmark()
    try:
        _setup_cpu_benchmark(optimized, seed=42)
        assert optimized._phase_output_buffers is not None
        assert all(torch.isfinite(buffer).all() for buffer in optimized._phase_output_buffers)
        with pytest.raises(RuntimeError, match="did not produce both phase outputs"):
            optimized.capture_verification_payload()
    finally:
        optimized.teardown()


class _OmitOneDisaggregatedPhase(OptimizedDisaggregatedBenchmark):
    """Leave the selected phase's reusable buffer untouched."""

    omit_next_eager_phase: str | None = None
    omit_phase_during_capture: str | None = None

    def _run_phase(self, model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        index = 0 if model is self.prefill_model else 1
        phase = PHASES[index]
        if phase == self.omit_next_eager_phase:
            self.omit_next_eager_phase = None
        elif not (
            phase == self.omit_phase_during_capture
            and torch.cuda.is_current_stream_capturing()
        ):
            return super()._run_phase(model, inputs)
        assert self._phase_output_buffers is not None
        return self._phase_output_buffers[index]


@pytest.mark.parametrize("phase", PHASES)
def test_custom_timing_rejects_unwritten_phase_before_a_later_sample(phase: str) -> None:
    baseline = BaselineDisaggregatedBenchmark()
    optimized = _OmitOneDisaggregatedPhase()
    try:
        for arm in (baseline, optimized):
            _setup_cpu_benchmark(arm, seed=42)
            _run_and_capture(arm)
        assert require_matching_python_inputs(baseline, optimized)["input_values_match"]
        torch.testing.assert_close(
            baseline.get_verify_output(), optimized.get_verify_output(), rtol=1e-5, atol=1e-5,
        )

        config = optimized.get_config()
        config.device = torch.device("cpu")
        config.iterations = 2
        config.warmup = 0
        # This diagnostic exercises the real timing hooks on macOS as well.
        config.enforce_environment_validation = False
        harness = BenchmarkHarness(config=config)
        index = PHASES.index(phase)
        assert optimized._phase_output_buffers is not None
        previously_written = optimized._phase_output_buffers[index]
        assert torch.isfinite(previously_written).all()
        optimized.omit_next_eager_phase = phase

        with pytest.raises(RuntimeError, match=f"{phase} output was not completely written"):
            harness._benchmark_without_profiling(optimized.benchmark_fn, config)

        assert optimized.omit_next_eager_phase is None
        assert torch.isnan(previously_written).all()
        with pytest.raises(RuntimeError, match=f"{phase} output was not completely written"):
            optimized.capture_verification_payload()

        times, _ = harness._benchmark_without_profiling(optimized.benchmark_fn, config)
        assert len(times) == 2
        optimized.capture_verification_payload()
        torch.testing.assert_close(
            baseline.get_verify_output(), optimized.get_verify_output(), rtol=1e-5, atol=1e-5,
        )
    finally:
        baseline.teardown()
        optimized.teardown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires an NVIDIA GPU")
@pytest.mark.parametrize("omitted_phase", (None, *PHASES))
def test_cuda_graph_measured_replay_writes_each_phase(omitted_phase: str | None) -> None:
    baseline = BaselineDisaggregatedBenchmark()
    optimized = _OmitOneDisaggregatedPhase()
    optimized.omit_phase_during_capture = omitted_phase
    try:
        for arm in (baseline, optimized):
            arm.device = torch.device("cuda")
            arm.batch_size = 1
            arm.prefill_len = 3
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            arm.setup()
        _run_and_capture(baseline)
        assert optimized._phase_graph is not None
        assert optimized._captured_phase_inputs is not None
        assert optimized._phase_output_buffers is not None
        for buffer in optimized._phase_output_buffers:
            assert torch.isfinite(buffer).all()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        def replay() -> float:
            optimized.prepare_timed_iteration()
            start.record()
            optimized.benchmark_fn()
            end.record()
            end.synchronize()
            optimized.finalize_iteration_metrics()
            return start.elapsed_time(end)

        if omitted_phase is not None:
            with pytest.raises(RuntimeError, match=f"{omitted_phase} output was not completely written"):
                replay()
            return
        graph_prefill = optimized.prefill_input
        assert graph_prefill is not None
        graph_decode_bias = optimized.decode_model.fc2.bias
        assert graph_decode_bias is not None
        optimized.prefill_input = torch.zeros_like(graph_prefill)
        optimized.decode_model.fc2.bias = torch.nn.Parameter(torch.zeros_like(graph_decode_bias))
        assert replay() > 0
        assert replay() > 0
        optimized.capture_verification_payload()
        inputs = optimized.get_verify_inputs()
        assert inputs["prefill"].data_ptr() == graph_prefill.data_ptr()
        assert inputs["decode.fc2.bias"].data_ptr() == graph_decode_bias.data_ptr()
        optimized._verification_input_hashes = hash_verification_inputs(inputs)
        assert require_matching_python_inputs(baseline, optimized)["input_values_match"]
        torch.testing.assert_close(
            baseline.get_verify_output(), optimized.get_verify_output(), rtol=1e-5, atol=1e-5,
        )
    finally:
        baseline.teardown()
        optimized.teardown()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU Gloo is required for DDP wrapping")
def test_disaggregated_ddp_phase_parameters_use_the_unwrapped_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    baseline, optimized = BaselineDisaggregatedBenchmark(), OptimizedDisaggregatedBenchmark()
    group_started = False
    try:
        for benchmark in (baseline, optimized):
            _setup_cpu_benchmark(benchmark, seed=42)
        store = dist.FileStore(str(tmp_path / "disaggregated-cpu-ddp"), 1)
        dist.init_process_group("gloo", store=store, world_size=1, rank=0)
        group_started = True
        baseline.model = torch.nn.parallel.DistributedDataParallel(baseline.model)
        optimized.prefill_model = torch.nn.parallel.DistributedDataParallel(optimized.prefill_model)
        optimized.decode_model = torch.nn.parallel.DistributedDataParallel(optimized.decode_model)
        for benchmark in (baseline, optimized):
            benchmark.is_distributed = True
            _run_and_capture(benchmark)

        assert require_matching_python_inputs(baseline, optimized)["input_values_match"] is True
        torch.testing.assert_close(baseline.get_verify_output(), optimized.get_verify_output(), rtol=1e-5, atol=1e-5)
    finally:
        if group_started:
            dist.destroy_process_group()
        baseline.teardown()
        optimized.teardown()
