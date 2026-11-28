from __future__ import annotations

from contextlib import nullcontext
import pickle
from types import SimpleNamespace

import pytest
import torch

from ch13 import memory_profiling
from ch13.baseline_memory_profiling import BaselineMemoryProfilingBenchmark
from ch13.optimized_memory_profiling import OptimizedMemoryProfilingBenchmark
from core.benchmark.verification import hash_verification_inputs
from core.benchmark.verify_runner import VerifyRunner


def test_memory_profiling_verifies_gradients_from_the_measured_backward_pass(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    arms = (BaselineMemoryProfilingBenchmark(), OptimizedMemoryProfilingBenchmark())
    try:
        with torch.random.fork_rng(devices=[]):
            for arm in arms:
                torch.manual_seed(42)
                arm.device = torch.device("cpu")
                arm.batch_size = 2
                arm.hidden_dim = 8
                arm.setup()
                arm.benchmark_fn()
                arm.capture_verification_payload()

        baseline, optimized = arms
        assert hash_verification_inputs(baseline.get_verify_inputs()) == hash_verification_inputs(
            optimized.get_verify_inputs()
        )
        outputs = baseline.get_verify_output()
        checkpointed_outputs = optimized.get_verify_output()
        runner = VerifyRunner()
        assert runner.compare_perf_outputs(
            outputs, checkpointed_outputs, baseline.get_output_tolerance()
        ).passed
        assert set(outputs) == {
            "loss", "predictions", "gradient.fc1.weight", "gradient.fc1.bias",
            "gradient.fc2.weight", "gradient.fc2.bias",
        }

        optimized.model.fc1.weight.grad = None
        with pytest.raises(RuntimeError, match="did not produce a gradient for fc1.weight"):
            optimized.capture_verification_payload()
    finally:
        for arm in arms:
            arm.teardown()



@pytest.fixture
def standalone_memory_demo(monkeypatch):
    device = torch.device("cuda", 1)
    state = SimpleNamespace(
        recording=False,
        history=[],
        fail_snapshot=False,
        snapshot={"segments": [{}, {}], "device_traces": [[], []]},
    )

    def record_history(enabled, context, stacks, max_entries, *_args):
        state.history.append((enabled, context, stacks, max_entries))
        state.recording = enabled is not None

    def take_snapshot(_options):
        assert state.recording
        if state.fail_snapshot:
            raise RuntimeError("snapshot failed")
        return state.snapshot

    def device_value(value):
        def get_value(requested):
            assert requested == device
            return value
        return get_value

    def cpu_tensor_factory(factory):
        def make_tensor(*args, device=None, **kwargs):
            assert device == torch.device("cuda", 1)
            return factory(*args, device="cpu", **kwargs)
        return make_tensor

    module_to = torch.nn.Module.to

    def module_to_cpu(module, requested):
        assert requested == device
        return module_to(module, torch.device("cpu"))

    monkeypatch.setattr(torch._C, "_cuda_record_memory_history", record_history, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_memorySnapshot", take_snapshot, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", device_value(None))
    monkeypatch.setattr(torch.cuda, "memory_allocated", device_value(12_000_000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", device_value(16_000_000))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", device_value(14_000_000))
    monkeypatch.setattr(torch.cuda, "memory_stats", device_value({}))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        device_value(SimpleNamespace(
            name="NVIDIA RTX PRO 6000 Blackwell", major=12, minor=0,
            total_memory=96_000_000_000, L2_cache_size=32 * 1024**2,
        )),
    )
    monkeypatch.setattr(memory_profiling, "get_preferred_device", lambda: (torch.device("cuda"), None))
    monkeypatch.setattr(torch.nn.Module, "to", module_to_cpu)
    monkeypatch.setattr(torch, "randn", cpu_tensor_factory(torch.randn))
    monkeypatch.setattr(torch, "randint", cpu_tensor_factory(torch.randint))
    return state


def test_cuda_memory_features_use_modern_history_and_observe_selected_device(
    standalone_memory_demo, monkeypatch, capsys
) -> None:
    state = standalone_memory_demo
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fail_if_changed(*_args):
        pytest.fail("Demonstrating attention settings must preserve the backend configuration")

    attention_flags = {}
    for name in ("flash", "mem_efficient", "math", "cudnn"):
        getter = getattr(torch.backends.cuda, f"{name}_sdp_enabled")
        attention_flags[name] = getter()
        monkeypatch.setattr(torch.backends.cuda, f"enable_{name}_sdp", fail_if_changed)

    class Events(list):
        def table(self, *, sort_by, row_limit):
            assert sort_by == "self_cuda_memory_usage" and row_limit == 3
            return "fixture event table"

    def profile(**kwargs):
        assert kwargs["activities"] == [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        assert not state.recording
        return nullcontext(SimpleNamespace(key_averages=lambda: Events(["one"])))

    monkeypatch.setattr(torch.profiler, "profile", profile)
    memory_profiling.demonstrate_pytorch_29_memory_features()

    assert state.history[0] == ("all", "all", "python", 10_000)
    assert [call[0] for call in state.history] == ["all", None]
    assert not state.recording
    assert {
        name: getattr(torch.backends.cuda, f"{name}_sdp_enabled")() for name in attention_flags
    } == attention_flags
    output = capsys.readouterr().out
    assert "process snapshot contains 2 CUDA allocator segments" in output
    assert "NVIDIA RTX PRO 6000 Blackwell on cuda:1, compute capability 12.0" in output
    assert "Total device memory 96.0 GB" in output
    assert "PyTorch allocations 12.0 MB" in output
    assert "L2 cache 32.0 MiB" in output
    assert "PyTorch selects a backend for each attention call" in output
    assert "FlashAttention-3" not in output and "TB/s" not in output


@pytest.mark.parametrize("demo", (
    memory_profiling.demonstrate_memory_profiling,
    memory_profiling.demonstrate_pytorch_29_memory_features,
))
def test_cuda_memory_demo_stops_recording_when_snapshot_fails(
    demo, standalone_memory_demo, monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    if demo is memory_profiling.demonstrate_pytorch_29_memory_features:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    state = standalone_memory_demo
    state.fail_snapshot = True

    with pytest.raises(RuntimeError, match="snapshot failed"):
        demo()

    assert [call[0] for call in state.history] == ["all", None]
    assert not state.recording
    assert not tuple(tmp_path.iterdir())


def test_cuda_memory_profiling_writes_a_pickle_in_the_working_directory(
    standalone_memory_demo, monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    state = standalone_memory_demo
    memory_profiling.demonstrate_memory_profiling()

    snapshot_path = tmp_path / "memory_snapshot.pickle"
    assert list(tmp_path.iterdir()) == [snapshot_path]
    assert pickle.loads(snapshot_path.read_bytes()) == state.snapshot
    assert state.history[0] == ("all", "all", "all", 200_000)
    assert [call[0] for call in state.history] == ["all", None]
    assert not state.recording
