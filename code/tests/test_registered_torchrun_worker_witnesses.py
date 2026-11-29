"""Measured worker devices and the separate admission of a speed comparison."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from core.benchmark.verified_comparison import VerifiedComparisonError
from core.harness.benchmark_harness import compare_benchmarks
from core.harness.benchmark_worker import run_named_entrypoint
from core.harness.torchrun_runtime_provenance import (
    collect_torchrun_measured_devices,
    record_torchrun_measured_devices,
)


CODE_ROOT = Path(__file__).resolve().parents[1]
SURROGATE_PAIRS = (
    ("ch04.baseline_tensor_parallel", "ch04.optimized_tensor_parallel_async"),
    ("ch04.baseline_tensor_parallel_multigpu", "ch04.optimized_tensor_parallel_multigpu"),
    ("ch04.baseline_tensor_parallel_allgather_multigpu", "ch04.optimized_tensor_parallel_allgather_multigpu"),
    ("ch04.baseline_torchcomms", "ch04.optimized_torchcomms"),
    ("ch04.baseline_torchcomms_multigpu", "ch04.optimized_torchcomms_multigpu"),
    ("ch04.baseline_pipeline_parallel_multigpu", "ch04.optimized_pipeline_parallel_multigpu_1f1b"),
    ("ch13.baseline_context_parallel_multigpu", "ch13.optimized_context_parallel_multigpu"),
    ("ch13.baseline_expert_parallel_multigpu", "ch13.optimized_expert_parallel_multigpu"),
    ("ch13.baseline_sequence_parallel_multigpu", "ch13.optimized_sequence_parallel_multigpu"),
)
ZERO2_PAIRS = tuple(
    (f"labs.train_distributed.baseline_zero2{suffix}", f"labs.train_distributed.optimized_zero2{suffix}")
    for suffix in ("", "_multigpu")
)


@pytest.mark.parametrize("baseline_name,optimized_name", [*SURROGATE_PAIRS, *ZERO2_PAIRS])
def test_public_comparison_rejects_actual_registry_surrogate_arms(
    monkeypatch: pytest.MonkeyPatch, baseline_name: str, optimized_name: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    baseline, optimized = (
        import_module(name).get_benchmark() for name in (baseline_name, optimized_name)
    )
    assert baseline.comparison_unavailable_reason == optimized.comparison_unavailable_reason

    def unexpected_measurement(*_args, **_kwargs):
        pytest.fail("The held registry pair started a benchmark")

    with pytest.raises(VerifiedComparisonError, match="comparison_unavailable"):
        compare_benchmarks(
            baseline, optimized, harness=SimpleNamespace(benchmark_with_manifest=unexpected_measurement)
        )


def test_canonical_chapter_leaves_surrogate_pair_unavailable(monkeypatch, tmp_path) -> None:
    from core.harness import run_benchmarks

    chapter = tmp_path / "ch13"
    chapter.mkdir()
    for arm in ("baseline", "optimized"):
        file = f"{arm}_context_parallel_multigpu.py"
        shutil.copyfile(CODE_ROOT / "ch13" / file, chapter / file)

    class ChapterTorch:
        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)

        def __getattr__(self, name):
            return getattr(torch, name)

    def unexpected_measurement(*_args, **_kwargs):
        pytest.fail("The held chapter benchmark reached timing")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(run_benchmarks, "torch", ChapterTorch())
    monkeypatch.setattr(run_benchmarks, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(run_benchmarks, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks, "reset_cuda_state", lambda **_kwargs: None)
    monkeypatch.setattr(run_benchmarks, "reset_gpu_state", lambda: None)
    monkeypatch.setattr(run_benchmarks, "clean_build_directories", lambda _path: None)
    monkeypatch.setattr(run_benchmarks.BenchmarkHarness, "benchmark_with_manifest", unexpected_measurement)
    result = run_benchmarks.test_chapter(
        chapter, only_examples=["context_parallel_multigpu"], iterations=1, warmup=5,
        enforce_environment_validation=False, validity_profile="portable",
    )
    entry, = result["benchmarks"]
    assert entry["status"] == "comparison_unavailable", entry
    assert "no rank-bound input and output receipt" in entry["error"]
    assert entry.get("best_speedup") is None and not entry["optimizations"]


@pytest.mark.parametrize(
    "name",
    [
        "baseline_fsdp_multigpu", "optimized_fsdp2_multigpu", "baseline_ddp_flash_multigpu",
        "optimized_ddp_compression_multigpu_int8", "baseline_pipeline_gpipe_multigpu",
    ],
)
def test_training_registry_keeps_existing_hard_gate(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    benchmark = import_module(f"labs.train_distributed.{name}").get_benchmark()
    with pytest.raises(RuntimeError, match="verification|unavailable"):
        benchmark.get_torchrun_spec()


class _CpuWorkerTorch:
    def __init__(self):
        stream = SimpleNamespace(wait_stream=lambda _other: None)
        self.cuda = SimpleNamespace(
            manual_seed_all=lambda _seed: None,
            synchronize=lambda _device=None: None,
            set_device=lambda _device: None,
            Stream=lambda **_kwargs: stream,
            current_stream=lambda *_args: stream,
            stream=lambda _stream: nullcontext(),
        )

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def device(_requested):
        return torch.device("cpu")

    @staticmethod
    def tensor(data, **kwargs):
        return torch.tensor(data, **{**kwargs, "device": "cpu"})


def _cpu_worker(monkeypatch, module, *, init_name="_init_distributed"):
    calls = []
    work = SimpleNamespace(wait=lambda: None)
    monkeypatch.setattr(module, init_name, lambda: (1, 2, 1))
    monkeypatch.setattr(module, "torch", _CpuWorkerTorch())
    if hasattr(module, "require_min_gpus"):
        monkeypatch.setattr(module, "require_min_gpus", lambda *_args, **_kwargs: None)

    def all_gather(outputs, source, **_kwargs):
        for output in outputs:
            output.copy_(source)
        return work

    def gather_tensor(output, source, **_kwargs):
        output.copy_(source.repeat(2, *([1] * (source.ndim - 1))))
        return work

    def recv(buffer, *_args, **_kwargs):
        buffer.fill_(0.25)
        calls.append(("recv", buffer))
        return work

    def send(tensor, *_args, **_kwargs):
        calls.append(("send", tensor))
        return work

    def batch_send_recv(operations):
        return [op(tensor) for op, tensor in operations]

    def capture_devices(*operands):
        assert events == ["start", "end"]
        calls.append(("witness", operands))
        record_torchrun_measured_devices(*operands)

    @contextmanager
    def timed_range(*_args, **_kwargs):
        events.append("start")
        try:
            yield
        finally:
            events.append("end")

    events = []
    monkeypatch.setattr(module, "nvtx_range", timed_range)
    monkeypatch.setattr(module, "record_torchrun_measured_devices", capture_devices)
    monkeypatch.setattr(dist, "all_gather", all_gather)
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather_tensor)
    monkeypatch.setattr(dist, "all_reduce", lambda *_args, **_kwargs: work)
    monkeypatch.setattr(dist, "recv", recv)
    monkeypatch.setattr(dist, "send", send)
    monkeypatch.setattr(dist, "irecv", recv)
    monkeypatch.setattr(dist, "isend", send)
    monkeypatch.setattr(dist, "P2POp", lambda op, tensor, *_args, **_kwargs: (op, tensor))
    monkeypatch.setattr(dist, "batch_isend_irecv", batch_send_recv)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_to_all", lambda outputs, _inputs: [recv(output) for output in outputs])
    monkeypatch.setattr(dist, "all_to_all_single", lambda output, _input, **_kwargs: recv(output))
    monkeypatch.setattr(dist, "barrier", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    return calls


@pytest.mark.parametrize(
    "name,worker_kwargs",
    [
        ("ch04.baseline_tensor_parallel_multigpu", {"batch": 1, "seq_length": 2, "hidden": 8, "num_layers": 1}),
        ("ch04.optimized_tensor_parallel_multigpu", {"batch": 1, "seq_length": 2, "hidden": 8, "num_layers": 1}),
        ("ch04.baseline_torchcomms_multigpu", {"batch": 1, "hidden": 8}),
        ("ch04.optimized_torchcomms_multigpu", {"batch": 1, "hidden": 8}),
        (
            "ch04.baseline_pipeline_parallel_multigpu",
            {"batch_size": 2, "seq_length": 2, "hidden": 8, "num_layers": 2, "num_micro_batches": 2},
        ),
        (
            "ch04.optimized_pipeline_parallel_multigpu_1f1b",
            {"batch_size": 2, "seq_length": 2, "hidden": 8, "num_layers": 2, "num_micro_batches": 2},
        ),
    ],
)
def test_ch04_timed_worker_registers_live_rank_tensors(monkeypatch, name, worker_kwargs) -> None:
    module = import_module(name)
    calls = _cpu_worker(monkeypatch, module)
    with collect_torchrun_measured_devices(enabled=True) as devices:
        module._run_worker(iters=2, warmup=1, seed=42, **worker_kwargs)
        assert devices == {torch.device("cpu")}
    label, operands = calls[-1]
    assert label == "witness" and all(operand.numel() > 0 for operand in operands)
    if "pipeline" in name:
        assert any(label == "recv" and target is operands[0] for label, target in calls)


@pytest.mark.parametrize("arm", ["baseline", "optimized"])
@pytest.mark.parametrize("family", ["context", "expert", "sequence"])
def test_ch13_registered_entrypoint_witnesses_live_input(monkeypatch, arm, family) -> None:
    module = import_module(f"ch13.{arm}_{family}_parallel_multigpu")
    shared = {
        "context": "context_parallel_benchmark_common",
        "expert": "expert_parallel_common",
        "sequence": "sequence_parallel_benchmark_common",
    }
    worker = import_module(f"ch13.{shared[family]}")
    calls = _cpu_worker(monkeypatch, worker, init_name="init_distributed")
    monkeypatch.setattr(module, "require_min_gpus", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    benchmark = module.get_benchmark()
    monkeypatch.setattr(benchmark, "_prepare_verification_payload", lambda: None)
    spec = benchmark.get_torchrun_spec()
    assert spec.result_callback is None
    assert spec.script_args == ["--module", module.__name__, "--callable", "main", "--"]
    worker_args = [
        "--iters", "2", "--warmup", "1", "--batch-size", "1", "--seq-len", "8",
        "--hidden-size", "8", "--dtype", "fp32",
    ]
    if family == "context":
        worker_args.extend(["--num-heads", "2", "--num-layers", "1"])
    if family == "sequence":
        worker_args.extend(["--ffn-hidden-size", "16", "--num-layers", "1"])

    with collect_torchrun_measured_devices(enabled=True) as devices:
        assert run_named_entrypoint(spec.script_args[1], spec.script_args[3], worker_args) == 0
        assert devices == {torch.device("cpu")}
    label, operands = calls[-1]
    input_shape = (8, 8) if family == "expert" else (1, 4, 8)
    assert label == "witness" and operands[0].shape == input_shape


def test_zero2_witness_precedes_its_separate_correctness_profile(monkeypatch) -> None:
    module = import_module("labs.train_distributed.zero2_common")
    protocol = import_module("labs.train_distributed.zero2_child_protocol")
    monkeypatch.setattr(module, "torch", _CpuWorkerTorch())
    monkeypatch.setattr(module, "require_min_gpus", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(module, "get", lambda _field: 1)
    monkeypatch.setattr(dist, "init_process_group", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(protocol, "result_protocol_requested", lambda: True)
    monkeypatch.setattr(protocol, "required_profile_kind", lambda: protocol.POST_TIMING_PROFILE_KIND)
    monkeypatch.setattr(
        module, "build_training_components",
        lambda model, lr, **_kwargs: (model, torch.optim.SGD(model.parameters(), lr=lr)),
    )
    batches = []
    profiles = []
    training_step = module.training_step

    def capture_step(model, optimizer, x, y, *args, **kwargs):
        result = training_step(model, optimizer, x, y, *args, **kwargs)
        batches.append((x, y, result))
        return result

    def witness(*operands):
        assert len(batches) == 3
        assert all(actual is expected for actual, expected in zip(operands, batches[-1], strict=True))
        record_torchrun_measured_devices(*operands)

    monkeypatch.setattr(module, "training_step", capture_step)
    monkeypatch.setattr(module, "record_torchrun_measured_devices", witness)
    args = module.parse_args(["--steps", "2", "--hidden-size", "8", "--batch-size", "1"])
    with collect_torchrun_measured_devices(enabled=True) as devices:
        def profile(**_kwargs):
            assert devices == {torch.device("cpu")}
            profiles.append(True)

        monkeypatch.setattr(protocol, "run_zero2_result_profile", profile)
        module.run_training(args, optimized=False, multi_gpu=True)
    assert profiles == [True]


def test_standalone_decode_witnesses_last_timed_state_without_a_comparison(monkeypatch) -> None:
    module = import_module("labs.decode_optimization.decode_multigpu_demo")
    monkeypatch.setattr(module, "torch", _CpuWorkerTorch())
    monkeypatch.setattr(module, "resolve_local_rank", lambda: 1)
    monkeypatch.setattr(dist, "init_process_group", lambda **_kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    completed = []

    class CpuDecode:
        def __init__(self, _config):
            pass

        def setup(self):
            self.state_buffer = self.current_tokens = None

        def benchmark_fn(self):
            self.state_buffer = torch.ones(1)
            self.current_tokens = torch.ones(1, dtype=torch.long)
            completed.append((self.state_buffer, self.current_tokens))

    def witness(*tensors):
        assert len(completed) == 3
        assert all(actual is expected for actual, expected in zip(tensors, completed[-1], strict=True))
        record_torchrun_measured_devices(*tensors)

    monkeypatch.setattr(module, "DecodeBenchmark", CpuDecode)
    monkeypatch.setattr(module, "record_torchrun_measured_devices", witness)
    benchmark = module.get_benchmark()
    assert benchmark.get_torchrun_spec().module_name == module.__name__
    with pytest.raises(VerifiedComparisonError, match="comparison_unavailable"):
        compare_benchmarks(benchmark, benchmark)
    with collect_torchrun_measured_devices(enabled=True) as devices:
        module._run_worker(iters=2, warmup=1)
        assert devices == {torch.device("cpu")}
