from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from ch04.baseline_nixl_tier_handoff import get_benchmark as get_baseline_benchmark
from ch04.nixl_tier_handoff_tool import main as registered_tool
from ch04.optimized_nixl_tier_handoff import get_benchmark as get_optimized_benchmark
from labs.nccl_nixl_nvshmem import comm_stack_common, run_lab_nccl_nixl_nvshmem
from labs.nccl_nixl_nvshmem.comm_stack_common import TierHandoffBenchmark
from labs.nccl_nixl_nvshmem.run_lab_nccl_nixl_nvshmem import _measure

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ch04_nixl_tier_handoff_wrappers_surface_real_chapter_pair() -> None:
    baseline = get_baseline_benchmark()
    optimized = get_optimized_benchmark()

    assert isinstance(baseline, TierHandoffBenchmark)
    assert isinstance(optimized, TierHandoffBenchmark)
    assert baseline.optimized is False
    assert optimized.optimized is True


def test_ch04_nixl_tier_handoff_optimized_reuses_pack_buffer() -> None:
    source = (
        REPO_ROOT / "labs" / "nccl_nixl_nvshmem" / "comm_stack_common.py"
    ).read_text(encoding="utf-8")
    benchmark_section = source.split("def benchmark_fn", maxsplit=1)[1].split(
        "def capture_verification_payload", maxsplit=1
    )[0]
    capture_section = source.split("def capture_verification_payload", maxsplit=1)[1].split(
        "def teardown", maxsplit=1
    )[0]
    validate_section = source.split("def validate_result", maxsplit=1)[1].split(
        "def apply_target_overrides", maxsplit=1
    )[0]

    assert "self.packed_stage = torch.empty_like(self.gpu_stage)" in source
    assert "self._output_buffer = torch.empty_like(self.gpu_stage)" in source
    assert "self._expected_buffer = torch.empty_like(self.gpu_stage)" in source
    assert "self.dst = torch.empty_like(self.src)" in source
    assert "self.dst = torch.zeros_like(self.src)" not in source
    assert "self.dst.zero_()" not in benchmark_section
    assert "packed = self.src.index_select(0, self.selected_idx)" not in benchmark_section
    assert "src = self.src" in benchmark_section
    assert "dst = self.dst" in benchmark_section
    assert "selected_idx = self.selected_idx" in benchmark_section
    assert "packed_stage = self.packed_stage" in benchmark_section
    assert "copy_stream = self.copy_stream" in benchmark_section
    assert "copy_ready = self.copy_ready" in benchmark_section
    assert "current_stream = torch.cuda.current_stream(self.device)" in benchmark_section
    assert "torch.index_select(src, 0, selected_idx, out=packed_stage)" in benchmark_section
    assert "copy_stream.wait_stream(current_stream)" in benchmark_section
    assert "current_stream.wait_event(copy_ready)" in benchmark_section
    assert "torch.cuda.current_stream().wait_event(self.copy_ready)" not in benchmark_section
    assert "self.output = self.dst.index_select(0, self.selected_idx)" not in benchmark_section
    assert "torch.index_select(self.dst, 0, self.selected_idx, out=self._output_buffer)" in benchmark_section
    assert "selected_source = self.src.index_select(0, self.selected_idx)" not in capture_section
    assert "expected = self.src.index_select(0, self.selected_idx)" not in validate_section
    assert "torch.index_select(self.src, 0, self.selected_idx, out=self._expected_buffer)" not in capture_section
    assert '"src": self.src' in capture_section
    assert '"selected_idx": self.selected_idx' in capture_section
    assert "output=self.output" in capture_section
    assert "torch.index_select(self.src, 0, self.selected_idx, out=self._expected_buffer)" in validate_section
    assert "self.selected_idx.cpu().tolist()" not in source
    assert ".cpu().tolist()" not in benchmark_section
    assert "selected_copy_pairs = self.selected_copy_pairs" in benchmark_section
    assert "self.selected_cpu = [int(idx) for idx in selected_cpu.tolist()] if not self.optimized else None" in source
    assert "self.selected_copy_pairs = list(enumerate(self.selected_cpu)) if not self.optimized else None" in source
    assert "for slot, block_idx in selected_copy_pairs:" in benchmark_section
    assert "for slot, block_idx in enumerate(selected_cpu):" not in benchmark_section
    assert "self.baseline_copy_ready: Optional[torch.cuda.Event] = None" in source
    assert "self.baseline_copy_ready = torch.cuda.Event() if not self.optimized else None" in source
    assert "copy_ready.synchronize()" in benchmark_section
    assert "torch.cuda.synchronize(self.device)" not in benchmark_section


def test_nccl_nixl_runner_measure_cuda_path_uses_single_event_bracket(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    calls = []
    start = SimpleNamespace(
        record=lambda stream: calls.append(("start", stream)),
        elapsed_time=lambda end: 6.0,
    )
    end = SimpleNamespace(
        record=lambda stream: calls.append(("end", stream)),
        synchronize=lambda: calls.append("end_sync"),
    )
    events = iter((start, end))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda selected: calls.append(("sync", selected)))
    monkeypatch.setattr(torch.cuda, "Event", lambda *, enable_timing: next(events))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda selected: selected)
    benchmark = SimpleNamespace(device=device, benchmark_fn=lambda: calls.append("run"))
    assert _measure(benchmark, warmup=1, iterations=3) == 2.0
    assert calls == ["run", ("sync", device), ("start", device), "run", "run", "run", ("end", device), "end_sync"]
    benchmark.device = torch.device("cpu")
    with pytest.raises(RuntimeError, match="CUDA is required"):
        _measure(benchmark, warmup=1, iterations=3)
    assert calls.count("run") == 4


@pytest.mark.parametrize(("gpu_count", "dependencies"), [(0, False), (1, True), (2, False), (2, True)])
def test_registered_nixl_probe_reports_real_capability(
    gpu_count: int, dependencies: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu_count > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpu_count)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda ordinal: f"CUDA control {ordinal}")
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: dependencies)
    monkeypatch.setattr(comm_stack_common, "_repo_nccl_tests_binary", lambda: None)
    monkeypatch.setattr(comm_stack_common, "shutil", SimpleNamespace(
        which=lambda name: f"/fixture/{name}" if dependencies else None,
    ))
    monkeypatch.setattr(comm_stack_common, "importlib", SimpleNamespace(
        util=SimpleNamespace(find_spec=lambda _name: object() if dependencies else None),
    ))
    monkeypatch.setattr(comm_stack_common, "symmetric_memory_available", lambda: dependencies)
    monkeypatch.setattr(comm_stack_common, "_find_nvshmem_launcher", lambda: "/fixture/nvshmemrun" if dependencies else None)
    monkeypatch.setattr(sys, "argv", ["ch04-nixl-tier-handoff", "--mode", "probe", "--json"])

    assert registered_tool() == 0
    probe = json.loads(capsys.readouterr().out)
    assert probe["gpu_count"] == gpu_count
    assert probe["cuda_available"] is (gpu_count > 0)
    assert probe["gpu_name"] == ("CUDA control 0" if gpu_count else None)
    assert probe["can_run_multi_gpu_nccl"] is (gpu_count == 2 and dependencies)
    assert probe["can_run_nvshmem_one_sided"] is (gpu_count == 2 and dependencies)
    recommendation = probe["recommended_local_path"]
    blockers = " ".join(probe["blockers"])
    if gpu_count == 0:
        assert recommendation.startswith("Use a CUDA host")
        assert "This host has 0 GPUs" in blockers
    elif gpu_count == 1:
        assert "CUDA device 0" in recommendation
        assert "This host has 1 GPU" in blockers
        assert "prerequisites for separate multi-GPU" not in recommendation
    else:
        assert "This host has 2 GPUs" in recommendation
        assert "need at least two GPUs" not in blockers
        if dependencies:
            assert "multi-GPU NCCL and NVSHMEM validation" in recommendation
        else:
            assert "The PyTorch NCCL backend is unavailable" in blockers
            assert "all_reduce_perf executable is unavailable" in blockers
            assert "symmetric memory is unavailable" in blockers
            assert "prerequisites for separate multi-GPU" not in recommendation
    if not dependencies:
        assert "NIXL Python bindings are not importable" in blockers
        assert "NVSHMEM launcher is unavailable" in blockers


@pytest.mark.parametrize("mode", ["compare", "sweep"])
def test_registered_nixl_compare_and_sweep_reject_failed_outputs(
    mode: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def arm(output: float, validation_error: str | None) -> SimpleNamespace:
        return SimpleNamespace(
            output=torch.tensor([output]),
            set_workload=lambda _: None,
            setup=lambda: None,
            teardown=lambda: None,
            validate_result=lambda: validation_error,
            get_custom_metrics=lambda: {},
        )

    runner = run_lab_nccl_nixl_nvshmem
    timings = iter((2.0, 1.0))
    monkeypatch.setattr(runner, "probe_communication_stack", lambda: {"gpu_count": 1})
    monkeypatch.setattr(runner, "get_baseline_benchmark", lambda: arm(1.0, None))
    monkeypatch.setattr(runner, "get_optimized_benchmark", lambda: arm(2.0, "Selected blocks changed"))
    monkeypatch.setattr(runner, "_measure", lambda *_args, **_kwargs: next(timings))
    monkeypatch.setattr(sys, "argv", [
        "ch04-nixl-tier-handoff", "--mode", mode, "--no-lock-gpu-clocks", "--sweep-selected-blocks", "2", "--json",
    ])

    assert registered_tool() == 1
    payload = json.loads(capsys.readouterr().out)
    row = payload["rows"][0] if mode == "sweep" else payload
    assert row["status"] == "failed_verification"
    assert row["speedup"] is None
    assert row["max_abs_diff"] == 1.0
    assert row["comparison_error"] == "Measured outputs differ"
    assert row["baseline_validation_error"] is None
    assert row["optimized_validation_error"] == "Selected blocks changed"


def test_nixl_tier_handoff_requires_the_measured_writable_buffer() -> None:
    benchmark = TierHandoffBenchmark(optimized=False)
    benchmark.src = torch.tensor([[1.0], [2.0]])
    benchmark.selected_idx = torch.tensor([1])
    benchmark._expected_buffer = torch.empty(1, 1)
    benchmark._output_buffer = torch.tensor([[2.0]])
    benchmark.output = benchmark._output_buffer.clone()
    assert benchmark.validate_result() == "Output did not come from the measured handoff buffer"
    benchmark.output = benchmark._output_buffer
    assert benchmark.validate_result() is None
    assert run_lab_nccl_nixl_nvshmem._compare_outputs(benchmark.output, benchmark.output.clone()) == (0.0, None)
    assert run_lab_nccl_nixl_nvshmem._compare_outputs(benchmark.output, benchmark.output.view(1, 1)) == (
        None, "Measured outputs share storage",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for ch04 nixl tier handoff benchmark")
def test_ch04_nixl_tier_handoff_pair_matches_selected_blocks() -> None:
    baseline = get_baseline_benchmark()
    optimized = get_optimized_benchmark()

    baseline.setup()
    optimized.setup()
    try:
        baseline.benchmark_fn()
        optimized.benchmark_fn()
        assert baseline.output is not None
        assert optimized.output is not None
        assert baseline.validate_result() is None
        assert optimized.validate_result() is None
        assert torch.equal(baseline.output, optimized.output)
    finally:
        baseline.teardown()
        optimized.teardown()
