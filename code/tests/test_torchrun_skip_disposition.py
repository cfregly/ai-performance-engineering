"""Only the ranks that actually exit for a capability can skip a torchrun."""

import importlib
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.distributed.elastic.multiprocessing.errors import ChildFailedError, ProcessFailure

from core.benchmark.skip_reason import extract_torchrun_skip_reason, torchrun_skip_record
from core.harness.benchmark_harness import BenchmarkConfig


@pytest.mark.parametrize(
    ("exit_codes", "skip_ranks", "expected"),
    [
        ({0: 3}, [0], "requires a second device"),
        ({0: 3, 1: 3}, [0, 1], "requires a second device"),
        ({0: 3, 1: 1}, [0], None),
        ({1: 3}, [0], None),
        ({0: 1}, [0], None),
        ({0: 3}, [0, 0], None),
        ({0: 3}, [], None),
    ],
)
def test_elastic_skip_uses_actual_failed_rank_and_exit_code(exit_codes, skip_ranks, expected):
    failures = {
        rank: ProcessFailure(local_rank=rank, pid=rank + 100, exitcode=status, error_file="")
        for rank, status in exit_codes.items()
    }
    elastic_error = ChildFailedError("core.harness.torchrun_wrapper", failures)
    stderr = "ChildFailedError:\n" + str(elastic_error)
    stdout = "\n".join([
        "WARNING: SKIPPED: a line from a different phase",
        *(torchrun_skip_record(rank, "requires a second device") for rank in skip_ranks),
    ])
    assert extract_torchrun_skip_reason(stdout, stderr, exit_code=1, used_elastic=True) == expected


def test_single_process_skip_requires_its_exit_code():
    stdout = torchrun_skip_record(0, "requires a second device")
    assert extract_torchrun_skip_reason(stdout, "", exit_code=3, used_elastic=False) == "requires a second device"
    assert extract_torchrun_skip_reason(stdout, "", exit_code=1, used_elastic=False) is None


@pytest.mark.parametrize(
    "module_name",
    [
        "ch04.baseline_symmetric_memory_perf_multigpu",
        "ch04.optimized_symmetric_memory_perf_multigpu",
        "ch04.baseline_gradient_fusion_multigpu",
        "ch04.optimized_gradient_fusion_multigpu",
    ],
)
def test_chapter4_receipt_uses_the_worker_count_the_launcher_will_use(module_name, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    benchmark = importlib.import_module(module_name).get_benchmark()

    with pytest.raises(RuntimeError, match="world_size >= 2"):
        benchmark.get_torchrun_spec(BenchmarkConfig(nproc_per_node=None))



@pytest.mark.parametrize("elastic", (False, True), ids=("direct-wrapper", "elastic"))
@pytest.mark.parametrize("capability", (False, True), ids=("hard-failure", "capability-skip"))
def test_worker_helper_reports_capability_through_the_real_wrapper(
    tmp_path: Path, elastic: bool, capability: bool
) -> None:
    code_root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
    }
    if capability:
        target = ["--aisp-target-module", "ch04.barrier_straggler_multigpu"]
    else:
        script = tmp_path / "hard_failure.py"
        script.write_text(
            "from ch04.distributed_helper import run_main_with_skip_status\n"
            "def main():\n"
            "    print('SKIPPED: stale diagnostic from setup', flush=True)\n"
            "    raise RuntimeError('hard worker failure')\n"
            "raise SystemExit(run_main_with_skip_status(main))\n",
            encoding="utf-8",
        )
        target = ["--aisp-target-script", str(script)]
    command = [sys.executable]
    if elastic:
        command.extend([
            "-m", "torch.distributed.run",
            "--nproc-per-node=1",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1",
        ])
    command.extend(["-m", "core.harness.torchrun_wrapper", "--aisp-expected-torch-seed", "42", *target])
    completed = subprocess.run(command, cwd=code_root, env=env, capture_output=True, text=True)

    reason = extract_torchrun_skip_reason(
        completed.stdout, completed.stderr, exit_code=completed.returncode, used_elastic=elastic
    )
    diagnostics = completed.stdout + completed.stderr
    if capability:
        assert completed.returncode == (1 if elastic else 3), diagnostics
        assert reason == "Requires >= 2 GPUs (found 0 GPU)", diagnostics
        assert torchrun_skip_record(0, reason) in completed.stdout.splitlines()
    else:
        assert completed.returncode == 1, diagnostics
        assert reason is None, diagnostics
        assert "hard worker failure" in completed.stderr
        assert "AISP_TORCHRUN_SKIP_V1" not in completed.stdout
