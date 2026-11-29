import importlib.util
import subprocess
import sys
from pathlib import Path
from shlex import quote

import pytest

from core.benchmark import cuda_binary_benchmark
from core.benchmark.cuda_binary_benchmark import _run_subprocess_capture
from core.harness import run_benchmarks


class _DummyExpectationsStore:
    def __init__(self, chapter_dir: Path, *_args, **_kwargs) -> None:
        self.path = chapter_dir / "expectations_test.json"

    def save(self) -> None:
        return None

    def get_entry(self, _key: str) -> None:
        return None


@pytest.mark.parametrize(
    ("capability", "architecture"),
    [
        ((10, 0), "sm_100"),
        ((10, 3), "sm_103"),
        ((12, 0), "sm_120"),
        ((12, 1), "sm_121"),
    ],
)
def test_cuda_binary_arch_detection_uses_exact_supported_capabilities(
    capability: tuple[int, int],
    architecture: str,
    monkeypatch,
) -> None:
    monkeypatch.setattr(cuda_binary_benchmark.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        cuda_binary_benchmark.torch.cuda,
        "get_device_capability",
        lambda: capability,
    )

    assert cuda_binary_benchmark.detect_supported_arch() == architecture


@pytest.mark.parametrize("capability", [(9, 0), (10, 1), (12, 2)])
def test_cuda_binary_arch_detection_rejects_unconfigured_capabilities(
    capability: tuple[int, int],
    monkeypatch,
) -> None:
    monkeypatch.setattr(cuda_binary_benchmark.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        cuda_binary_benchmark.torch.cuda,
        "get_device_capability",
        lambda: capability,
    )

    with pytest.raises(RuntimeError, match="Unsupported compute capability"):
        cuda_binary_benchmark.detect_supported_arch()


def test_cuda_binary_wrapper_preserves_exit_three_skip_reason(
    tmp_path: Path,
    monkeypatch,
) -> None:
    executable = tmp_path / "skip_cuda_binary"
    executable.touch()
    benchmark = object.__new__(cuda_binary_benchmark.CudaBinaryBenchmark)
    benchmark.exec_path = executable
    benchmark.chapter_dir = tmp_path
    benchmark.timeout_seconds = 5
    benchmark.run_args = []

    monkeypatch.setattr(
        cuda_binary_benchmark,
        "_run_subprocess_capture",
        lambda args, **_kwargs: subprocess.CompletedProcess(
            args=args,
            returncode=3,
            stdout="SKIPPED: unsupported architecture\n",
            stderr="",
        ),
    )

    with pytest.raises(RuntimeError) as exc_info:
        benchmark._run_once()

    assert str(exc_info.value) == "SKIPPED: unsupported architecture"


def test_cuda_binary_verify_preserves_exit_three_skip_reason(
    tmp_path: Path,
    monkeypatch,
) -> None:
    executable = tmp_path / "skip_cuda_binary_verify"
    executable.touch()
    benchmark = object.__new__(cuda_binary_benchmark.CudaBinaryBenchmark)
    benchmark._verify_exec_path = executable
    benchmark.chapter_dir = tmp_path
    benchmark.timeout_seconds = 5
    benchmark.run_args = []

    monkeypatch.setattr(
        cuda_binary_benchmark,
        "_run_subprocess_capture",
        lambda args, **_kwargs: subprocess.CompletedProcess(
            args=args,
            returncode=3,
            stdout="SKIPPED: unsupported architecture\n",
            stderr="",
        ),
    )

    with pytest.raises(RuntimeError) as exc_info:
        benchmark._run_verify()

    assert str(exc_info.value) == "SKIPPED: unsupported architecture"


def test_cuda_binary_checksum_cannot_supply_measured_outputs(monkeypatch) -> None:
    benchmark = object.__new__(cuda_binary_benchmark.CudaBinaryBenchmark)
    benchmark._last_result = object()
    benchmark._verify_checksum = 123.0

    def reject_checksum_build() -> None:
        pytest.fail("Timed-output verification must not invoke the checksum build")

    monkeypatch.setattr(benchmark, "run_verify", reject_checksum_build)

    with pytest.raises(RuntimeError, match="^Native benchmark has no measured output capture"):
        benchmark.get_verify_output()


def test_test_chapter_impl_uses_cuda_wrapper_detector_without_nameerror(tmp_path, monkeypatch):
    chapter_dir = tmp_path / "ch03"
    chapter_dir.mkdir()
    baseline_path = chapter_dir / "baseline_pageable_copy.py"
    baseline_path.write_text(
        "from core.benchmark.cuda_binary_benchmark import CudaBinaryBenchmark\n"
        "class DemoCudaWrapper(CudaBinaryBenchmark):\n"
        "    cuda_binary_path = 'demo'\n",
        encoding="utf-8",
    )

    detector_calls: list[Path] = []
    original_detector = run_benchmarks.is_cuda_binary_benchmark_file

    def _tracked_detector(path: Path) -> bool:
        detector_calls.append(path)
        return original_detector(path)

    monkeypatch.setattr(run_benchmarks, "is_cuda_binary_benchmark_file", _tracked_detector)
    monkeypatch.setattr(run_benchmarks, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(run_benchmarks, "detect_execution_environment", lambda: {"kind": "test"})
    monkeypatch.setattr(run_benchmarks, "get_git_info", lambda: {"commit": "deadbeef"})
    monkeypatch.setattr(run_benchmarks, "clean_build_directories", lambda _chapter_dir: None)
    monkeypatch.setattr(run_benchmarks, "reset_cuda_state", lambda **_kwargs: None)
    monkeypatch.setattr(run_benchmarks, "reset_gpu_state", lambda: None)
    monkeypatch.setattr(run_benchmarks, "emit_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        run_benchmarks, "start_progress_watchdog", lambda *args, **kwargs: (None, None)
    )
    monkeypatch.setattr(run_benchmarks, "ExpectationsStore", _DummyExpectationsStore)
    monkeypatch.setattr(run_benchmarks.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run_benchmarks.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        run_benchmarks,
        "_discover_chapter_benchmark_pairs",
        lambda *args, **kwargs: ([(baseline_path, [], "pageable_copy")], [], None, 0, 0),
    )

    result = run_benchmarks._test_chapter_impl(chapter_dir, enable_profiling=False)

    assert detector_calls == [baseline_path]
    assert result["status"] == "completed"
    assert result["summary"]["informational"] == 0
    assert len(result["benchmarks"]) == 1
    assert result["benchmarks"][0]["example"] == "pageable_copy"
    assert result["benchmarks"][0]["baseline_file"] == "baseline_pageable_copy.py"


def test_discover_chapter_benchmark_pairs_recognizes_real_cuda_wrapper_files(tmp_path):
    chapter_dir = tmp_path / "ch03"
    chapter_dir.mkdir()
    benchmark_source = (
        "from core.benchmark.cuda_binary_benchmark import CudaBinaryBenchmark\n"
        "from core.harness.benchmark_harness import BaseBenchmark\n"
        "class DemoCudaWrapper(CudaBinaryBenchmark):\n"
        "    cuda_binary_path = 'demo'\n"
        "def get_benchmark() -> BaseBenchmark:\n"
        "    raise RuntimeError('not executed in discovery test')\n"
    )
    baseline_path = chapter_dir / "baseline_pageable_copy.py"
    optimized_path = chapter_dir / "optimized_pageable_copy.py"
    baseline_path.write_text(benchmark_source, encoding="utf-8")
    optimized_path.write_text(benchmark_source, encoding="utf-8")

    python_pairs, cuda_pairs, example_filters, suppressed_alias_pairs, suppressed_variant_opts = (
        run_benchmarks._discover_chapter_benchmark_pairs(chapter_dir, only_cuda=True)
    )

    assert example_filters is None
    assert suppressed_alias_pairs == 0
    assert suppressed_variant_opts == 0
    assert cuda_pairs == []
    assert len(python_pairs) == 1
    assert python_pairs[0][2] == "pageable_copy"
    assert python_pairs[0][0] == baseline_path
    assert python_pairs[0][1] == [optimized_path]
    assert run_benchmarks._is_cuda_wrapper(baseline_path) is True


@pytest.mark.parametrize("warmup", (0, 1))
def test_benchmark_cuda_executable_treats_skip_exit_code_as_skip(tmp_path, warmup):
    executable = tmp_path / "skip_cuda_binary.sh"
    executable.write_text(
        "#!/bin/sh\n"
        "echo 'SKIPPED: cuBLASLt NVFP4 algorithm unavailable on this driver/toolchain.' >&2\n"
        "exit 3\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)

    result = run_benchmarks.benchmark_cuda_executable(executable, iterations=1, warmup=warmup)

    assert result is not None
    assert (
        result.skip_reason
        == "SKIPPED: cuBLASLt NVFP4 algorithm unavailable on this driver/toolchain."
    )


@pytest.mark.parametrize(
    ("status", "diagnostic"),
    (
        (3, "missing capability record"),
        (1, "SKIPPED: forged capability message"),
        (3, "SKIPPED: misleading skip\nERROR: native computation failed"),
    ),
)
def test_benchmark_cuda_executable_rejects_forged_capability(tmp_path, status, diagnostic):
    executable = tmp_path / "cuda_binary"
    executable.write_text(
        f"#!/bin/sh\nprintf '%s\\n' {quote(diagnostic)} >&2\nexit {status}\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)

    assert run_benchmarks.benchmark_cuda_executable(executable, iterations=1, warmup=0) is None


@pytest.mark.parametrize("warmup", (0, 1))
def test_benchmark_cuda_executable_discards_all_times_on_failure(tmp_path, warmup):
    executable = tmp_path / "cuda_binary"
    executable.write_text(
        "#!/bin/sh\n"
        'printf x >> "$0.calls"\n'
        f'if [ "$(cat "$0.calls")" = {"x" if warmup else "xx"} ]; then\n'
        "    echo 'ERROR: native computation failed' >&2\n"
        "    exit 1\n"
        "fi\n"
        "echo 'TIME_MS: 2.5'\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)

    assert run_benchmarks.benchmark_cuda_executable(executable, iterations=3, warmup=warmup) is None
    assert executable.with_suffix(".calls").read_text(encoding="utf-8") == ("x" if warmup else "xx")


def test_benchmark_cuda_executable_returns_all_successful_kernel_times(tmp_path):
    executable = tmp_path / "cuda_binary"
    executable.write_text("#!/bin/sh\necho 'TIME_MS: 2.5'\n", encoding="utf-8")
    executable.chmod(0o755)

    result = run_benchmarks.benchmark_cuda_executable(executable, iterations=2, warmup=1)

    assert result is not None
    assert result.skip_reason is None
    assert result.iterations == 2
    assert result.warmup_iterations == 1
    assert result.mean_ms == 2.5


@pytest.mark.parametrize(
    "message",
    (
        "ERROR: distributed shared memory unavailable after probe failure",
        "cuda 13+ required for cluster dsmem support",
        "ERROR: thread block clusters unavailable",
        "ERROR: cluster target block not present",
    ),
)
def test_unmarked_cluster_diagnostics_are_not_capability_skips(message):
    assert run_benchmarks.check_hardware_limitation(message) is None


def test_is_distributed_benchmark_ignores_local_gpu_reduction_named_distributed(tmp_path):
    benchmark_path = tmp_path / "optimized_distributed.py"
    benchmark_path.write_text(
        "import torch\n"
        "\n"
        "class DemoBenchmark:\n"
        "    def benchmark_fn(self):\n"
        "        data = torch.randn(1024, device='cuda')\n"
        "        return data.sum()\n",
        encoding="utf-8",
    )

    assert run_benchmarks.is_distributed_benchmark(benchmark_path) is False


def test_is_distributed_benchmark_respects_explicit_single_gpu_torchrun_override(tmp_path):
    benchmark_path = tmp_path / "baseline_tensor_parallel.py"
    benchmark_path.write_text(
        "import torch.distributed as dist\n"
        "from core.harness.benchmark_harness import BenchmarkConfig, LaunchVia, TorchrunLaunchSpec\n"
        "\n"
        "class DemoBenchmark:\n"
        "    def get_config(self):\n"
        "        return BenchmarkConfig(launch_via=LaunchVia.TORCHRUN, nproc_per_node=1, multi_gpu_required=False)\n"
        "\n"
        "    def get_torchrun_spec(self, config=None):\n"
        "        return TorchrunLaunchSpec(script_path=__file__, script_args=[], multi_gpu_required=False, name='demo')\n"
        "\n"
        "def run():\n"
        "    dist.init_process_group(backend='nccl')\n",
        encoding="utf-8",
    )

    assert run_benchmarks.is_distributed_benchmark(benchmark_path) is False


def test_ch04_pipeline_and_tensor_parallel_benchmarks_are_classified_as_distributed():
    repo_root = Path(__file__).resolve().parents[1]
    cases = [
        repo_root / "ch04" / "baseline_pipeline_parallel.py",
        repo_root / "ch04" / "optimized_pipeline_parallel_1f1b.py",
        repo_root / "ch04" / "baseline_tensor_parallel.py",
        repo_root / "ch04" / "optimized_tensor_parallel_async.py",
    ]

    for benchmark_path in cases:
        assert run_benchmarks.is_distributed_benchmark(benchmark_path) is True


def test_ch04_torchcomms_benchmarks_keep_single_gpu_torchrun_override():
    repo_root = Path(__file__).resolve().parents[1]
    cases = [
        repo_root / "ch04" / "baseline_torchcomms.py",
        repo_root / "ch04" / "optimized_torchcomms.py",
    ]

    for benchmark_path in cases:
        assert run_benchmarks.is_distributed_benchmark(benchmark_path) is False


def test_ch04_nixl_tier_handoff_benchmarks_are_single_gpu():
    repo_root = Path(__file__).resolve().parents[1]
    cases = [
        repo_root / "ch04" / "baseline_nixl_tier_handoff.py",
        repo_root / "ch04" / "optimized_nixl_tier_handoff.py",
    ]
    for benchmark_path in cases:
        assert run_benchmarks.is_distributed_benchmark(benchmark_path) is False


def test_ch04_pipeline_and_tensor_parallel_benchmarks_require_multi_gpu_in_config():
    repo_root = Path(__file__).resolve().parents[1]
    cases = [
        repo_root / "ch04" / "baseline_pipeline_parallel.py",
        repo_root / "ch04" / "optimized_pipeline_parallel_1f1b.py",
        repo_root / "ch04" / "baseline_tensor_parallel.py",
        repo_root / "ch04" / "optimized_tensor_parallel_async.py",
    ]

    for benchmark_path in cases:
        spec = importlib.util.spec_from_file_location(benchmark_path.stem, benchmark_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        benchmark = module.get_benchmark()
        config = benchmark.get_config()
        assert config.launch_via.name == "TORCHRUN"
        assert config.multi_gpu_required is True


def test_append_profile_warning_persists_message_to_stderr_log(tmp_path, monkeypatch):
    log_path = tmp_path / "profile.stderr.log"
    logger_messages: list[str] = []

    monkeypatch.setattr(run_benchmarks, "LOGGER_AVAILABLE", True)
    monkeypatch.setattr(
        run_benchmarks.logger,
        "warning",
        lambda message, *args, **_kwargs: logger_messages.append(
            message % args if args else message
        ),
    )

    run_benchmarks._append_profile_warning(log_path, "profiler cleanup detail")

    assert "profiler cleanup detail" in log_path.read_text(encoding="utf-8")
    assert any("profiler cleanup detail" in message for message in logger_messages)


def test_cuda_binary_subprocess_capture_propagates_owner_markers(tmp_path, monkeypatch):
    monkeypatch.setenv("AISP_BENCHMARK_OWNER_RUN_ID", "owner-run-123")
    monkeypatch.setenv("AISP_BENCHMARK_OWNER_PID", "4242")

    result = _run_subprocess_capture(
        [
            sys.executable,
            "-c",
            (
                "import os\n"
                "print(os.environ.get('AISP_BENCHMARK_OWNER_RUN_ID', ''))\n"
                "print(os.environ.get('AISP_BENCHMARK_OWNER_PID', ''))\n"
            ),
        ],
        cwd=tmp_path,
        timeout=5,
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == ["owner-run-123", "4242"]


def test_legacy_native_runner_uses_same_library_path_in_warmup_and_measurement(monkeypatch, tmp_path):
    executable = tmp_path / "cuda_binary"
    executable.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$LD_LIBRARY_PATH" >> "$0.env"\n'
        "echo 'TIME_MS: 2.5'\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    caller_libraries = str(tmp_path / "caller-cuda-libraries")
    monkeypatch.setenv("LD_LIBRARY_PATH", caller_libraries)

    result = run_benchmarks.benchmark_cuda_executable(executable, iterations=2, warmup=1)

    assert result is not None and result.mean_ms == 2.5
    assert executable.with_suffix(".env").read_text().splitlines() == [caller_libraries] * 3


@pytest.mark.parametrize("opted_in", [False, True])
def test_legacy_native_runner_does_not_reset_a_shared_gpu_without_opt_in(monkeypatch, tmp_path, opted_in):
    executable = tmp_path / "cuda_binary"
    executable.write_text(
        f"#!{sys.executable}\nimport signal\nsignal.pause()\n", encoding="utf-8",
    )
    executable.chmod(0o755)
    if opted_in:
        monkeypatch.setenv("AISP_AUTO_RESET_GPU_ON_TIMEOUT", "1")
    else:
        monkeypatch.delenv("AISP_AUTO_RESET_GPU_ON_TIMEOUT", raising=False)
    requested = []
    monkeypatch.setattr(run_benchmarks, "reset_gpu_via_script", requested.append)

    assert run_benchmarks.benchmark_cuda_executable(executable, iterations=1, warmup=1, timeout=0.5) is None
    assert len(requested) == int(opted_in)
