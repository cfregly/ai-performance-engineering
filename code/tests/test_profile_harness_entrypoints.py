from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
from core.scripts.harness.example_registry import EXAMPLE_BY_NAME, _example
from core.scripts.harness import profile_harness


def _install_tool_probes(directory: Path, *tools: str) -> None:
    directory.mkdir(parents=True)
    for tool in tools:
        probe = directory / tool
        probe.write_text('#!/bin/sh\necho "$0" >&2\nexit 73\n', encoding="utf-8")
        probe.chmod(0o755)


def test_cli_import_keeps_selected_nsight_tools(tmp_path: Path) -> None:
    selected = tmp_path / "selected"
    toolkit = tmp_path / "cuda" / "bin"
    for directory in (selected, toolkit):
        _install_tool_probes(directory, "nsys", "ncu")
    env = dict(os.environ, CUDA_HOME=str(toolkit.parent))
    env["PATH"] = os.pathsep.join([str(selected), env["PATH"]])
    probe = """
import os
import shutil
before = [shutil.which(tool) for tool in ("nsys", "ncu")]
import cli.aisp
after = [shutil.which(tool) for tool in ("nsys", "ncu")]
assert after == before, (before, after)
assert os.path.join(os.environ["CUDA_HOME"], "bin") in os.get_exec_path()
"""
    subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, env=env, check=True)


def test_discovering_ncu_preserves_selected_nsys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.env import _maybe_add_binary_to_path

    selected = tmp_path / "selected"
    toolkit = tmp_path / "cuda" / "bin"
    _install_tool_probes(selected, "nsys")
    _install_tool_probes(toolkit, "nsys", "ncu")
    monkeypatch.setenv("PATH", str(selected))
    _maybe_add_binary_to_path("ncu", [str(toolkit)])
    assert shutil.which("ncu") == str(toolkit / "ncu")
    assert shutil.which("nsys") == str(selected / "nsys")


def test_harness_uses_selected_tools_before_cuda_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = tmp_path / "selected"
    toolkit = tmp_path / "cuda" / "bin"
    _install_tool_probes(selected, "nsys", "ncu")
    _install_tool_probes(toolkit, "nsys", "ncu", "nvcc")
    monkeypatch.setenv("PATH", str(selected))
    monkeypatch.setattr(profile_harness, "CUDA_BIN_DIRS", [str(toolkit), str(selected)])
    monkeypatch.setenv("LD_LIBRARY_PATH", str(selected))
    monkeypatch.setattr(
        profile_harness, "CUDA_LIB_DIRS", [str(toolkit), str(selected), str(tmp_path / "missing")]
    )
    env = profile_harness.base_env(EXAMPLE_BY_NAME["ch06_add_parallel"])
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [str(toolkit), str(selected)]
    assert os.get_exec_path(env) == [str(selected), str(toolkit)]
    assert shutil.which("nsys", path=env["PATH"]) == str(selected / "nsys")
    assert shutil.which("ncu", path=env["PATH"]) == str(selected / "ncu")
    assert shutil.which("nvcc", path=env["PATH"]) == str(toolkit / "nvcc")
    shutil.copy2(toolkit / "nvcc", selected / "nvcc")
    assert shutil.which("nvcc", path=env["PATH"]) == str(selected / "nvcc")


def test_harness_checks_the_example_path_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = tmp_path / "selected"
    _install_tool_probes(selected, "nsys")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(profile_harness, "CUDA_BIN_DIRS", [])
    example = _example("demo", "demo.py", "demo", env={"PATH": str(selected)})
    assert profile_harness.check_preconditions(example, "nsys") is None
    assert profile_harness.check_preconditions(example, "ncu") == "missing commands: ncu"
    assert shutil.which("nsys", path=profile_harness.base_env(example)["PATH"]) == str(selected / "nsys")


def test_metric_extraction_launches_selected_ncu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    selected = tmp_path / "selected"
    toolkit = tmp_path / "cuda" / "bin"
    _install_tool_probes(selected, "ncu")
    _install_tool_probes(toolkit, "ncu")
    monkeypatch.setenv("PATH", str(selected))
    monkeypatch.setattr(profile_harness, "CUDA_BIN_DIRS", [str(toolkit)])
    from core.profiling import extract_ncu_metrics

    output = tmp_path / "metrics.csv"
    monkeypatch.setattr(
        sys, "argv", ["extract_ncu_metrics", "--example", "ch06_add_parallel", "--output", str(output)]
    )
    with pytest.raises(SystemExit) as error:
        extract_ncu_metrics.main()
    assert error.value.code == 73
    assert output.with_suffix(".stderr.log").read_text().strip() == str(selected / "ncu")


def test_metric_extraction_reports_missing_ncu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.profiling import extract_ncu_metrics

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(profile_harness, "CUDA_BIN_DIRS", [])
    output = tmp_path / "metrics.csv"
    monkeypatch.setattr(
        sys, "argv", ["extract_ncu_metrics", "--example", "ch06_add_parallel", "--output", str(output)]
    )
    with pytest.raises(SystemExit, match=r"Nsight Compute .* not found"):
        extract_ncu_metrics.main()
    assert not output.exists()


@pytest.mark.parametrize("profiler", ["nsys", "ncu"])
def test_nsight_profiles_the_add_benchmark_and_keeps_demos_direct(profiler: str) -> None:
    example = EXAMPLE_BY_NAME["ch06_add_parallel"]
    with profile_harness.nsight_target(example, profiler) as command:
        assert command[-2] == sys.executable
        script = Path(command[-1])
        source = script.read_text()
        assert str(example.resolved_path(REPO_ROOT)) in source
        assert "benchmark.benchmark_fn()" in source
        if profiler == "ncu":
            assert command[:-2] == ["--nvtx", "--nvtx-include", "compute_kernel:profile"]
        else:
            assert "--capture-range=cudaProfilerApi" in command
    assert not script.exists()
    demo = EXAMPLE_BY_NAME["ch20_ai_kernel_generator"]
    with profile_harness.nsight_target(demo, profiler) as command:
        assert command == [sys.executable, "-m", "ch20.ai_kernel_generator"]


@pytest.mark.parametrize(
    ("csv_text", "error"),
    [
        ("==WARNING== No kernels were profiled.", "no kernel metrics"),
        ("ID,Kernel Name,Metric Name,Metric Value\n0,add,cycles,1\n0,add,time,2\n1,,cycles,3", "Malformed"),
        ("ID,Kernel Name,Metric Name,Metric Value\n0,add,cycles,1\n0,add,time,2\n1", "Malformed"),
        ("ID,Kernel Name,Metric Name,Metric Value\n0,add,cycles,1\n0,add,time,2\n0,add,time,n/a", "time"),
        ("ID,Kernel Name,Metric Name,Metric Value\n0,add,cycles,1\n0,add,time,2\n0,add,time,3", "time"),
        ("ID,Kernel Name,Metric Name,Metric Value\n0,add,cycles,n/a", "cycles"),
        ("ID,Kernel Name,Metric Name,Metric Value\n0,add,cycles,1\n1,other,time,2", "time"),
    ],
)
def test_metric_extraction_rejects_empty_or_incomplete_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, csv_text: str, error: str
) -> None:
    from core.profiling import extract_ncu_metrics

    tool = tmp_path / "ncu"
    tool.write_text("#!/bin/sh\nprintf '%s\\n' \"$NCU_OUTPUT\"\n")
    tool.chmod(0o755)
    monkeypatch.setenv("NCU_OUTPUT", csv_text)
    monkeypatch.setenv("PATH", str(tmp_path))
    output = tmp_path / "metrics.csv"
    output.write_text("prior measurement")
    monkeypatch.setattr(
        sys, "argv",
        ["extract_ncu_metrics", "--example", "ch06_add_parallel", "--output", str(output),
         "--metrics", "cycles,time"],
    )
    with pytest.raises(SystemExit, match=error):
        extract_ncu_metrics.main()
    assert output.read_text() == "prior measurement"


@pytest.mark.parametrize("profiler", ["nsys", "ncu"])
@pytest.mark.parametrize("existing", [False, True])
def test_nsight_rejects_missing_and_stale_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profiler: str, existing: bool
) -> None:
    from core.scripts.harness.metrics_config import ProfilerOverrides

    example = EXAMPLE_BY_NAME["ch06_add_parallel"]
    session = tmp_path / "run"
    directory = profile_harness.profiler_output_dir(session, profiler, example)
    directory.mkdir(parents=True)
    prior = directory / f"{profiler}_{example.name}.{profiler}-rep"
    if existing:
        prior.write_text("prior report")
    tool = tmp_path / profiler
    tool.write_text("#!/bin/sh\necho '==WARNING== No kernels were profiled.'\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    run = profile_harness.run_nsys if profiler == "nsys" else profile_harness.run_ncu
    result = run(example, session, argparse.Namespace(dry_run=False), None, ProfilerOverrides())
    assert result.exit_code != 0
    assert result.metrics_path is None
    if existing:
        assert prior.read_text() == "prior report"
    else:
        assert not prior.exists()


def test_example_run_command_prefers_module_name_for_python_examples() -> None:
    example = _example(
        name="ch15_tensor_parallel_demo",
        path="ch15/tensor_parallel_demo.py",
        module_name="ch15.tensor_parallel_demo",
        description="demo",
    )

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch15.tensor_parallel_demo"]


def test_base_env_includes_repo_root_on_pythonpath() -> None:
    example = _example(
        name="ch15_tensor_parallel_demo",
        path="ch15/tensor_parallel_demo.py",
        module_name="ch15.tensor_parallel_demo",
        description="demo",
        tags=["ch15"],
    )

    env = profile_harness.base_env(example)

    assert str(REPO_ROOT) in env["PYTHONPATH"].split(os.pathsep)


def test_run_pytorch_profiler_uses_shared_profiling_runner(tmp_path: Path) -> None:
    example = EXAMPLE_BY_NAME["ch13_train_deepseek_coder"]
    context = argparse.Namespace(dry_run=True)

    results = profile_harness.run_pytorch_profiler(
        example,
        session_dir=tmp_path,
        context=context,
        modes=["full"],
        timeout=60,
    )

    assert len(results) == 1
    assert "core/scripts/profiling/pytorch_profiler_runner.py" in results[0].command[1]


def test_profile_sh_zymtrace_tool_sets_cuda_injection_env(tmp_path: Path) -> None:
    target = tmp_path / "show_zymtrace_env.py"
    target.write_text(
        "import os\n"
        "print(os.environ.get('CUDA_INJECTION64_PATH', ''))\n",
        encoding="utf-8",
    )
    injection_lib = tmp_path / "libzymtracecudaprofiler.so"
    injection_lib.write_text("", encoding="utf-8")
    output_root = tmp_path / "profiles"
    env = os.environ.copy()
    env["OUTPUT_ROOT"] = str(output_root)
    env["PYTHON"] = sys.executable
    env["ZYMTRACE_CUDA_INJECTION64_PATH"] = str(injection_lib)

    proc = subprocess.run(
        [
            str(REPO_ROOT / "core" / "scripts" / "profiling" / "profile.sh"),
            str(target),
            "--tool",
            "zymtrace",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert str(injection_lib) in proc.stdout
    manifests = list(output_root.glob("*_show_zymtrace_env/zymtrace_launch_manifest.json"))
    assert manifests
    manifest = json.loads(manifests[-1].read_text(encoding="utf-8"))
    assert manifest["cuda_injection64_path"] == str(injection_lib)
    assert manifest["environment"]["CUDA_INJECTION64_PATH"] == str(injection_lib)
    assert manifest["environment"]["ZYMTRACE_CUDA_INJECTION64_PATH"] == str(injection_lib)


def test_ch20_example_registry_uses_module_launch_for_ai_kernel_generator() -> None:
    example = EXAMPLE_BY_NAME["ch20_ai_kernel_generator"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch20.ai_kernel_generator"]


def test_ch05_example_registry_uses_module_launch_for_storage_demo() -> None:
    example = EXAMPLE_BY_NAME["ch05_storage_io_optimization"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch05.storage_io_optimization"]


def test_ch06_example_registry_uses_module_launch_for_add_demo() -> None:
    example = EXAMPLE_BY_NAME["ch06_add_parallel"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch06.optimized_add"]


def test_ch07_example_registry_uses_module_launch_for_memory_access_demo() -> None:
    example = EXAMPLE_BY_NAME["ch07_memory_access"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch07.memory_access_pytorch"]


def test_ch08_example_registry_uses_module_launch_for_occupancy_demo() -> None:
    example = EXAMPLE_BY_NAME["ch08_occupancy"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch08.occupancy_pytorch"]


def test_ch09_example_registry_uses_module_launch_for_fusion_demo() -> None:
    example = EXAMPLE_BY_NAME["ch09_fusion"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch09.fusion_pytorch"]


def test_ch13_example_registry_uses_module_launch_for_custom_allocator_demo() -> None:
    example = EXAMPLE_BY_NAME["ch13_custom_allocator"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch13.custom_allocator"]


def test_ch14_example_registry_uses_module_launch_for_torch_compiler_demo() -> None:
    example = EXAMPLE_BY_NAME["ch14_torch_compiler_examples"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch14.torch_compiler_examples"]


def test_ch18_example_registry_uses_module_launch_for_flexdecoding_demo() -> None:
    example = EXAMPLE_BY_NAME["ch18_flexdecoding"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch18.baseline_flexdecoding"]


def test_ch19_example_registry_uses_module_launch_for_adaptive_parallelism_demo() -> None:
    example = EXAMPLE_BY_NAME["ch19_adaptive_parallelism"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch19.adaptive_parallelism_strategy"]


def test_ch19_example_registry_uses_module_launch_for_dynamic_precision_utilities() -> None:
    example = EXAMPLE_BY_NAME["ch19_dynamic_precision"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch19.dynamic_precision_switching"]


def test_ch19_example_registry_uses_module_launch_for_dynamic_quantized_cache_demo() -> None:
    example = EXAMPLE_BY_NAME["ch19_dynamic_quantized_cache"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch19.dynamic_quantized_cache"]


def test_ch01_example_registry_uses_module_launch_for_performance_basics() -> None:
    example = EXAMPLE_BY_NAME["ch01_performance_basics"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch01.baseline_performance"]


def test_ch02_example_registry_uses_module_launch_for_hardware_info() -> None:
    example = EXAMPLE_BY_NAME["ch02_hardware_info"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch02.hardware_info"]


def test_ch03_example_registry_uses_module_launch_for_bind_numa_affinity() -> None:
    example = EXAMPLE_BY_NAME["ch03_bind_numa_affinity"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "ch03.bind_numa_affinity"]


def test_tool_memory_profiler_example_registry_uses_module_launch() -> None:
    example = EXAMPLE_BY_NAME["tool_memory_profiler"]

    cmd = profile_harness.example_run_command(example, REPO_ROOT)

    assert cmd == [sys.executable, "-m", "core.profiling.memory_profiler"]
