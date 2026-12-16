"""Exercise Chapter 9 Make recipes and profiler argument handling on CPU."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("baseline", "optimized")
BINARIES = tuple(f"{name}_sm100" for name in SOURCES)
NSIGHT_PASSES = {
    "profile-nsys": {"nsys_profile": "nsys"},
    "profile-ncu": {"ncu_profile": "ncu"},
    "profile-hta": {"hta_profile": "nsys"},
    "profile-all": {
        "comprehensive_timeline": "nsys",
        "comprehensive_kernel": "ncu",
        "comprehensive_memory": "nsys",
        "comprehensive_hta": "nsys",
    },
}


def _run_profile(tmp_path: Path, target: str, fail_on: str) -> list[list[str]]:
    chapter = tmp_path / "ch09"
    chapter.mkdir()
    common = tmp_path / "core" / "common"
    (common / "headers").mkdir(parents=True)
    shutil.copyfile(CODE_ROOT / "core/common/cuda_arch.mk", common / "cuda_arch.mk")
    (common / "headers/cuda_capture.cuh").touch()
    for name in SOURCES:
        (chapter / f"{name}.cu").touch()
        binary = chapter / f"{name}_sm100"
        binary.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")
        binary.chmod(0o700)

    # Record command arguments only. No CUDA binary or profiler runs here.
    for tool in ("nsys", "ncu", "perf"):
        stub = tmp_path / tool
        stub.write_text(
            "#!/bin/sh\n"
            f'echo "{tool} $*" >> calls.log\n'
            'if [ -n "$FAIL_ON" ]; then\n'
            '    case "$*" in\n'
            '        *"$FAIL_ON"*) echo "injected failure for $FAIL_ON" >&2; exit 42 ;;\n'
            "    esac\n"
            "fi\n",
            encoding="utf-8",
        )
        stub.chmod(0o700)

    result = subprocess.run(
        ["make", "-f", str(CODE_ROOT / "ch09/Makefile"), "ARCH=sm_100", "NVCC=false", target],
        cwd=chapter,
        env={"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "FAIL_ON": fail_on},
        capture_output=True,
        text=True,
    )
    if fail_on:
        assert f"injected failure for {fail_on}" in result.stderr
        assert result.returncode != 0
    else:
        assert result.returncode == 0, result.stderr
    log = (chapter / "calls.log").read_text(encoding="utf-8")
    return [line.split() for line in log.splitlines()]


@pytest.mark.parametrize(
    ("target", "failed_pass"),
    [(target, failure) for target, passes in NSIGHT_PASSES.items() for failure in (None, *passes)],
)
def test_nsight_attempts_every_pass_for_each_binary(
    tmp_path: Path, target: str, failed_pass: str | None
) -> None:
    fail_on = f"-o {failed_pass}_{BINARIES[0]}_sm_100" if failed_pass else ""
    calls = _run_profile(tmp_path, target, fail_on)
    assert [(call[0], call[call.index("-o") + 1], call[-1]) for call in calls] == [
        (tool, f"{prefix}_{binary}_sm_100", f"./{binary}")
        for binary in BINARIES
        for prefix, tool in NSIGHT_PASSES[target].items()
    ]


@pytest.mark.parametrize("failed_option", ["", "-o", "-i"], ids=["success", "record", "report"])
def test_perf_reports_only_successful_recordings(tmp_path: Path, failed_option: str) -> None:
    fail_on = f"{failed_option} perf.data_sm_100_{BINARIES[0]}" if failed_option else ""
    calls = _run_profile(tmp_path, "profile-perf", fail_on)
    expected = []
    for binary in BINARIES:
        output = f"perf.data_sm_100_{binary}"
        expected.append(["perf", "record", "-g", "-o", output, f"./{binary}"])
        if failed_option != "-o" or binary != BINARIES[0]:
            expected.append(["perf", "report", "--stdio", "-i", output])
    assert calls == expected


def test_pipeline_diagnostic_commands_keep_binaries_separate() -> None:
    make = ["make", "-B", "-n", "ARCH=sm_100", "NVTX_ENABLED=1", "NVCC=/selected/nvcc"]
    chapter = CODE_ROOT / "ch09"
    plan = subprocess.check_output(
        [*make, "COMPUTE_SANITIZER=/selected/compute-sanitizer", "diagnose-two-stage-pipeline"],
        cwd=chapter,
        text=True,
    )
    commands = [
        shlex.split(command)
        for command in plan.replace("\\\n", " ").split(";")
        if command.strip().startswith('"/selected/')
    ]
    normal, instrumented, memcheck, initcheck = commands
    for build in (normal, instrumented):
        assert build[0] == "/selected/nvcc"
        assert {
            "two_stage_pipeline.cu",
            "arch=compute_100a,code=[sm_100a,compute_100a]",
            "-DENABLE_NVTX_PROFILING",
            "-lcuda",
            "-lnvToolsExt",
        } <= set(build)
    binary = "$out/two_stage_pipeline"
    assert normal[normal.index("-o") + 1] == binary
    assert "--fdevice-time-trace=$out/device-time-trace.json" in normal
    assert "--fdevice-time-trace-granularity=1" in normal
    assert "--fdevice-sanitize=memcheck" not in normal
    assert instrumented[instrumented.index("-o") + 1] == f"{binary}.memcheck"
    assert "--fdevice-sanitize=memcheck" in instrumented
    assert plan.count(f"{binary}.memcheck") == 2
    sanitizer = "/selected/compute-sanitizer --tool"
    assert " ".join(memcheck) == f"{sanitizer} memcheck --error-exitcode 1 {binary}.memcheck"
    assert " ".join(initcheck) == (
        f"{sanitizer} initcheck --initcheck-address-space all --error-exitcode 1 {binary}"
    )

    ordinary = subprocess.check_output([*make, "two_stage_pipeline_sm100"], cwd=chapter, text=True)
    assert "--fdevice-" not in ordinary
    assert "compute-sanitizer" not in ordinary


def _pipeline_failure(
    tmp_path: Path, *, missing: str | None = None, nvcc_action: str = "exit 97"
) -> str:
    # Log tool arguments on stderr. No executable is built and the sanitizer always fails.
    options = {
        "nvcc": "--fdevice-sanitize --fdevice-time-trace --fdevice-time-trace-granularity",
        "compute-sanitizer": "--tool memcheck initcheck --error-exitcode --initcheck-address-space",
    }
    for name, flags in options.items():
        tool = tmp_path / name
        action = nvcc_action if name == "nvcc" else "exit 42"
        tool.write_text(
            "#!/bin/sh\n"
            f'if [ "$*" != "--help" ]; then echo "invoked {name} $*" >&2; {action}; fi\n'
            + "".join(f"echo '{flag} arg'\n" for flag in flags.split() if flag != missing),
            encoding="utf-8",
        )
        tool.chmod(0o700)

    result = subprocess.run(
        [
            "make",
            "ARCH=sm_100",
            f"CUDA_DIAG_DIR={tmp_path / 'diagnostics'}",
            f"NVCC={tmp_path / 'nvcc'}",
            f"COMPUTE_SANITIZER={tmp_path / 'compute-sanitizer'}",
            "diagnose-two-stage-pipeline",
        ],
        cwd=CODE_ROOT / "ch09",
        env={"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    return result.stderr


@pytest.mark.parametrize(
    "missing", ["--fdevice-sanitize", "--fdevice-time-trace", "--initcheck-address-space", None]
)
def test_pipeline_diagnostic_rejects_unsupported_tools_and_reused_output(
    tmp_path: Path, missing: str | None
) -> None:
    out = tmp_path / "diagnostics"
    if missing is None:
        out.mkdir()
        (out / "device-time-trace.json").write_text("preserve", encoding="utf-8")
    stderr = _pipeline_failure(tmp_path, missing=missing)
    assert "invoked " not in stderr
    if missing is not None:
        assert f"does not support {missing}" in stderr
        assert not out.exists()
    else:
        assert str(out) in stderr
        assert (out / "device-time-trace.json").read_text(encoding="utf-8") == "preserve"


def test_pipeline_diagnostic_rejects_missing_trace_after_zero_exit(tmp_path: Path) -> None:
    stderr = _pipeline_failure(tmp_path, nvcc_action="exit 0")
    assert "Missing device compiler trace" in stderr
    assert stderr.count("invoked nvcc ") == 1
    assert "invoked compute-sanitizer" not in stderr


def test_pipeline_diagnostic_stops_after_failed_memcheck(tmp_path: Path) -> None:
    # A nonempty marker exercises Make's file check without generating profiler data.
    stderr = _pipeline_failure(
        tmp_path, nvcc_action='echo marker > "$CUDA_DIAG_DIR/device-time-trace.json"; exit 0'
    )
    assert stderr.count("invoked nvcc ") == 2
    assert "invoked compute-sanitizer --tool memcheck" in stderr
    assert "--tool initcheck" not in stderr
