"""Exercise Chapter 9 Make recipes and profiler argument handling on CPU."""

from __future__ import annotations

import os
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
