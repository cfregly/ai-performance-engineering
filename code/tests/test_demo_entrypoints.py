"""Real CLI regressions for registered demo entrypoints."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]


def _write_executable(path: Path, script: str) -> None:
    path.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
    path.chmod(0o700)


def _run_registered_fixture(
    tmp_path: Path, surface: str, entry: str, fixture: Path, *argv: str
) -> subprocess.CompletedProcess[str]:
    # Replace only the registered script path. Typer, the cooperative
    # launcher, and the fixture's child processes all run normally.
    (tmp_path / "sitecustomize.py").write_text(
        "import os\n"
        "from dataclasses import replace\n"
        "from pathlib import Path\n"
        "fixture = Path(os.environ['AISP_ENTRY_TEST_FIXTURE'])\n"
        "entry = os.environ['AISP_ENTRY_TEST_NAME']\n"
        "if os.environ['AISP_ENTRY_TEST_SURFACE'] == 'tools':\n"
        "    from core.tools.tools_commands import TOOLS\n"
        "    TOOLS[entry] = replace(TOOLS[entry], script_path=fixture, module_name=None)\n"
        "else:\n"
        "    from core.demos.demos_commands import DEMOS\n"
        "    DEMOS[entry] = replace(DEMOS[entry], script_path=fixture, module_name=None)\n",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        AISP_ENTRY_TEST_FIXTURE=str(fixture),
        AISP_ENTRY_TEST_NAME=entry,
        AISP_ENTRY_TEST_SURFACE=surface,
        CUDA_VISIBLE_DEVICES="",
        PATH=os.pathsep.join((str(tmp_path), os.defpath)),
        PYTHONPATH=os.pathsep.join((str(tmp_path), str(CODE_ROOT))),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
    )
    return subprocess.run(
        [sys.executable, "-m", "cli.aisp", surface, entry, *argv],
        cwd=CODE_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


def _run_registered_native_demo(
    tmp_path: Path, entry: str, *argv: str
) -> subprocess.CompletedProcess[str]:
    from core.demos.demos_commands import DEMOS

    wrapper = DEMOS[entry].script_path
    local_wrapper = tmp_path / wrapper.name
    shutil.copyfile(wrapper, local_wrapper)
    fixture = tmp_path / "native_demo_fixture.py"
    if wrapper.name in {"tma_multicast_tool.py", "tmem_triple_overlap_tool.py"}:
        architecture_probe = (
            "import torch\n"
            "torch.cuda.is_available = lambda: True\n"
            "torch.cuda.get_device_capability = lambda: (10, 0)\n"
        )
    else:
        architecture_probe = (
            "from core.utils import cuda_demo_runner\n"
            "cuda_demo_runner.detect_supported_arch = lambda: 'sm_100'\n"
        )
    fixture.write_text(
        "from runpy import run_path\n"
        + architecture_probe
        + f"run_path({str(local_wrapper)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    return _run_registered_fixture(tmp_path, "demos", entry, fixture, *argv)


@pytest.mark.parametrize(
    ("demo_name", "cli_args", "expected_diagnostic"),
    [
        (
            "ch10-warpgroup-specialization",
            [],
            "CUDA required for ch10 warpgroup specialization demo",
        ),
        (
            "ch13-fp8-perchannel",
            [],
            "CUDA required for ch13 FP8 per-channel demo",
        ),
        (
            "labs-decode-multigpu",
            ["--nproc-per-node", "2"],
            "CUDA required for multi-GPU decode demo",
        ),
    ],
)
def test_registered_demo_reaches_explicit_cuda_gate(
    demo_name: str,
    cli_args: list[str],
    expected_diagnostic: str,
) -> None:
    """A CUDA-hidden real CLI launch must execute the script, not exit zero after import."""
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(CODE_ROOT),
        }
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "cli.aisp",
            "demos",
            demo_name,
            *cli_args,
        ],
        cwd=CODE_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        pytest.fail(f"Demo process timed out:\n{stdout}{stderr}")

    combined_output = stdout + stderr
    assert process.returncode != 0, combined_output
    assert expected_diagnostic in combined_output


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX child exit status")
@pytest.mark.parametrize("killed_stage", ["build", "demo"])
def test_native_demo_reports_shell_exit_for_signaled_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    killed_stage: str,
) -> None:
    from core.utils import cuda_demo_runner

    monkeypatch.setattr(cuda_demo_runner, "detect_supported_arch", lambda: "sm_100")
    monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path), os.environ.get("PATH", ""))))
    make_action = "kill -KILL $$" if killed_stage == "build" else "exit 0"
    binary_action = "kill -KILL $$" if killed_stage == "demo" else "exit 0"
    _write_executable(tmp_path / "make", make_action)
    _write_executable(tmp_path / "demo_sm100", binary_action)

    assert cuda_demo_runner.run_cuda_demo(tmp_path, "demo") == 128 + signal.SIGKILL


@pytest.mark.skipif(os.name != "posix", reason="uses executable shell fixtures")
@pytest.mark.parametrize(
    ("entry", "binary", "build_args", "binary_args"),
    [
        (
            "ch11-streams-overlap-cuda",
            "streams_overlap_demo_sm100",
            (),
            ("--iterations", "17", "--elements", "4096", "--batches", "2"),
        ),
        (
            "ch11-streams-ordered-cuda",
            "streams_ordered_demo_sm100",
            (),
            ("--elements", "4096", "--pipelines", "2"),
        ),
        (
            "ch11-streams-warp-specialized-cuda",
            "streams_warp_specialized_demo_sm100",
            (),
            ("--streams", "2", "--batches", "3", "--batch-elems", "4096"),
        ),
        (
            "ch10-tmem-triple-overlap",
            "tma_2d_pipeline_blackwell_sm100",
            ("--no-build", "--"),
            ("--baseline-only",),
        ),
    ],
)
def test_registered_native_demo_passes_workload_arguments(
    tmp_path: Path,
    entry: str,
    binary: str,
    build_args: tuple[str, ...],
    binary_args: tuple[str, ...],
) -> None:
    _write_executable(tmp_path / "make", "exit 0")
    _write_executable(tmp_path / binary, "printf 'argv=<%s>\\n' \"$@\"")

    result = _run_registered_native_demo(tmp_path, entry, "--", *build_args, *binary_args)

    assert result.returncode == 0, result.stderr
    assert [
        line for line in result.stdout.splitlines() if line.startswith("argv=")
    ] == [f"argv=<{value}>" for value in binary_args]


@pytest.mark.skipif(os.name != "posix", reason="uses executable shell fixtures")
@pytest.mark.parametrize(
    "entry",
    [
        "ch02-memory-transfer-pcie",
        "ch02-memory-transfer-nvlink",
        "ch02-memory-transfer-zero-copy",
        "ch07-async-prefetch-2d",
        "ch10-dsmem-reduction-fixed",
    ],
)
def test_fixed_workload_demo_rejects_workload_arguments(tmp_path: Path, entry: str) -> None:
    _write_executable(tmp_path / "make", "touch build-started\nexit 2")

    result = _run_registered_native_demo(tmp_path, entry, "--", "--iterations", "17")

    assert result.returncode == 2
    assert "unrecognized arguments: --iterations 17" in result.stderr
    assert not (tmp_path / "build-started").exists()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX child exit status")
@pytest.mark.parametrize(
    ("entry", "binary"),
    [
        ("ch11-streams-overlap-cuda", "streams_overlap_demo_sm100"),
        ("ch10-tmem-triple-overlap", "tma_2d_pipeline_blackwell_sm100"),
        ("ch10-tma-multicast", "tma_multicast_baseline_sm100"),
    ],
)
@pytest.mark.parametrize("killed_stage", ["build", "demo"])
def test_registered_native_demo_propagates_child_signal(
    tmp_path: Path, entry: str, binary: str, killed_stage: str
) -> None:
    make_action = "kill -KILL $$" if killed_stage == "build" else "exit 0"
    binary_action = "kill -KILL $$" if killed_stage == "demo" else "touch binary-started"
    _write_executable(tmp_path / "make", make_action)
    _write_executable(tmp_path / binary, binary_action)

    result = _run_registered_native_demo(tmp_path, entry)

    assert result.returncode == 128 + signal.SIGKILL, result.stdout + result.stderr
    assert not (tmp_path / "binary-started").exists()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX child exit status")
@pytest.mark.parametrize(
    ("surface", "entry"),
    [("tools", "spec-config-sweep"), ("demos", "ch11-stream-overlap")],
)
def test_registered_python_script_propagates_child_signal(
    tmp_path: Path, surface: str, entry: str
) -> None:
    fixture = tmp_path / "child_signal.py"
    fixture.write_text(
        "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n", encoding="utf-8"
    )

    result = _run_registered_fixture(tmp_path, surface, entry, fixture)

    assert result.returncode == 128 + signal.SIGKILL, result.stdout + result.stderr
