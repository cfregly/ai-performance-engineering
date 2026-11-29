"""CPU controls for Jacobi performance-build and native-capture custody."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from core.benchmark.cuda_binary_benchmark import BinaryRunResult
from core.benchmark.skip_reason import extract_benchmark_skip_reason
from core.benchmark.verification import ToleranceSpec, coerce_input_signature
from core.benchmark.verify_runner import (
    VerifyConfig,
    VerifyRunner,
    _OutputToleranceSnapshot,
)
from core.benchmark.expectations import verified_transfer_hardware_cohort
from core.profiling import gpu_telemetry
from labs.multi_gpu_communication import native_benchmark
from labs.multi_gpu_communication import native_common
from labs.multi_gpu_communication.native_benchmark import NativeJacobiBenchmark


CODE_ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = CODE_ROOT / "labs" / "multi_gpu_communication"
CAPTURE_HEADER_DIR = CODE_ROOT / "core" / "common" / "headers"
CXX_COMMAND = shlex.split(os.environ.get("CXX", "c++"))


def _write_fixture_receipt(binary: Path) -> None:
    receipt = {
        "schema": "multi_gpu_communication.build.v1",
        "binary_sha256": sha256(binary.read_bytes()).hexdigest(),
        "source_sha256": native_common.source_hashes(),
        "with_nccl": False,
        "with_nvshmem": False,
    }
    binary.with_name(binary.name + ".build.json").write_text(json.dumps(receipt), encoding="utf-8")


def _fixture_result(workload: native_common.NativeWorkload) -> dict:
    return {
        "schema": native_common.SCHEMA,
        "status": "passed",
        "stopping_policy": "fixed_iterations",
        "backend": workload.backend,
        "schedule": workload.schedule,
        "registered_buffers": False,
        "graph": False,
        "nx": workload.nx,
        "ny": workload.ny,
        "iterations": workload.iterations,
        "warmup": workload.warmup,
        "ranks": workload.ranks,
        "checked_owned_elements": workload.nx * (workload.ny - 2),
        "checked_halo_elements": 2 * workload.ranks * workload.nx,
        "setup_ms": 0.1,
        "allocation_ms": 0.1,
        "registration_ms": 0.0,
        "allocation_registration_ms": 0.1,
        "capture_ms": 0.0,
        "warmup_ms": 0.0,
        "graph_warmup_ms": 0.0,
        "steady_ms": 1.0,
        "time_per_iteration_ms": 1.0,
        "verification_ms": 0.1,
        "cleanup_ms": 0.1,
        "max_abs_error": 0.0,
        "rank_mapping": [
            {"rank": 0, "owned_rows": 1},
            {"rank": 1, "owned_rows": 1},
        ],
    }


def test_verified_wrapper_requests_an_nvtx_disabled_performance_build(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark = NativeJacobiBenchmark(overlapped=False)
    benchmark._config = SimpleNamespace(
        enable_profiling=False,
        profile_mode="none",
        profile_type="none",
        profiling_output_dir=str(tmp_path),
    )
    commands: list[list[str]] = []

    monkeypatch.setattr(native_benchmark.shutil, "which", lambda name: f"/fake/{name}")
    monkeypatch.setattr(native_benchmark, "detect_supported_arch", lambda: "sm_100")

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(native_benchmark.subprocess, "run", fake_run)
    benchmark.setup()
    try:
        assert commands == [
            [
                "make",
                "ARCH=sm_100",
                "NVTX_ENABLED=0",
                "WITH_NCCL=1",
                "WITH_NVSHMEM=0",
                "jacobi_native",
            ]
        ]
    finally:
        benchmark.teardown()


@pytest.mark.skipif(shutil.which("make") is None, reason="make is required")
@pytest.mark.parametrize("nvtx_enabled", (0, 1), ids=("perf", "profile"))
def test_make_dry_run_exposes_the_effective_nvtx_compile_mode(
    nvtx_enabled: int,
) -> None:
    command = [
        "make",
        "-Bn",
        "--no-print-directory",
        "ARCH=sm_100",
        f"NVTX_ENABLED={nvtx_enabled}",
        "MPI_COMPILE_FLAGS=-I/fake",
        "WITH_NCCL=0",
        "WITH_NVSHMEM=0",
        "jacobi_native",
    ]
    completed = subprocess.run(
        command,
        cwd=LAB_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"nvtx_enabled={nvtx_enabled}" in completed.stdout
    assert ("-DENABLE_NVTX_PROFILING" in completed.stdout) is bool(nvtx_enabled)


@pytest.mark.skipif(
    not CXX_COMMAND or shutil.which(CXX_COMMAND[0]) is None,
    reason="C++ compiler is required",
)
@pytest.mark.parametrize(
    "compile_flags,expected_mode",
    [([], "perf"), (["-DENABLE_NVTX_PROFILING=1"], "profile")],
)
def test_common_capture_record_reports_the_actual_compile_macro(
    tmp_path: Path,
    compile_flags: list[str],
    expected_mode: str,
) -> None:
    source = tmp_path / f"capture_{expected_mode}.cpp"
    binary = tmp_path / f"capture_{expected_mode}"
    source.write_text(
        """
#include "cuda_capture.cuh"
#include <cstdio>

int main() {
    const float values[2] = {1.0f, 2.0f};
    if (!aisp_capture::write_host_tensor_file(
            "input", "values", "float32", "2", values, sizeof(values))) {
        return 2;
    }
    std::puts("TIME_MS: 1.0");
    return aisp_capture::emit_tensor_record(
        "input", "values", "float32", "2", sizeof(values)) ? 0 : 3;
}
""",
        encoding="utf-8",
    )
    build = subprocess.run(
        [
            *CXX_COMMAND,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(CAPTURE_HEADER_DIR),
            *compile_flags,
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    capture_dir = tmp_path / f"capture-{expected_mode}"
    capture_dir.mkdir()
    environment = os.environ.copy()
    environment["AISP_CAPTURE_DIR"] = str(capture_dir)
    run = subprocess.run(
        [str(binary)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    timing_index = run.stdout.index("TIME_MS: 1.0")
    record_index = run.stdout.index("AISP_CAPTURE_V1 ")
    assert timing_index < record_index
    assert f"build={expected_mode}" in run.stdout
    assert (capture_dir / "input_values.bin").read_bytes() == torch.tensor(
        [1.0, 2.0], dtype=torch.float32
    ).numpy().tobytes()


def test_invoke_native_preserves_named_dumps_and_owns_helper_capture_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    workload = native_common.NativeWorkload(
        backend="mpi",
        schedule="serialized",
        nx=3,
        ny=4,
        iterations=1,
        warmup=0,
        ranks=2,
    )
    binary = tmp_path / "jacobi_native"
    binary.write_bytes(b"cpu-custody-fixture")
    _write_fixture_receipt(binary)
    json_out = tmp_path / "named-result.json"
    dump_input = tmp_path / "arbitrary-starting-state.bin"
    dump_output = tmp_path / "arbitrary-final-state.bin"
    observed_environment: dict[str, str] = {}

    def fake_run(
        command: list[str],
        *,
        env: dict[str, str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        observed_environment.update(env)
        capture_dir = Path(env["AISP_CAPTURE_DIR"])
        input_bytes = 2 * workload.initial_field_elements * 4
        output_bytes = workload.nx * workload.ny * 4
        dump_input.write_bytes(bytes(input_bytes))
        dump_output.write_bytes(bytes(output_bytes))
        (capture_dir / "input_initial_fields.bin").write_bytes(bytes(input_bytes))
        (capture_dir / "output_final_mesh.bin").write_bytes(bytes(output_bytes))
        json_out.write_text(json.dumps(_fixture_result(workload)), encoding="utf-8")
        stdout = "\n".join(
            (
                "TIME_MS: 1.0",
                "AISP_CAPTURE_V1 role=input name=initial_fields dtype=float32 "
                f"shape=2,{workload.initial_field_elements} bytes={input_bytes} "
                "file=input_initial_fields.bin phase=post_timing build=perf",
                "AISP_CAPTURE_V1 role=output name=final_mesh dtype=float32 "
                f"shape={workload.ny},{workload.nx} bytes={output_bytes} "
                "file=output_final_mesh.bin phase=post_timing build=perf",
            )
        )
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(native_common.shutil, "which", lambda _launcher: "/fake/mpirun")
    monkeypatch.setattr(native_common.subprocess, "run", fake_run)
    result = native_common.invoke_native(
        workload,
        binary=binary,
        json_out=json_out,
        dump_input=dump_input,
        dump_output=dump_output,
    )

    assert observed_environment["AISP_CAPTURE_DIR"] == str(tmp_path)
    assert dump_input.is_file()
    assert dump_output.is_file()
    assert result["capture_records"][0].endswith("build=perf")
    assert result["process_exit_code"] == 0


@pytest.mark.skipif(
    not CXX_COMMAND or shutil.which(CXX_COMMAND[0]) is None,
    reason="C++ compiler is required",
)
@pytest.mark.parametrize("assignment", ["legacy", "single_node", "rank_swap", "multi_node"])
def test_measured_wrapper_uses_one_native_capture_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, assignment: str,
) -> None:
    benchmark = NativeJacobiBenchmark(overlapped=False)
    benchmark.apply_target_overrides(
        ["--backend", "mpi", "--nx", "3", "--ny", "4", "--steps", "1", "--native-warmup", "0"],
    )
    source = (LAB_ROOT / "jacobi_native.cu").read_text(encoding="utf-8")
    writer_start = source.index("void write_field_artifacts(")
    writer_end = source.index("std::size_t write_initial_fields(", writer_start)
    fixture = _fixture_result(benchmark.workload)
    if assignment != "legacy":
        for row in fixture["rank_mapping"]:
            identifier = row["rank"] + 1
            row.update(
                device_ordinal=0,
                device_uuid=f"00000000-0000-0000-0000-0000000000{identifier:02d}",
                device_model="NVIDIA B200",
                shared_group_size=1 if assignment == "multi_node" else 2,
            )
    next_fixture = json.loads(json.dumps(fixture))
    if assignment == "rank_swap":
        first, second = next_fixture["rank_mapping"]
        first["device_uuid"], second["device_uuid"] = second["device_uuid"], first["device_uuid"]
    # Compile the production host writer without the CUDA and MPI kernels.
    driver = tmp_path / "capture_driver.cpp"
    driver.write_text(
        """
#include "cuda_capture.cuh"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
"""
        + source[writer_start:writer_end]
        + """
int main(int argc, char** argv) {
    std::string result_path, dump_input, dump_output;
    for (int index = 1; index < argc; index += 2) {
        const std::string option = argv[index];
        if (option == "--json-out") result_path = argv[index + 1];
        if (option == "--dump-input") dump_input = argv[index + 1];
        if (option == "--dump-output") dump_output = argv[index + 1];
    }
    assert(!result_path.empty());
    const std::vector<float> field{4, 5, 8, 2, 1, 6, 4, 5, 8, 2, 1, 6, 4, 5, 8, 2, 1, 6};
    auto input = field;
    input.insert(input.end(), field.begin(), field.end());
    const std::vector<float> output{4, 3.5f, 8, 2, 4.5f, 6, 4, 3.5f, 8, 2, 4.5f, 6};
    write_field_artifacts("input", "initial_fields", "2,18", input, dump_input);
    write_field_artifacts("output", "final_mesh", "4,3", output, dump_output);
    const auto sample = std::filesystem::path(result_path).parent_path().filename();
    std::ofstream(result_path) << (sample == "sample_2" ? R"result("""
        + json.dumps(next_fixture)
        + """
)result" : R"result("""
        + json.dumps(fixture)
        + """)result");
    std::puts("TIME_MS: 1.0");
    if (aisp_capture::enabled()) {
        assert(aisp_capture::emit_tensor_record("input", "initial_fields", "float32", "2,18", 144));
        assert(aisp_capture::emit_tensor_record("output", "final_mesh", "float32", "4,3", 48));
    }
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "jacobi_native"
    subprocess.run(
        [*CXX_COMMAND, "-std=c++17", "-I", str(CAPTURE_HEADER_DIR), str(driver), "-o", str(binary)],
        check=True,
    )
    _write_fixture_receipt(binary)
    launcher = tmp_path / "mpirun"
    launcher.write_text('#!/bin/sh\nshift 2\nexec "$@"\n', encoding="utf-8")
    launcher.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    benchmark._directory = tmp_path
    benchmark.exec_path = binary
    lookups = []

    def nvml_lookup(uuid):
        lookups.append(uuid)
        return uuid

    monkeypatch.setattr(gpu_telemetry, "pynvml", SimpleNamespace(
        NVMLError=RuntimeError, nvmlDeviceGetHandleByUUID=nvml_lookup, nvmlDeviceGetUUID=lambda handle: handle,
    ))
    monkeypatch.setattr(gpu_telemetry, "_ensure_nvml_initialized", lambda: None)

    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    benchmark.capture_verification_payload()
    measured = benchmark._last_result

    assert measured is not None
    assert measured.time_ms == 1.0
    capture = tmp_path / "sample_1"
    result = json.loads((capture / "result.json").read_text())
    assert "--dump-input" not in result["command"]
    assert "--dump-output" not in result["command"]
    assert {path.name for path in capture.iterdir()} == {
        "result.json", "input_initial_fields.bin", "output_final_mesh.bin",
    }
    initial = torch.tensor([[4, 5, 8], [2, 1, 6]] * 6, dtype=torch.float32)
    expected = torch.tensor([[4, 3.5, 8], [2, 4.5, 6]] * 2, dtype=torch.float32)
    assert (capture / "input_initial_fields.bin").read_bytes() == initial.numpy().tobytes()
    assert (capture / "output_final_mesh.bin").read_bytes() == expected.numpy().tobytes()
    receipt = benchmark._native_capture_receipt
    assert receipt is not None
    assert receipt["measured_invocation"] is True
    assert receipt["reported_time_ms"] == measured.time_ms
    assert receipt["tensors"][0]["sha256"] == sha256(initial.numpy().tobytes()).hexdigest()
    assert receipt["tensors"][1]["sha256"] == sha256(expected.numpy().tobytes()).hexdigest()

    standalone_output = tmp_path / "standalone.f32"
    standalone = native_common.invoke_native(
        benchmark.workload, binary=binary, launcher=str(launcher),
        json_out=tmp_path / "standalone.json", dump_output=standalone_output,
    )
    assert "capture_records" not in standalone
    assert standalone_output.read_bytes() == expected.numpy().tobytes()

    named_dir = tmp_path / "named-capture"
    named = native_common.invoke_native(
        benchmark.workload, binary=binary, launcher=str(launcher),
        json_out=named_dir / "result.json",
        dump_input=named_dir / "input_initial_fields.bin",
        dump_output=named_dir / "output_final_mesh.bin",
    )
    assert named["capture_records"] == result["capture_records"]
    assert (named_dir / "input_initial_fields.bin").read_bytes() == initial.numpy().tobytes()
    assert (named_dir / "output_final_mesh.bin").read_bytes() == expected.numpy().tobytes()

    devices = benchmark.get_story_metadata()["transfer_cuda_devices"]
    if assignment == "legacy":
        assert devices == []
        assert lookups == []
    elif assignment == "multi_node":
        assert all(not device["single_node"] for device in devices)
        assert lookups == []
        cohort, error = verified_transfer_hardware_cohort({"baseline_transfer_cuda_devices": devices}, [])
        assert cohort is None and "one node" in error
    else:
        assert lookups == [device["uuid"] for device in devices]
        assert [(device["rank"], device["ordinal"]) for device in devices] == [(0, 0), (1, 0)]
        assert "transfer_cuda_devices" not in benchmark.get_native_capture_receipt()
        baseline = {"baseline_transfer_cuda_devices": devices}
        cohort, error = verified_transfer_hardware_cohort(baseline, [{"transfer_cuda_devices": devices[::-1]}])
        assert (cohort, error) == ("2x_b200", None)
        swapped = [
            {**left, "uuid": right["uuid"]} for left, right in zip(devices, reversed(devices), strict=True)
        ]
        cohort, error = verified_transfer_hardware_cohort(baseline, [{"transfer_cuda_devices": swapped}])
        assert cohort is None and "same CUDA device identities" in error

    benchmark.prepare_timed_iteration()
    if assignment == "rank_swap":
        with pytest.raises(RuntimeError, match="device identities changed across timed samples"):
            benchmark.benchmark_fn()
        assert benchmark.get_native_capture_receipt() is None
    else:
        benchmark.benchmark_fn()
        assert benchmark.get_native_capture_receipt()["measured_times_ms"] == [1.0, 1.0]


@pytest.mark.parametrize(
    ("exit_code", "message", "should_skip"),
    [
        (3, "SKIPPED: rank 0: unsupported capability", True),
        (3, "UCX warning from MPI launcher\nSKIPPED: rank 0: unsupported capability", True),
        (3, "WARNING: SKIPPED: optional probe", False),
        (1, "SKIPPED: optional probe", False),
        (3, "SKIPPED: optional probe\nFAIL FAST: native setup failed", False),
        (3, "SKIPPED: rank 0: unsupported capability\nERROR: rank 1: CUDA copy failed", False),
    ],
)
def test_mpi_exit_must_bind_a_canonical_capability_skip(
    tmp_path: Path, exit_code: int, message: str, should_skip: bool,
) -> None:
    binary = tmp_path / "jacobi_native"
    binary.write_bytes(b"CPU process custody fixture")
    _write_fixture_receipt(binary)
    launcher = tmp_path / "mpi_launcher"
    stream = "sys.stderr" if should_skip else "sys.stdout"
    launcher.write_text(
        f"#!{sys.executable}\nimport sys\nprint({message!r}, file={stream})\nsys.exit({exit_code})\n",
        encoding="utf-8",
    )
    launcher.chmod(0o700)
    json_out = tmp_path / "result.json"

    error_type = native_common.NativeUnavailable if should_skip else RuntimeError
    with pytest.raises(error_type) as error:
        native_common.invoke_native(
            native_common.NativeWorkload(backend="mpi"),
            binary=binary,
            json_out=json_out,
            launcher=str(launcher),
        )

    assert not json_out.exists()
    if should_skip:
        assert str(error.value) == message.splitlines()[-1]
    else:
        assert type(error.value) is RuntimeError
        assert f"subprocess exited with code {exit_code}" in str(error.value)
        assert extract_benchmark_skip_reason((str(error.value),)) is None


def _captured_benchmark(tmp_path: Path) -> tuple[NativeJacobiBenchmark, dict[str, torch.Tensor]]:
    benchmark = NativeJacobiBenchmark(overlapped=False)
    benchmark.apply_target_overrides(
        [
            "--backend",
            "mpi",
            "--nx",
            "3",
            "--ny",
            "4",
            "--steps",
            "1",
            "--ranks",
            "2",
        ]
    )
    initial = torch.arange(
        2 * benchmark.workload.initial_field_elements,
        dtype=torch.float32,
    ).reshape(2, benchmark.workload.initial_field_elements)
    output = torch.arange(
        benchmark.workload.ny * benchmark.workload.nx,
        dtype=torch.float32,
    ).reshape(benchmark.workload.ny, benchmark.workload.nx)
    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()
    (capture_dir / "input_initial_fields.bin").write_bytes(initial.numpy().tobytes())
    (capture_dir / "output_final_mesh.bin").write_bytes(output.numpy().tobytes())
    input_bytes = initial.numel() * initial.element_size()
    output_bytes = output.numel() * output.element_size()
    stdout = "\n".join(
        (
            "TIME_MS: 1.25",
            "AISP_CAPTURE_V1 role=input name=initial_fields dtype=float32 "
            f"shape=2,{benchmark.workload.initial_field_elements} bytes={input_bytes} "
            "file=input_initial_fields.bin phase=post_timing build=perf",
            "AISP_CAPTURE_V1 role=output name=final_mesh dtype=float32 "
            f"shape={benchmark.workload.ny},{benchmark.workload.nx} bytes={output_bytes} "
            "file=output_final_mesh.bin phase=post_timing build=perf",
        )
    )
    benchmark.exec_path = tmp_path / "jacobi_native"
    benchmark._load_native_capture(
        capture_dir=capture_dir,
        stdout=stdout,
        provenance="measured_invocation",
        binary_sha256=sha256(b"jacobi-perf-binary").hexdigest(),
        time_ms=1.25,
    )
    benchmark._native_sample_times_ms = [1.25]
    assert benchmark._native_capture_receipt is not None
    benchmark._native_capture_receipt["measured_times_ms"] = [1.25]
    benchmark._last_result = BinaryRunResult(1.25, stdout, "")
    return benchmark, {"final_mesh": output}


def test_direct_verifier_admits_receipt_bound_native_capture_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    benchmark, outputs = _captured_benchmark(tmp_path)
    runner = VerifyRunner(persist_golden=False)
    signature = coerce_input_signature(benchmark.get_input_signature())
    inputs = benchmark.get_verify_inputs()

    with pytest.raises(ValueError, match="Input 'workload'.*missing"):
        runner._validate_inputs_match_signature(signature, inputs)

    input_hashes, receipt = runner.get_measured_native_capture(
        benchmark,
        outputs,
        [1.25],
    )
    assert input_hashes == {
        "initial_fields": sha256(
            (tmp_path / "capture" / "input_initial_fields.bin").read_bytes()
        ).hexdigest()
    }
    assert receipt is not None
    assert receipt["input_bytes"] == inputs["initial_fields"].numel() * 4
    assert benchmark.parameter_signature_only is True

    tolerance = _OutputToleranceSnapshot(
        value=ToleranceSpec(rtol=0.0, atol=2e-6),
        output_tolerances=None,
        error=None,
    )
    monkeypatch.setattr(
        runner,
        "_run_with_seed",
        lambda *_args, **_kwargs: (
            outputs,
            {},
            {},
            inputs,
            signature,
            tolerance,
            None,
        ),
    )
    monkeypatch.setattr(runner, "_enforce_skip_policy", lambda *_args: None)
    result = runner.verify_baseline(
        benchmark,
        VerifyConfig(skip_workload_check=True),
    )
    assert result.passed, result.reason


def test_jacobi_source_keeps_named_dumps_and_uses_common_capture_records() -> None:
    source = (LAB_ROOT / "jacobi_native.cu").read_text(encoding="utf-8")
    assert '#include "../../core/common/headers/cuda_capture.cuh"' in source
    assert "aisp_capture::write_host_tensor_file(" in source
    assert source.count("aisp_capture::emit_tensor_record(") == 2
    assert "build=perf" not in source
    assert "std::ofstream file(dump_path" in source
    assert 'write_field_artifacts("input", "initial_fields", shape, fields, solver.options.dump_input)' in source
    assert 'write_field_artifacts("output", "final_mesh", shape, output, options.dump_output)' in source
    assert source.index('std::cout << "TIME_MS: "') < source.index(
        "aisp_capture::emit_tensor_record("
    )


def test_jacobi_binds_rank_devices_before_timing_and_gathers_afterwards() -> None:
    source = (LAB_ROOT / "jacobi_native.cu").read_text(encoding="utf-8")
    assert source.index("nvshmemx_init_attr(") < source.index("        require_selected_device();\n        const std::size_t elements")
    assert source.index("solver.measured_device_identity()") < source.index('NVTX_RANGE("compute_graph:jacobi_steady_state")')
    observer = source.split("measured_device_identity() const", 1)[1].split("    void setup()", 1)[0]
    assert "slot < fields.size()" in observer
    assert "aisp_cuda_device::observe(fields[slot], device, identity)" in observer
    assert "std::memcmp(identity.properties.uuid.bytes, setup_device_uuid.bytes" in observer
    assert "mapping{solver.domain.rows, measured_identity.ordinal" in source
    assert source.index("const double steady_ms") < source.index("MPI_Gather(measured_device.uuid.bytes")
    assert source.index("const double steady_ms") < source.index("MPI_Gather(measured_device.name")


@pytest.mark.skipif(not CXX_COMMAND or shutil.which(CXX_COMMAND[0]) is None, reason="C++ compiler is required")
def test_allocation_observer_binds_pointer_devices_across_remaps(tmp_path: Path) -> None:
    (tmp_path / "cuda_runtime.h").write_text(
        """
#pragma once
enum cudaError_t { cudaSuccess, cudaErrorInvalidDevice, cudaErrorInvalidValue };
enum cudaMemoryType { cudaMemoryTypeHost, cudaMemoryTypeDevice };
struct cudaPointerAttributes { cudaMemoryType type; int device; };
struct cudaDeviceProp { struct { char bytes[16]; } uuid; char name[64]; };
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* buffer);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int ordinal);
""",
        encoding="utf-8",
    )
    source = tmp_path / "observe.cpp"
    binary = tmp_path / "observe"
    source.write_text(
        """
#include "cuda_device_identity.cuh"
#include "memory_transfer_device_receipt.cuh"
#include <cassert>
#include <cstring>

float first{}, second{}, host{};
int second_ordinal = 1;
int physical_ids[2] = {3, 8};

cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* buffer) {
    if (buffer == &first || buffer == &second) {
        *attributes = {cudaMemoryTypeDevice, buffer == &first ? 1 : second_ordinal};
    } else if (buffer == &host) {
        *attributes = {cudaMemoryTypeHost, 1};
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int ordinal) {
    properties->uuid.bytes[15] = static_cast<char>(physical_ids[ordinal]);
    std::strcpy(properties->name, "Fixture GPU");
    return cudaSuccess;
}

int main() {
    aisp_cuda_device::DeviceIdentity a;
    transfer_capture::DeviceIdentity b;
    assert(aisp_cuda_device::observe(&first, 1, a) == cudaSuccess);
    assert(transfer_capture::observe(&second, 1, b) == cudaSuccess);
    assert(a.ordinal == 1 && b.ordinal == 1);
    assert(a.properties.uuid.bytes[15] == 8 && b.properties.uuid.bytes[15] == 8);
    physical_ids[0] = 8;
    physical_ids[1] = 3;
    assert(aisp_cuda_device::observe(&first, 1, a) == cudaSuccess);
    assert(transfer_capture::observe(&second, 1, b) == cudaSuccess);
    assert(a.ordinal == 1 && b.ordinal == 1);
    assert(a.properties.uuid.bytes[15] == 3 && b.properties.uuid.bytes[15] == 3);
    second_ordinal = 0;
    assert(aisp_cuda_device::observe(&second, 1, b) == cudaErrorInvalidDevice);
    assert(aisp_cuda_device::observe(&host, 1, b) == cudaErrorInvalidDevice);
    assert(aisp_cuda_device::observe(nullptr, 1, b) == cudaErrorInvalidValue);
}
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            *CXX_COMMAND, "-std=c++17", "-Wall", "-Wextra", "-Werror",
            "-I", str(tmp_path), "-I", str(CAPTURE_HEADER_DIR), "-I", str(CODE_ROOT / "ch02"),
            str(source), "-o", str(binary),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("fault", ["missing_model", "duplicate_uuid", "bad_group_size"])
def test_jacobi_rejects_incomplete_rank_device_records(fault: str) -> None:
    records = [
        {
            "rank": rank, "device_ordinal": 0, "device_model": "NVIDIA B200",
            "device_uuid": f"00000000-0000-0000-0000-0000000000{rank + 1:02d}",
            "shared_group_size": 2,
        }
        for rank in range(2)
    ]
    if fault == "missing_model":
        del records[1]["device_model"]
    elif fault == "duplicate_uuid":
        records[1]["device_uuid"] = records[0]["device_uuid"]
    else:
        records[1]["shared_group_size"] = 3

    with pytest.raises(RuntimeError, match="incomplete rank device identities|multiple ranks"):
        native_common.read_rank_device_roster(records)


@pytest.mark.skipif(os.name != "posix", reason="Standalone cancellation uses POSIX process groups")
@pytest.mark.parametrize(
    "cancel_signal,terminal_group,wrapper_kind",
    [
        (signal.SIGINT, False, None),
        (signal.SIGTERM, False, None),
        (signal.SIGINT, True, "exec"),
        (signal.SIGTERM, False, "forward"),
    ],
)
def test_standalone_jacobi_waits_for_mpi_ranks_to_be_reaped(
    tmp_path: Path, cancel_signal: signal.Signals, terminal_group: bool, wrapper_kind: str | None,
) -> None:
    launcher = tmp_path / "local_mpi"
    launcher.write_text(
        f"#!{sys.executable}\n"
        """
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

root = Path(__file__).parent
if sys.argv[1] == "--rank":
    rank = sys.argv[2]

    def finish(signum, frame):
        (root / f"rank-{rank}.cleaned").write_text(str(signum))
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, finish)
    marker = root / f"rank-{rank}.json"
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps([os.getpid(), os.getpgrp(), os.getppid()]))
    temporary.replace(marker)
    while True:
        signal.pause()

ranks = []
cleanup_started = False

def terminate_job(signum, frame):
    global cleanup_started
    if cleanup_started:
        return
    cleanup_started = True
    print("launcher forwarding cancellation", file=sys.stderr, flush=True)
    for rank in ranks:
        rank.send_signal(signal.SIGTERM)

signal.signal(signal.SIGTERM, terminate_job)
signal.signal(signal.SIGINT, terminate_job)
for rank in range(2):
    ranks.append(subprocess.Popen(
        [sys.executable, __file__, "--rank", str(rank)], process_group=0,
    ))
for rank in ranks:
    if rank.wait() != 0:
        raise SystemExit(1)
(root / "launcher-cleaned").write_text(str(os.getpgrp()))
print("launcher reaped its ranks", flush=True)
""",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    _write_fixture_receipt(launcher)
    result_path = tmp_path / "result.json"
    command = [
        sys.executable, str(LAB_ROOT / "run_lab_multi_gpu_communication.py"),
        "--backend", "mpi",
        "--binary", str(launcher), "--json-out", str(result_path),
    ]
    if wrapper_kind is not None:
        wrapper = tmp_path / "mpi_wrapper"
        if wrapper_kind == "exec":
            wrapper.write_text('#!/bin/sh\nexec "$@"\n', encoding="utf-8")
        else:
            wrapper.write_text(
                f"#!{sys.executable}\n"
                """
import signal
import subprocess
import sys

child = subprocess.Popen(sys.argv[1:])
signal.signal(signal.SIGINT, lambda sig, _frame: child.send_signal(sig))
signal.signal(signal.SIGTERM, lambda sig, _frame: child.send_signal(sig))
raise SystemExit(child.wait())
""",
                encoding="utf-8",
            )
        wrapper.chmod(0o755)
        command.extend(["--launcher", str(wrapper), "--launcher-arg", str(launcher)])
    else:
        command.extend(["--launcher", str(launcher)])
    ready = [tmp_path / f"rank-{rank}.json" for rank in range(2)]
    ranks_reaped = False
    with (tmp_path / "standalone.log").open("w+", encoding="utf-8") as messages:
        cli = subprocess.Popen(
            command, stdout=messages, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            while cli.poll() is None and not all(path.is_file() for path in ready):
                time.sleep(0.02)
            messages.seek(0)
            assert all(path.is_file() for path in ready), messages.read()
            ranks = [json.loads(path.read_text()) for path in ready]
            assert all(pid == pgid != cli.pid for pid, pgid, _ in ranks)
            assert {os.getpgid(parent) for _, _, parent in ranks} == {cli.pid}

            if terminal_group:
                os.killpg(cli.pid, cancel_signal)
            else:
                cli.send_signal(cancel_signal)

            assert cli.wait() == 128 + cancel_signal
            assert (tmp_path / "launcher-cleaned").read_text() == str(cli.pid)
            ranks_reaped = True
            assert all(
                (tmp_path / f"rank-{rank}.cleaned").read_text() == str(signal.SIGTERM.value)
                for rank in range(2)
            )
            assert not result_path.exists()
            messages.seek(0)
            output = messages.read()
            assert "launcher forwarding cancellation" in output
            assert "launcher reaped its ranks" in output
        finally:
            if not ranks_reaped:
                for marker in ready:
                    if marker.is_file():
                        rank_pid, _, _ = json.loads(marker.read_text())
                        try:
                            os.kill(rank_pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                try:
                    os.killpg(cli.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                cli.wait()
