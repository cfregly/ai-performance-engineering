"""Regression tests for deferred native tensor capture records."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def deferred_capture_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required to exercise the native capture header")

    build_dir = tmp_path_factory.mktemp("deferred-native-capture")
    source = build_dir / "capture.cpp"
    executable = build_dir / "capture"
    header_dir = Path(__file__).resolve().parents[1] / "core" / "common" / "headers"
    source.write_text(
        r'''
#include "cuda_capture.cuh"

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    const float output[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const bool record_only = argc > 1 && std::strcmp(argv[1], "record-only") == 0;
    const bool wrote = record_only ? false : aisp_capture::write_host_tensor_file(
        "output", "C", "float32", "2,2", output, sizeof(output));
    std::printf("WROTE: %d\n", wrote ? 1 : 0);
    std::puts("TIME_MS: 0.25");
    if (argc > 1 && std::strcmp(argv[1], "wrong-size") == 0) {
        aisp_capture::emit_tensor_record(
            "output", "C", "float32", "2,2", sizeof(output) + 1);
        return 0;
    }
    const bool emitted = aisp_capture::emit_tensor_record(
        "output", "C", "float32", "2,2", sizeof(output));
    std::printf("EMITTED: %d\n", emitted ? 1 : 0);
    return 0;
}
''',
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(header_dir),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
    )
    return executable


def test_deferred_record_follows_time_and_keeps_exact_bytes(
    deferred_capture_binary: Path, tmp_path: Path
) -> None:
    env = os.environ.copy()
    env["AISP_CAPTURE_DIR"] = str(tmp_path)
    completed = subprocess.run(
        [str(deferred_capture_binary)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    time_offset = completed.stdout.index("TIME_MS: 0.25")
    record_offset = completed.stdout.index("AISP_CAPTURE_V1")
    assert time_offset < record_offset
    assert "WROTE: 1" in completed.stdout
    assert "EMITTED: 1" in completed.stdout
    assert (tmp_path / "output_C.bin").read_bytes() == bytes(
        b"\x00\x00\x80?\x00\x00\x00@\x00\x00@@\x00\x00\x80@"
    )


def test_deferred_record_rejects_a_size_that_was_not_written(
    deferred_capture_binary: Path, tmp_path: Path
) -> None:
    env = os.environ.copy()
    env["AISP_CAPTURE_DIR"] = str(tmp_path)
    completed = subprocess.run(
        [str(deferred_capture_binary), "wrong-size"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode != 0
    assert "Could not emit native capture record for complete file" in completed.stderr
    assert "AISP_CAPTURE_V1" not in completed.stdout


def test_deferred_record_rejects_an_exact_stale_file(
    deferred_capture_binary: Path, tmp_path: Path
) -> None:
    env = os.environ.copy()
    env["AISP_CAPTURE_DIR"] = str(tmp_path)
    (tmp_path / "output_C.bin").write_bytes(bytes(16))
    completed = subprocess.run(
        [str(deferred_capture_binary), "record-only"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode != 0
    assert "Could not emit native capture record for complete file" in completed.stderr
    assert "AISP_CAPTURE_V1" not in completed.stdout


def test_deferred_capture_is_dormant_without_a_capture_directory(
    deferred_capture_binary: Path,
) -> None:
    env = os.environ.copy()
    env.pop("AISP_CAPTURE_DIR", None)
    completed = subprocess.run(
        [str(deferred_capture_binary)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    assert "WROTE: 0" in completed.stdout
    assert "EMITTED: 0" in completed.stdout
    assert "AISP_CAPTURE_V1" not in completed.stdout
