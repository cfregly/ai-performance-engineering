"""Chapter 11 native host-output liveness and timing-boundary regressions."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ch11.baseline_warp_specialized_multistream import (
    BaselineWarpSpecializedMultistreamBenchmark,
)
from ch11.baseline_warp_specialized_two_pipelines_driver import (
    BaselineWarpSpecializedTwoPipelinesDriverBenchmark,
)
from ch11.optimized_warp_specialized_multistream import (
    OptimizedWarpSpecializedMultistreamBenchmark,
)
from ch11.optimized_warp_specialized_two_pipelines_driver import (
    OptimizedWarpSpecializedTwoPipelinesDriverBenchmark,
)


CODE_ROOT = Path(__file__).resolve().parents[1]

NATIVE_HOST_OUTPUT_CASES = (
    (
        "ch11/baseline_warp_specialized_multistream.cu",
        "process_batches(batches);",
    ),
    (
        "ch11/optimized_warp_specialized_multistream.cu",
        "process_batches(batches);",
    ),
    (
        "ch11/baseline_warp_specialized_two_pipelines_driver.cu",
        "for (int tile = 0; tile < batches; ++tile)",
    ),
    (
        "ch11/optimized_warp_specialized_two_pipelines_driver.cu",
        "process_tiles(tiles_per_stream, slot);",
    ),
)


def test_device_only_poison_can_leave_a_stale_host_result_looking_valid() -> None:
    host_output = [3.0, 4.0]
    device_output = [math.nan, math.nan]

    assert all(math.isfinite(value) for value in host_output)
    assert not all(math.isfinite(value) for value in device_output)

    host_output[:] = [math.nan] * len(host_output)
    assert not all(math.isfinite(value) for value in host_output)

    host_output[:] = [5.0, 6.0]
    assert all(math.isfinite(value) for value in host_output)


def test_pinned_host_capture_poison_covers_and_checks_the_complete_output() -> None:
    source = (CODE_ROOT / "ch11" / "streamed_workload.cuh").read_text(
        encoding="utf-8"
    )
    poison = source.split("void poison_output()", maxsplit=1)[1].split(
        "void capture", maxsplit=1
    )[0]
    capture = source.split("void capture", maxsplit=1)[1]

    assert "std::fill_n(c, elements_, std::numeric_limits<float>::quiet_NaN())" in poison
    assert "for (size_t index = 0; index < elements_; ++index)" in capture
    assert "!std::isfinite(c[index])" in capture
    assert "Measured output delivery incomplete" in capture
    assert capture.index("!std::isfinite(c[index])") < capture.index(
        "aisp_capture::write_host_tensor"
    )


@pytest.mark.parametrize(("relative_path", "timed_work"), NATIVE_HOST_OUTPUT_CASES)
def test_host_output_poison_is_after_warmup_and_before_timed_delivery(
    relative_path: str,
    timed_work: str,
) -> None:
    source = (CODE_ROOT / relative_path).read_text(encoding="utf-8")
    poison = source.index("host.poison_output();")
    device_poison = source.rfind("0xff", 0, poison)
    warmup_complete = source.rfind("cudaDeviceSynchronize()", 0, poison)
    timing_start = source.index("const auto start", poison)
    measured_work = source.index(timed_work, timing_start)
    timing_stop = source.index("const auto stop", measured_work)
    capture = source.index("host.capture(", timing_stop)

    assert device_poison >= 0
    assert device_poison < warmup_complete < poison
    assert poison < timing_start < measured_work < timing_stop < capture
    assert source.count("host.poison_output();") == 1


@pytest.mark.parametrize(
    ("benchmark_cls", "output_shape", "bytes_per_iteration"),
    (
        (BaselineWarpSpecializedMultistreamBenchmark, (4096, 32, 32), 50_331_648.0),
        (OptimizedWarpSpecializedMultistreamBenchmark, (4096, 32, 32), 50_331_648.0),
        (
            BaselineWarpSpecializedTwoPipelinesDriverBenchmark,
            (128, 1024),
            1_572_864.0,
        ),
        (
            OptimizedWarpSpecializedTwoPipelinesDriverBenchmark,
            (128, 1024),
            1_572_864.0,
        ),
    ),
)
def test_host_liveness_repair_preserves_declared_full_output_and_workload_bytes(
    benchmark_cls,
    output_shape: tuple[int, ...],
    bytes_per_iteration: float,
) -> None:
    benchmark = benchmark_cls()
    metadata = benchmark.get_workload_metadata()

    assert benchmark.capture_spec is not None
    assert len(benchmark.capture_spec.outputs) == 1
    assert benchmark.capture_spec.outputs[0].name == "C"
    assert benchmark.capture_spec.outputs[0].dtype == "float32"
    assert benchmark.capture_spec.outputs[0].shape == output_shape
    assert metadata.bytes_per_iteration == bytes_per_iteration
    assert metadata.requests_per_iteration == 1.0
