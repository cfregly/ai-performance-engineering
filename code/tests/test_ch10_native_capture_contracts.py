from __future__ import annotations

from pathlib import Path
from shlex import quote

import pytest

from ch10.baseline_atomic_reduction import BaselineAtomicReductionBenchmark
from ch10.baseline_cluster_group import BaselineClusterGroupBenchmark
from ch10.baseline_cluster_group_no_dsmem import BaselineClusterGroupNoDSMEMBenchmark
from ch10.baseline_cluster_group_single_cta import BaselineClusterGroupSingleCtaBenchmark
from ch10.baseline_cluster_multicast import BaselineClusterMulticastBenchmark
from ch10.baseline_cooperative_persistent import BaselineCooperativePersistentBenchmark
from ch10.baseline_double_buffered_pipeline import BaselineDoubleBufferedPipelineBenchmark
from ch10.baseline_dsmem_reduction import BaselineDSMEMReductionBenchmark
from ch10.baseline_flash_attn_tma_micro_pipeline import (
    BaselineFlashAttnTmaMicroPipelineBenchmark,
)
from ch10.baseline_pipeline_3stage import BaselinePipeline3StageBenchmark
from ch10.baseline_tma_2d_pipeline import BaselineTma2DPipelineBenchmark
from ch10.baseline_warp_spec_pingpong import BaselineWarpSpecPingPongBenchmark
from ch10.cluster_group_utils import should_skip_cluster_error
from ch10.optimized_atomic_reduction import OptimizedAtomicReductionBenchmark
from ch10.optimized_cluster_group import OptimizedClusterGroupBenchmark
from ch10.optimized_cluster_group_no_dsmem import OptimizedClusterGroupNoDSMEMBenchmark
from ch10.optimized_cluster_group_single_cta import OptimizedClusterGroupSingleCtaBenchmark
from ch10.optimized_cluster_multicast import OptimizedClusterMulticastBenchmark
from ch10.optimized_cooperative_persistent import OptimizedCooperativePersistentBenchmark
from ch10.optimized_double_buffered_pipeline import OptimizedDoubleBufferedPipelineBenchmark
from ch10.optimized_dsmem_reduction import OptimizedDSMEMReductionBenchmark
from ch10.optimized_dsmem_reduction_cluster_atomic import (
    OptimizedDSMEMClusterAtomicBenchmark,
)
from ch10.optimized_dsmem_reduction_v3 import OptimizedDSMEMReductionV3Benchmark
from ch10.optimized_dsmem_reduction_warp_specialized import (
    OptimizedDSMEMWarpSpecializedBenchmark,
)
from ch10.optimized_flash_attn_tma_micro_pipeline import (
    OptimizedFlashAttnTmaMicroPipelineBenchmark,
)
from ch10.optimized_pipeline_3stage import OptimizedPipeline3StageBenchmark
from ch10.optimized_tma_2d_pipeline import OptimizedTma2DPipelineBenchmark
from ch10.optimized_warp_spec_pingpong import OptimizedWarpSpecPingPongBenchmark


CH10_ROOT = Path(__file__).resolve().parents[1] / "ch10"


PAIR_CLASSES = (
    (BaselineAtomicReductionBenchmark, OptimizedAtomicReductionBenchmark),
    (BaselineClusterGroupBenchmark, OptimizedClusterGroupBenchmark),
    (BaselineClusterGroupNoDSMEMBenchmark, OptimizedClusterGroupNoDSMEMBenchmark),
    (BaselineClusterGroupSingleCtaBenchmark, OptimizedClusterGroupSingleCtaBenchmark),
    (BaselineClusterMulticastBenchmark, OptimizedClusterMulticastBenchmark),
    (BaselineCooperativePersistentBenchmark, OptimizedCooperativePersistentBenchmark),
    (BaselineDoubleBufferedPipelineBenchmark, OptimizedDoubleBufferedPipelineBenchmark),
    (BaselineDSMEMReductionBenchmark, OptimizedDSMEMReductionBenchmark),
    (BaselineDSMEMReductionBenchmark, OptimizedDSMEMClusterAtomicBenchmark),
    (BaselineDSMEMReductionBenchmark, OptimizedDSMEMReductionV3Benchmark),
    (BaselineDSMEMReductionBenchmark, OptimizedDSMEMWarpSpecializedBenchmark),
    (
        BaselineFlashAttnTmaMicroPipelineBenchmark,
        OptimizedFlashAttnTmaMicroPipelineBenchmark,
    ),
    (BaselinePipeline3StageBenchmark, OptimizedPipeline3StageBenchmark),
    (BaselineTma2DPipelineBenchmark, OptimizedTma2DPipelineBenchmark),
    (BaselineWarpSpecPingPongBenchmark, OptimizedWarpSpecPingPongBenchmark),
)


@pytest.mark.parametrize(("baseline_cls", "optimized_cls"), PAIR_CLASSES)
def test_ch10_pairs_capture_matching_complete_tensor_contracts(
    baseline_cls: type, optimized_cls: type
) -> None:
    baseline = baseline_cls()
    optimized = optimized_cls()

    assert baseline.capture_spec is not None
    assert optimized.capture_spec is not None
    assert baseline.capture_spec.inputs == optimized.capture_spec.inputs
    assert baseline.capture_spec.outputs == optimized.capture_spec.outputs
    assert baseline.get_input_signature() == optimized.get_input_signature()
    if "batch_size" in baseline._workload_params:
        assert baseline._workload_params["batch_size"] == baseline.get_input_signature()[
            "batch_size"
        ]
        assert optimized._workload_params["batch_size"] == optimized.get_input_signature()[
            "batch_size"
        ]
    assert baseline._workload_params["timed_iterations"] == optimized._workload_params[
        "timed_iterations"
    ]

    # A reduction result may be a vector. A scalar checksum is never the pair output.
    assert all(spec.numel > 1 for spec in baseline.capture_spec.outputs)
    assert all(spec.numel > 1 for spec in optimized.capture_spec.outputs)

    expected_bytes = float(
        sum(spec.byte_count for spec in (*baseline.capture_spec.inputs, *baseline.capture_spec.outputs))
    )
    assert baseline.get_workload_metadata().bytes_per_iteration == expected_bytes
    assert optimized.get_workload_metadata().bytes_per_iteration == expected_bytes


CAPTURE_SOURCES = (
    "baseline_atomic_reduction.cu",
    "optimized_atomic_reduction.cu",
    "baseline_cluster_group.cu",
    "optimized_cluster_group.cu",
    "baseline_cluster_group_no_dsmem.cu",
    "optimized_cluster_group_no_dsmem.cu",
    "optimized_cluster_group_single_cta.cu",
    "tma_multicast_baseline.cu",
    "tma_multicast_cluster.cu",
    "baseline_cooperative_persistent.cu",
    "optimized_cooperative_persistent.cu",
    "baseline_double_buffered_pipeline.cu",
    "optimized_double_buffered_pipeline.cu",
    "baseline_dsmem_reduction.cu",
    "optimized_dsmem_reduction.cu",
    "optimized_dsmem_reduction_cluster_atomic.cu",
    "optimized_dsmem_reduction_v3.cu",
    "optimized_dsmem_reduction_warp_specialized.cu",
    "baseline_flash_attn_tma_micro_pipeline.cu",
    "optimized_flash_attn_tma_micro_pipeline.cu",
    "baseline_pipeline_3stage.cu",
    "optimized_pipeline_3stage.cu",
    "tma_2d_pipeline_blackwell.cu",
    "baseline_warp_spec_pingpong.cu",
    "optimized_warp_spec_pingpong.cu",
)


@pytest.mark.parametrize("source_name", CAPTURE_SOURCES)
def test_ch10_native_sources_report_post_timing_tensors_and_repeat_count(
    source_name: str,
) -> None:
    source = (CH10_ROOT / source_name).read_text(encoding="utf-8")

    assert "cuda_capture.cuh" in source
    assert "aisp_capture::write_host_tensor" in source
    assert source.count("AISP_TIMED_REPEATS") == 1


def test_ch10_dsmem_variants_use_the_baseline_output_partition() -> None:
    source_names = (
        "baseline_dsmem_reduction.cu",
        "optimized_dsmem_reduction.cu",
        "optimized_dsmem_reduction_cluster_atomic.cu",
        "optimized_dsmem_reduction_v3.cu",
        "optimized_dsmem_reduction_warp_specialized.cu",
    )
    for source_name in source_names:
        source = (CH10_ROOT / source_name).read_text(encoding="utf-8")
        assert "ELEMENTS_PER_BLOCK = 4096" in source
        assert "CLUSTER_SIZE = 4" in source

    optimized = OptimizedDSMEMReductionBenchmark()
    assert optimized.run_args == ["--dsmem-only"]


def test_atomic_reduction_requires_exact_group_outputs() -> None:
    assert BaselineAtomicReductionBenchmark().get_output_tolerance() == (0.0, 0.0)
    assert OptimizedAtomicReductionBenchmark().get_output_tolerance() == (0.0, 0.0)


def test_ch10_repaired_repeat_and_warmup_contracts_are_matched() -> None:
    baseline_double = (CH10_ROOT / "baseline_double_buffered_pipeline.cu").read_text(
        encoding="utf-8"
    )
    optimized_double = (CH10_ROOT / "optimized_double_buffered_pipeline.cu").read_text(
        encoding="utf-8"
    )
    assert "const int iterations = 5;" in baseline_double
    assert "const int iterations = 5;" in optimized_double

    optimized_cluster = (CH10_ROOT / "optimized_cluster_group.cu").read_text(
        encoding="utf-8"
    )
    args_position = optimized_cluster.index("void* args[]")
    warmup_position = optimized_cluster.index("cudaLaunchKernelExC", args_position)
    event_position = optimized_cluster.index("cudaEventCreate", args_position)
    assert warmup_position < event_position

    for source_name in (
        "baseline_cooperative_persistent.cu",
        "optimized_cooperative_persistent.cu",
    ):
        source = (CH10_ROOT / source_name).read_text(encoding="utf-8")
        timed_input_position = source.index("h_timed_input")
        event_position = source.index("cudaEventRecord(start)")
        assert timed_input_position < event_position


def test_cluster_group_pairs_use_exact_dyadic_inputs_and_outputs() -> None:
    cluster_pairs = (
        (BaselineClusterGroupBenchmark, OptimizedClusterGroupBenchmark),
        (BaselineClusterGroupNoDSMEMBenchmark, OptimizedClusterGroupNoDSMEMBenchmark),
        (BaselineClusterGroupSingleCtaBenchmark, OptimizedClusterGroupSingleCtaBenchmark),
    )
    for baseline_cls, optimized_cls in cluster_pairs:
        assert baseline_cls().get_output_tolerance() == (0.0, 0.0)
        assert optimized_cls().get_output_tolerance() == (0.0, 0.0)


def test_dsmem_only_mode_does_not_reference_an_unmeasured_standard_time() -> None:
    source = (CH10_ROOT / "optimized_dsmem_reduction.cu").read_text(encoding="utf-8")
    assert "float avg_standard = 0.0f;" in source
    summary_position = source.index('printf("\\nSummary:')
    guard_position = source.rfind("if (!dsmem_only)", 0, summary_position)
    assert guard_position >= 0


def test_tma_2d_capture_preserves_the_selected_timed_output() -> None:
    source = (CH10_ROOT / "tma_2d_pipeline_blackwell.cu").read_text(encoding="utf-8")
    tma_elapsed = source.index("cudaEventElapsedTime(&tma_ms")
    selected_copy = source.index("capture timed TMA output")
    baseline_timing = source.index("// Benchmark baseline path")
    assert tma_elapsed < selected_copy < baseline_timing


@pytest.mark.parametrize(
    "source_name",
    (
        "optimized_cluster_group.cu",
        "baseline_warp_specialized_cluster_pipeline.cu",
        "optimized_warp_specialized_cluster_pipeline.cu",
    ),
)
def test_native_dsmem_gate_distinguishes_capability_from_probe_failure(source_name: str) -> None:
    source = (CH10_ROOT / source_name).read_text(encoding="utf-8")
    assert "#ifdef cudaDevAttrClusterLaunch" not in source
    gate = source.split("cudaDeviceGetAttribute(&cluster_launch, cudaDevAttrClusterLaunch", maxsplit=1)[1]
    query_error, gate = gate.split("if (cluster_launch == 0)", maxsplit=1)
    unsupported, probe = gate.split("ProbeResult probe = probe_dsmem_support()", maxsplit=1)
    probe_failure = probe.split("if (!probe.ok) {", maxsplit=1)[1].split("\n    }", maxsplit=1)[0]
    assert "ERROR:" in query_error and "return 1;" in query_error
    assert "SKIPPED:" in unsupported and "return 3;" in unsupported
    assert "ERROR: DSMEM probe failed" in probe_failure and "return 1;" in probe_failure
    assert "SKIPPED:" not in probe_failure


@pytest.mark.parametrize(
    "benchmark_type",
    (
        BaselineClusterGroupBenchmark,
        BaselineClusterGroupNoDSMEMBenchmark,
        OptimizedClusterGroupBenchmark,
        OptimizedClusterGroupNoDSMEMBenchmark,
    ),
)
@pytest.mark.parametrize(
    ("status", "diagnostic", "expected"),
    (
        (3, "SKIPPED: Thread block clusters unsupported", "^SKIPPED: Thread block clusters unsupported"),
        (1, "ERROR: native reduction failed", "^Native subprocess exited with code 1:"),
        (1, "ERROR: DSMEM probe failed: cluster target block not present", "^Native subprocess exited with code 1:"),
        (1, "SKIPPED: forged capability message", "^Native subprocess exited with code 1:"),
        (3, "SKIPPED: misleading skip\nERROR: native reduction failed", "^Native subprocess exited with code 3:"),
    ),
)
def test_cluster_group_wrapper_preserves_native_skip_and_failure(
    tmp_path: Path, benchmark_type: type, status: int, diagnostic: str, expected: str
) -> None:
    executable = tmp_path / "cluster_group"
    executable.write_text(
        f"#!/bin/sh\nprintf '%s\\n' {quote(diagnostic)} >&2\nexit {status}\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    benchmark = benchmark_type()
    benchmark.exec_path = executable

    benchmark.prepare_timed_iteration()
    with pytest.raises(RuntimeError, match=expected) as exc:
        benchmark.benchmark_fn()

    assert diagnostic in str(exc.value)
    assert benchmark.last_time_ms is None


@pytest.mark.parametrize(
    ("diagnostic", "expected"),
    (
        ("SKIPPED: Thread block clusters unsupported", True),
        ("cluster target block not present", False),
        ("ERROR: runtime fault\nSKIPPED: a secondary message", False),
        ("SKIPPED: a stale message\nERROR: runtime fault", False),
        ("Native subprocess exited with code 1: cluster_group\nSKIPPED: a forged capability", False),
    ),
)
def test_cluster_helper_only_recognizes_primary_capability_errors(
    diagnostic: str, expected: bool
) -> None:
    assert should_skip_cluster_error(diagnostic) is expected
