from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from core.scripts.refresh_readmes import (
    ENTRIES,
    REPO_ROOT,
    _format_markdown,
    _render_current_representative_deltas_body,
    main,
)

PRIORITY_EVIDENCE_DOCS = (
    "ch01",
    "ch02",
    "ch03",
    "ch05",
    "ch06",
    "ch07",
    "ch08",
    "ch09",
    "ch04",
    "ch10",
    "ch11",
    "ch12",
    "ch13",
    "ch14",
    "ch15",
    "ch16",
    "ch17",
    "ch18",
    "ch19",
    "ch20",
    "labs/block_scaling",
    "labs/blackwell_gemm_optimizations",
    "labs/blackwell_matmul",
    "labs/async_input_pipeline",
    "labs/custom_vs_cublas",
    "labs/cudnn_sdpa_bench",
    "labs/decode_optimization",
    "labs/flexattention",
    "labs/flashinfer_attention",
    "labs/flashattention_gluon",
    "labs/fullstack_cluster",
    "labs/flashattention4",
    "labs/kv_cache_compression",
    "labs/kv_optimization",
    "labs/moe_cuda",
    "labs/moe_optimization_journey",
    "labs/nanochat_fullstack",
    "labs/nvfp4_dual_gemm",
    "labs/nvfp4_gemm",
    "labs/nvfp4_gemv",
    "labs/nvfp4_group_gemm",
    "labs/occupancy_tuning",
    "labs/parameterized_cuda_graphs",
    "labs/persistent_decode",
    "labs/real_world_models",
    "labs/speculative_decode",
    "labs/training_hotpath",
    "labs/train_distributed",
    "labs/trtllm_phi_3_5_moe",
)

GENERATED_SPECIAL_DOCS = (
    "labs/README.md",
    "labs/moe_decode_blackwell_matrix",
    "labs/nanochat_fullstack/rustbpe",
    "labs/python_concurrency",
    "labs/vllm-deepseek-tuning",
)


def _assert_evidence_sections(markdown: str) -> None:
    assert "## Problem" in markdown
    assert "## Baseline Path" in markdown
    assert "## Optimized Path" in markdown
    assert "## Measured Delta" in markdown or "## Historical Delta" in markdown
    assert "## Profiler Evidence" in markdown or "## Profiler workflow status" in markdown
    assert "## Repro Commands" in markdown
    assert markdown.index("## Problem") < markdown.index("## Learning Goals")


def _output_path(slug: str) -> Path:
    if slug.endswith(".md"):
        return REPO_ROOT / slug
    return REPO_ROOT / slug / "README.md"


def test_root_readme_preserves_evidence_first_sections() -> None:
    markdown = _format_markdown(ENTRIES["README.md"])

    assert "## Tier-1 Canonical Suite" in markdown
    assert "## Historical Representative Deltas" in markdown
    assert "## Profiler Evidence" in markdown
    assert "## Optimization Opportunity Radar" in markdown
    assert "## Lab Navigation" in markdown
    assert "`docs/autoresearch_campaigns.md`" in markdown
    assert "`labs/parameterized_cuda_graphs`" in markdown
    assert markdown.index("## Tier-1 Canonical Suite") < markdown.index("## Learning Goals")


def test_generated_readmes_mark_older_results_and_remove_retired_rows() -> None:
    for slug in ("ch09", "ch13", "ch14", "labs/blackwell_gemm_optimizations"):
        markdown = _format_markdown(ENTRIES[slug])
        assert "historical" in markdown.split("## Measured Delta", 1)[1].split("\n\n", 1)[0].lower()
    for slug in ("ch12", "ch19", "labs/kv_optimization"):
        markdown = _format_markdown(ENTRIES[slug])
        first_result = markdown.split("## Measured Delta", 1)[1].split("\n\n", 1)[0]
        assert "retired" in first_result
        assert "| Target |" not in first_result

    ch19 = _format_markdown(ENTRIES["ch19"])
    assert "`memory_double_buffering`, `vectorization_memory`, and `fp4_hardware_kernel` expectations are retired" in ch19
    assert "| `memory_double_buffering` | `5.536 ms`" not in ch19

    block_scaling = _format_markdown(ENTRIES["labs/block_scaling"])
    assert "The `block_scaling` harness expectation is retired" in block_scaling
    assert "`1.76x faster`" not in block_scaling
    assert "Historical Standalone Microbenchmark" in block_scaling

    flashattention = _format_markdown(ENTRIES["labs/flashattention4"])
    assert "Historical Forward and Provider Results" in flashattention
    assert "14.45x" not in flashattention
    assert "1.173108x" in flashattention


def test_ch10_and_priority_labs_render_custom_evidence_sections() -> None:
    ch01_markdown = _format_markdown(ENTRIES["ch01"])
    ch02_markdown = _format_markdown(ENTRIES["ch02"])
    ch03_markdown = _format_markdown(ENTRIES["ch03"])
    ch05_markdown = _format_markdown(ENTRIES["ch05"])
    ch06_markdown = _format_markdown(ENTRIES["ch06"])
    ch04_markdown = _format_markdown(ENTRIES["ch04"])
    ch07_markdown = _format_markdown(ENTRIES["ch07"])
    ch08_markdown = _format_markdown(ENTRIES["ch08"])
    ch09_markdown = _format_markdown(ENTRIES["ch09"])
    ch10_markdown = _format_markdown(ENTRIES["ch10"])
    ch11_markdown = _format_markdown(ENTRIES["ch11"])
    ch12_markdown = _format_markdown(ENTRIES["ch12"])
    ch13_markdown = _format_markdown(ENTRIES["ch13"])
    ch14_markdown = _format_markdown(ENTRIES["ch14"])
    ch15_markdown = _format_markdown(ENTRIES["ch15"])
    ch16_markdown = _format_markdown(ENTRIES["ch16"])
    ch17_markdown = _format_markdown(ENTRIES["ch17"])
    ch18_markdown = _format_markdown(ENTRIES["ch18"])
    ch19_markdown = _format_markdown(ENTRIES["ch19"])
    ch20_markdown = _format_markdown(ENTRIES["ch20"])
    blackwell_grouped_gemm_markdown = _format_markdown(ENTRIES["labs/blackwell_gemm_optimizations"])
    blackwell_matmul_markdown = _format_markdown(ENTRIES["labs/blackwell_matmul"])
    async_input_pipeline_markdown = _format_markdown(ENTRIES["labs/async_input_pipeline"])
    block_scaling_markdown = _format_markdown(ENTRIES["labs/block_scaling"])
    custom_vs_cublas_markdown = _format_markdown(ENTRIES["labs/custom_vs_cublas"])
    cudnn_sdpa_markdown = _format_markdown(ENTRIES["labs/cudnn_sdpa_bench"])
    decode_optimization_markdown = _format_markdown(ENTRIES["labs/decode_optimization"])
    flexattention_markdown = _format_markdown(ENTRIES["labs/flexattention"])
    flashinfer_attention_markdown = _format_markdown(ENTRIES["labs/flashinfer_attention"])
    flashattention_gluon_markdown = _format_markdown(ENTRIES["labs/flashattention_gluon"])
    fullstack_cluster_markdown = _format_markdown(ENTRIES["labs/fullstack_cluster"])
    kv_cache_compression_markdown = _format_markdown(ENTRIES["labs/kv_cache_compression"])
    kv_markdown = _format_markdown(ENTRIES["labs/kv_optimization"])
    moe_cuda_markdown = _format_markdown(ENTRIES["labs/moe_cuda"])
    moe_journey_markdown = _format_markdown(ENTRIES["labs/moe_optimization_journey"])
    nanochat_fullstack_markdown = _format_markdown(ENTRIES["labs/nanochat_fullstack"])
    nvfp4_dual_gemm_markdown = _format_markdown(ENTRIES["labs/nvfp4_dual_gemm"])
    nvfp4_gemm_markdown = _format_markdown(ENTRIES["labs/nvfp4_gemm"])
    nvfp4_gemv_markdown = _format_markdown(ENTRIES["labs/nvfp4_gemv"])
    nvfp4_group_gemm_markdown = _format_markdown(ENTRIES["labs/nvfp4_group_gemm"])
    occupancy_tuning_markdown = _format_markdown(ENTRIES["labs/occupancy_tuning"])
    parameterized_cuda_graphs_markdown = _format_markdown(ENTRIES["labs/parameterized_cuda_graphs"])
    models_markdown = _format_markdown(ENTRIES["labs/real_world_models"])
    speculative_decode_markdown = _format_markdown(ENTRIES["labs/speculative_decode"])
    training_hotpath_markdown = _format_markdown(ENTRIES["labs/training_hotpath"])
    train_distributed_markdown = _format_markdown(ENTRIES["labs/train_distributed"])
    trtllm_phi_markdown = _format_markdown(ENTRIES["labs/trtllm_phi_3_5_moe"])

    for markdown in (
        ch01_markdown,
        ch02_markdown,
        ch03_markdown,
        ch04_markdown,
        ch05_markdown,
        ch06_markdown,
        ch07_markdown,
        ch08_markdown,
        ch09_markdown,
        ch10_markdown,
        ch11_markdown,
        ch12_markdown,
        ch13_markdown,
        ch14_markdown,
        ch15_markdown,
        ch16_markdown,
        ch17_markdown,
        ch18_markdown,
        ch19_markdown,
        ch20_markdown,
    ):
        _assert_evidence_sections(markdown)

    assert "## Running the Lab" in block_scaling_markdown
    assert "## Recommended Knobs" in block_scaling_markdown
    assert "## Harness vs Microbenchmark" in block_scaling_markdown

    for markdown in (
        async_input_pipeline_markdown,
        blackwell_grouped_gemm_markdown,
        blackwell_matmul_markdown,
        custom_vs_cublas_markdown,
        flexattention_markdown,
        flashinfer_attention_markdown,
        flashattention_gluon_markdown,
        fullstack_cluster_markdown,
        kv_markdown,
        cudnn_sdpa_markdown,
        decode_optimization_markdown,
        moe_cuda_markdown,
        moe_journey_markdown,
        nanochat_fullstack_markdown,
        nvfp4_dual_gemm_markdown,
        nvfp4_gemm_markdown,
        nvfp4_gemv_markdown,
        nvfp4_group_gemm_markdown,
        occupancy_tuning_markdown,
        parameterized_cuda_graphs_markdown,
        models_markdown,
        speculative_decode_markdown,
        training_hotpath_markdown,
        train_distributed_markdown,
        trtllm_phi_markdown,
    ):
        _assert_evidence_sections(markdown)

    assert "## Projection pair storage and workload" in kv_cache_compression_markdown
    assert "## KIVI storage pair" in kv_cache_compression_markdown
    assert "## Accuracy gate and measured B200 scope" in kv_cache_compression_markdown
    assert "Both projection paths store K and V as BF16; neither compresses the cache" in kv_cache_compression_markdown
    assert "AISP_KV_CACHE_ACCURACY_POLICY" in kv_cache_compression_markdown
    assert "2^-4" in kv_cache_compression_markdown
    assert "2^-2" in kv_cache_compression_markdown
    assert "ACCURACY_REQUIREMENTS.md" in kv_cache_compression_markdown


def test_all_generator_readmes_match_generated_content() -> None:
    for slug in ENTRIES:
        expected = _format_markdown(ENTRIES[slug]).rstrip() + "\n"
        actual = _output_path(slug).read_text(encoding="utf-8")
        assert actual == expected, f"{slug} is out of sync with core/scripts/refresh_readmes.py"


def test_superseded_results_are_not_published_in_generated_readmes() -> None:
    retired_rows = {
        "ch01": ("| `performance` | `68.836 ms` | `14.286 ms` | `4.82x` |",),
        "ch05": ("| `storage_cpu` | `111.652 ms` | `53.898 ms` | `2.07x` |",),
        "ch06": ("| `attention_ilp` | `140.603 ms` | `0.529 ms` | `265.82x` |",),
        "ch10": ("| `cluster_group_single_cta` | `2.203 ms` | `0.031 ms` | `71.42x` |",),
        "ch12": ("| `cuda_graphs` | `529.532 ms` | `125.874 ms` | `4.21x` |",),
        "ch13": ("| `autograd_standard` | `1.644 ms` | `0.204 ms` | `8.04x` |",),
        "ch14": (
            "| `regional_triton` | `1.944 ms` | `0.863 ms` | `2.25x` |",
            "| `model_compile_reduced_precision` | `29.873 ms` | `7.978 ms` | `3.74x` |",
        ),
        "ch19": ("| `mxfp8_moe` | `16.037 ms` | `2.080 ms` | `7.71x` |",),
        "ch17": ("| `routing_static` | `5.680 ms` | `0.804 ms` | `7.07x` |",),
        "ch16": ("| `runtime_scheduler` | `112.762 ms` | `63.425 ms` | `1.78x` |",),
        "ch18": ("| `tensor_cores` | `3.805 ms` | `0.243 ms` | `15.65x` |",),
        "ch20": ("| `bf16_mlp` | `0.616 ms` | `0.234 ms` | `2.63x` |",),
        "labs/moe_cuda": (
            "| `kv_transfer` | `1.224 ms` | `1.085 ms` | `1.13x` |",
            "| `kv_transfer_graphs` | `1.224 ms` | `0.315 ms` | `3.88x` |",
        ),
        "labs/moe_optimization_journey": ("| `moe` | `41.938 ms` | `1.217 ms` | `34.47x` |",),
        "labs/parameterized_cuda_graphs": ("9.74x",),
    }
    for slug, rows in retired_rows.items():
        markdown = _format_markdown(ENTRIES[slug])
        assert all(row not in markdown for row in rows)
        assert "retired" in markdown

    status_notes = {
        "ch01": "on hold until a full-training accuracy policy supports the precision change",
        "ch02": "The earlier `memory_transfer_multigpu_cuda` expectation is retired",
        "ch03": "the earlier `rack_prep` expectation is retired",
        "ch04": "the earlier multi-GPU `nvlink_multigpu` and `bandwidth_benchmark_suite_multigpu` expectations are retired",
        "ch09": "The earlier `cublaslt_gemm` expectations remain retired",
        "ch11": "the earlier native `warp_specialized_multistream` and `warp_specialized_two_pipelines_driver` expectations are retired",
        "ch16": "The earlier `regional_compilation` expectations are retired",
        "ch17": "The earlier `memory` expectations are retired",
        "ch18": "the earlier `vllm_decode_graphs` expectations are retired",
        "ch19": "The earlier `kv_prefetch_overlap_cuda` expectations are retired",
        "ch20": "The provisional absolute tolerance is `0.002` with zero relative tolerance",
        "labs/moe_optimization_journey": "The earlier `moe` and shared-level variant results are retired",
        "labs/parameterized_cuda_graphs": "requires every configured slot to execute during timing",
    }
    for slug, status_note in status_notes.items():
        assert status_note in _format_markdown(ENTRIES[slug])

    assert "The earlier `compute_bound` expectations are retired" in _format_markdown(ENTRIES["ch09"])
    moe_journey = _format_markdown(ENTRIES["labs/moe_optimization_journey"])
    assert "| `moe_pad_quant` | `4.681 ms` | `1.790 ms` | `2.62x` |" in moe_journey


def test_changed_workload_expectations_are_retired_across_hardware_profiles() -> None:
    retired_keys = {
        "ch01": {"performance", "performance_fp16", "performance_fusion"},
        "ch02": {"memory_transfer_multigpu_cuda"},
        "ch03": {"rack_prep"},
        "ch04": {
            "bandwidth_benchmark_suite_multigpu", "disaggregated", "nvlink_multigpu",
            "symmetric_memory_perf_multigpu",
        },
        "ch09": {
            "cublaslt_gemm_cuda", "cublaslt_gemm_fp4_cuda",
            "cublaslt_gemm_fp8_cuda", "cublaslt_gemm_fp16_cuda", "cublas_gemm_fp4_perchannel_cuda",
            "compute_bound",
        },
        "ch11": {
            "warp_specialized_multistream_cuda",
            "warp_specialized_two_pipelines_driver_cuda",
        },
        "ch12": {
            "cuda_graphs_router", "kernel_launches", "kernel_fusion", "work_queue",
            "dynamic_parallelism_device_cuda", "uneven_partition_cuda", "uneven_static_cuda",
        },
        "ch13": {
            "training_speed", "quantization", "fp4_perchannel", "fp8_perchannel",
            "torchao_quantization", "precisionmixed", "memory_profiling", "autograd_standard",
        },
        "ch14": {"sliding_window", "model_compile_reduced_precision"},
        "ch15": {"single_gpu_kv_handoff"},
        "ch16": {"runtime_scheduler", "regional_compilation"},
        "ch17": {"routing_static", "dynamic_routing", "memory"},
        "ch18": {"tensor_cores", "vllm_decode_graphs"},
        "ch19": {
            "kv_prefetch_overlap_cuda", "mxfp8_moe", "fp4_weight_quantization", "fp4_hardware_kernel_cuda",
            "dynamic_quantized_cache", "dynamic_quantized_cache_coalesced", "memory_double_buffering",
            "vectorization_memory",
        },
        "ch20": {"bf16_mlp"},
        "labs/block_scaling": {"block_scaling"},
        "labs/flashattention4": {"best_available_attention", "best_available_attention_dense", "flashattention4", "flashattention4_alibi"},
        "labs/kv_optimization": {"kv_standard"},
        "labs/moe_cuda": {"kv_transfer", "kv_transfer_graphs"},
        "labs/moe_optimization_journey": {
            "moe", "moe_batched", "moe_bmm_fusion", "moe_compiled", "moe_cuda_graphs", "moe_expert_parallel",
            "moe_fp8", "moe_fused", "moe_grouped", "moe_memefficient", "moe_parallel", "moe_permuted",
            "moe_sorted", "moe_streams", "moe_triton",
        },
    }
    for chapter, keys in retired_keys.items():
        expectation_paths = sorted((REPO_ROOT / chapter).glob("expectations_*.json"))
        assert expectation_paths, chapter
        for path in expectation_paths:
            examples = json.loads(path.read_text(encoding="utf-8"))["examples"]
            stale = keys.intersection(examples)
            assert not stale, f"{path.relative_to(REPO_ROOT)} retains {sorted(stale)}"

    moe_journey = REPO_ROOT / "labs/moe_optimization_journey"
    for hardware in ("b200", "4x_gb200"):
        path = moe_journey / f"expectations_{hardware}.json"
        examples = json.loads(path.read_text(encoding="utf-8"))["examples"]
        assert examples["moe_pad_quant"]["metadata"]["best_optimization_file"] == "optimized_moe_pad_quant.py"


def test_concept_and_recompilation_guidance_survives_regeneration() -> None:
    expected = {
        "ch09": "## Online softmax normalization",
        "ch14": "[recompilation guide](recompilation.md)",
        "ch16": "## Token-fair scheduling and serving traces",
        "labs/decode_optimization": "## Grammar-derived candidate masks",
        "labs/kv_cache_compression": "## KIVI storage pair",
        "labs/README.md": "`labs/nvfp4_quantization/`",
    }
    for slug, required_content in expected.items():
        assert required_content in _format_markdown(ENTRIES[slug]), slug


def test_diagnostic_guidance_survives_regeneration() -> None:
    expected = {
        "README.md": "[diagnostic tools](docs/diagnostic_tools.md)",
        "labs/README.md": "[serving comparison lab](serving_comparison/README.md)",
        "ch03": "[network diagnosis tool and guide](network_diagnosis.md)",
        "ch04": "[collective diagnosis tool](collective_diagnosis.md)",
        "ch15": "[serving comparison tool](../labs/serving_comparison/README.md)",
        "ch17": "[serving comparison tool](../labs/serving_comparison/README.md)",
    }
    for slug, required_content in expected.items():
        assert required_content in _format_markdown(ENTRIES[slug]), slug


def test_generator_owned_readme_does_not_read_ignored_history_at_import(tmp_path: Path) -> None:
    generator_path = tmp_path / "core" / "scripts" / "refresh_readmes.py"
    generator_path.parent.mkdir(parents=True)
    generator_path.write_bytes((REPO_ROOT / "core" / "scripts" / "refresh_readmes.py").read_bytes())
    index_path = tmp_path / "artifacts" / "history" / "tier1" / "index.json"
    index_path.parent.mkdir(parents=True)
    index_path.write_text("{not-json", encoding="utf-8")

    module_name = "temp_refresh_readmes_with_ignored_history"
    spec = importlib.util.spec_from_file_location(module_name, generator_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)

    markdown = module._format_markdown(module.ENTRIES["README.md"])
    assert "latest tier-1 history artifacts were unavailable or malformed" not in markdown
    assert str(index_path) not in markdown


def test_playbook_and_matrix_lab_docs_render_honest_nonpair_sections() -> None:
    labs_index_markdown = _format_markdown(ENTRIES["labs/README.md"])
    moe_decode_blackwell_matrix_markdown = _format_markdown(ENTRIES["labs/moe_decode_blackwell_matrix"])
    rustbpe_markdown = _format_markdown(ENTRIES["labs/nanochat_fullstack/rustbpe"])
    python_concurrency_markdown = _format_markdown(ENTRIES["labs/python_concurrency"])
    vllm_tuning_markdown = _format_markdown(ENTRIES["labs/vllm-deepseek-tuning"])

    assert "## Lab Index" in labs_index_markdown
    assert "Benchmark-pair labs" in labs_index_markdown
    assert "honest workflow/component docs" in labs_index_markdown
    assert "matrix/playbook labs" in labs_index_markdown
    assert "`labs/parameterized_cuda_graphs/`" in labs_index_markdown
    assert "`labs/moe_decode_blackwell_matrix/`" in labs_index_markdown

    assert "## Why This Exists" in moe_decode_blackwell_matrix_markdown
    assert "## Why This Is Not A Benchmark Pair" in moe_decode_blackwell_matrix_markdown
    assert "## Playbooks" in moe_decode_blackwell_matrix_markdown
    assert "## Artifact Layout" in moe_decode_blackwell_matrix_markdown
    assert "## Profiler-Backed Comparison" in moe_decode_blackwell_matrix_markdown
    assert "shared-doc Blackwell MoE decode entry" in moe_decode_blackwell_matrix_markdown

    assert "## What This Component Is" in rustbpe_markdown
    assert "## Why This Is Not A Benchmark Pair" in rustbpe_markdown
    assert "## How It Fits Into NanoChat" in rustbpe_markdown
    assert "Rust Edition 2021" in rustbpe_markdown

    assert "## What This Lab Is" in python_concurrency_markdown
    assert "## What A Proper Benchmark Pair Would Look Like" in python_concurrency_markdown
    assert "script-first, not harness-first" in python_concurrency_markdown

    assert "## Current Artifact State" in vllm_tuning_markdown
    assert "## What Proper Benchmark Pairs Would Look Like" in vllm_tuning_markdown
    assert "not currently a clean benchmark-pair lab" in vllm_tuning_markdown


def test_current_representative_deltas_prefer_tier1_history_when_available(tmp_path: Path) -> None:
    history_root = tmp_path / "artifacts" / "history" / "tier1" / "20260308_070000_manual"
    history_root.mkdir(parents=True)
    summary_path = history_root / "summary.json"
    summary_payload = {
        "run_id": "20260308_070000_manual",
        "summary": {
            "avg_speedup": 5.0,
            "median_speedup": 5.0,
            "geomean_speedup": 4.0,
            "representative_speedup": 4.0,
        },
        "targets": [
            {
                "target": "labs/block_scaling:block_scaling",
                "status": "succeeded",
                "baseline_time_ms": 0.2,
                "best_speedup": 2.0,
            },
            {
                "target": "ch04:gradient_fusion",
                "status": "succeeded",
                "baseline_time_ms": 4.0,
                "best_speedup": 8.0,
            },
        ],
    }
    summary_path.write_text(json.dumps(summary_payload), encoding="utf-8")
    index_path = tmp_path / "artifacts" / "history" / "tier1" / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "suite_name": "tier1",
                "runs": [
                    {
                        "run_id": "20260308_070000_manual",
                        "summary_path": str(summary_path),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    body = _render_current_representative_deltas_body(tmp_path)

    assert "stored historical tier-1 artifact" in body
    assert "Stored suite speedup (not requalified)" in body
    assert "`labs/block_scaling:block_scaling`" in body
    assert "`0.200 ms`" in body
    assert "`0.100 ms`" in body
    assert "artifacts/history/tier1/20260308_070000_manual/summary.json" in body


def test_current_representative_deltas_surface_tier1_history_warnings_when_falling_back(tmp_path: Path) -> None:
    index_path = tmp_path / "artifacts" / "history" / "tier1" / "index.json"
    index_path.parent.mkdir(parents=True)
    index_path.write_text("{not-json", encoding="utf-8")

    body = _render_current_representative_deltas_body(tmp_path)

    assert "fall back to stored representative rows" in body
    assert "Warnings:" in body
    assert str(index_path) in body


def test_current_representative_deltas_surface_summary_shape_warnings_when_falling_back(tmp_path: Path) -> None:
    history_root = tmp_path / "artifacts" / "history" / "tier1" / "20260308_070000_manual"
    history_root.mkdir(parents=True)
    summary_path = history_root / "summary.json"
    summary_path.write_text(json.dumps({"targets": {}}), encoding="utf-8")
    index_path = tmp_path / "artifacts" / "history" / "tier1" / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "suite_name": "tier1",
                "runs": [
                    {
                        "run_id": "20260308_070000_manual",
                        "summary_path": str(summary_path),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    body = _render_current_representative_deltas_body(tmp_path)

    assert "fall back to stored representative rows" in body
    assert "Expected targets list in tier-1 summary artifact" in body
    assert str(summary_path) in body


def test_refresh_readmes_requires_explicit_write_scope(capsys) -> None:
    try:
        main(["--write"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("main(['--write']) should reject implicit full-repo writes")

    captured = capsys.readouterr()
    assert "Refusing to write without an explicit scope" in captured.err


def test_refresh_readmes_help_mode_is_read_only(capsys) -> None:
    rc = main([])

    captured = capsys.readouterr()
    assert rc == 0
    assert "usage:" in captured.out.lower()
    assert "Wrote " not in captured.out


def test_refresh_readmes_write_target_only_updates_selected_readme(tmp_path: Path, capsys) -> None:
    rc = main(["--write", "--target", "ch03", "--repo-root", str(tmp_path)])

    captured = capsys.readouterr()
    assert rc == 0
    assert "Wrote ch03/README.md" in captured.out
    assert (tmp_path / "ch03" / "README.md").exists()
    assert not (tmp_path / "ch10" / "README.md").exists()


def test_refresh_readmes_check_reports_selected_mismatch(tmp_path: Path, capsys) -> None:
    readme_path = tmp_path / "ch03" / "README.md"
    readme_path.parent.mkdir(parents=True)
    readme_path.write_text("stale\n", encoding="utf-8")

    rc = main(["--check", "--target", "ch03", "--repo-root", str(tmp_path)])

    captured = capsys.readouterr()
    assert rc == 1
    assert "README targets out of sync:" in captured.out
    assert "out_of_sync: ch03/README.md" in captured.out
