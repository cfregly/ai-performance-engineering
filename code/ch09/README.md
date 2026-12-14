# Chapter 9 - Arithmetic Intensity & Kernel Fusion

## Summary
Explores how to move workloads along the roofline: raise arithmetic intensity with tiling, fuse memory-bound kernels, and deploy CUTLASS/Triton/inline-PTX paths built for Blackwell tensor cores.

## Problem
Chapter 9 is where roofline reasoning has to cash out in actual kernels. The useful question is not "is this compute-bound or memory-bound?" but "which arithmetic-intensity and fusion changes create a measurable gain once the same harness measures both sides?"

## Baseline Path
- lower-intensity or less-fused kernels
- more time spent moving data than doing useful math
- easier to inspect, but often too far from the hardware roofline

## Optimized Path
- CUTLASS/Triton/custom-kernel paths with better tiling and reuse
- fused or higher-intensity schedules that reduce redundant memory work
- the same benchmark contract as the rest of the repo, so the gains are not script-local illusions

## Measured Delta
The table records historical results from `artifacts/runs/20260303_163946__bench__profile_minimal_targets_20/`. These rows predate the current comparison evidence requirements.

| Target | Baseline | Optimized | Measured delta | What changed |
| --- | ---: | ---: | ---: | --- |
| `cutlass_gemm` | `0.178 ms` | `0.045 ms` | `3.95x` | better GEMM schedule and kernel implementation |
| `memory_bound` | `3.491 ms` | `0.205 ms` | `17.05x` | less wasted memory movement on a bandwidth-limited workload |
| `sdpa_attention` | `0.762 ms` | `0.446 ms` | `1.71x` | attention path with improved compute/memory balance |

The earlier `cublaslt_gemm` expectations remain retired. The revised FP32, FP16, FP8, FP4, and per-channel FP4 cuBLASLt selectors await current B200 comparison evidence with full measured output verification.

The earlier `compute_bound` expectations are retired. Both arms now verify the input vector, weights, and biases. The optimized path poisons the replay destination before timing and checks the complete output. A current comparison requires a fresh B200 run.

The right chapter-level read is not that every CUTLASS or Triton change is dramatic. It is that arithmetic-intensity gains and fusion gains show up very differently depending on whether the workload is math-limited or traffic-limited.

## Profiler Evidence
Use deep-dive runs when you want to see whether the improvement came from better tensor-core utilization, less memory traffic, or simply fewer kernels:

```bash
python -m cli.aisp bench run --targets ch09:cutlass_gemm --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch09:memory_bound --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch09:sdpa_attention --profile deep_dive --single-gpu
```

Those three targets give you a balanced view of the chapter:
- `cutlass_gemm`: math-path scheduling
- `memory_bound`: bandwidth-path improvement
- `sdpa_attention`: mixed compute/memory behavior in a more realistic primitive

## Repro Commands
```bash
python -m ch09.compare
python -m cli.aisp bench list-targets --chapter ch09
python -m cli.aisp bench run --targets ch09 --profile minimal
python -m cli.aisp bench run --targets ch09:cutlass_gemm --profile deep_dive --single-gpu
```

## Online softmax normalization
`online_softmax` isolates the running maximum and normalizer already used in
attention kernels such as [Chapter 18's FlashMLA](../ch18/flashmla_kernel.cu).
[baseline_online_softmax.py](baseline_online_softmax.py) materializes subtract,
exp, and reduction intermediates; [optimized_online_softmax.py](optimized_online_softmax.py)
fuses row normalization in Triton. [online_softmax_common.py](online_softmax_common.py)
contains the CPU recurrence and full-output verification against FP64 PyTorch softmax.

```bash
python -m cli.aisp bench run --targets ch09:online_softmax --profile minimal
python -m pytest tests/test_parallel_primitives.py -q
```

The pair uses 128 × 8193 FP32 values. Tests include masked initial tiles and ragged
widths. CUDA/Triton validation remains required; CPU tests are source correctness
evidence. Source: [online normalizer](https://arxiv.org/abs/1805.02867).

## Learning Goals
- Separate compute-bound vs memory-bound behaviors and adjust kernels accordingly.
- Design micro-tiling schedules that balance register pressure with data reuse.
- Leverage CUTLASS and Triton for rapid iteration while keeping custom CUDA fallbacks.
- Fuse reduction-heavy kernels (e.g., norm + activation) to eliminate redundant memory trips.

## Directory Layout
| Path | Description |
| --- | --- |
| `baseline_compute_bound.py`, `optimized_compute_bound.py`, `baseline_memory_bound.py`, `optimized_memory_bound.py` | Roofline reference pairs. compute_bound is a batch-1 FP16 GEMV chain modeled at about 1 FLOP/byte in both arms, below the ridge point. memory_bound runs 64 FP32 multiply-add passes. Its baseline arm models 0.125 FLOP/byte, and its fused optimized arm models 16 FLOP/byte, which is above the FP32 ridge point on B200 but not on H100. |
| `baseline_micro_tiling_matmul.cu`, `baseline_micro_tiling_matmul.py`, `optimized_micro_tiling_matmul.cu`, `optimized_micro_tiling_matmul.py` | Naive matmul and a 128x128 shared-memory tiled matmul in which each thread accumulates an 8x8 register micro-tile. |
| `baseline_cublaslt_gemm.cu`, `baseline_cublaslt_gemm.py`, `optimized_cublaslt_gemm.cu`, `optimized_cublaslt_gemm.py`, `tcgen05_pipelined.cu` | cuBLASLt-driven matmuls and tcgen05 pipeline kernels showcasing tcgen05 lowering and occupancy tuning. |
| `baseline_cublaslt_gemm_fp4.cu`, `baseline_cublaslt_gemm_fp4.py`, `optimized_cublaslt_gemm_fp4.cu`, `optimized_cublaslt_gemm_fp4.py` | FP4 comparison path: naive block-scaled FP4 baseline vs native cuBLASLt NVFP4 when the driver/toolchain exposes the required heuristic. |
| `baseline_fused_l2norm.cu`, `baseline_fused_l2norm.py`, `optimized_fused_l2norm.cu`, `optimized_fused_l2norm.py`, `fusedL2Norm/` | Fusion examples that merge L2 norm + scaling while staying numerically stable. |
| `baseline_triton.py`, `optimized_triton.py` | Triton counterparts for quick prototyping and verifying compiler-generated PTX on Blackwell. |
| `baseline_tcgen05_tma_pipeline.py`, `optimized_tcgen05_tma_pipeline.py` | Producer/consumer pipelines emphasizing staged TMA loads and inline PTX hooks. |
| `two_stage_pipeline.cu` | Queues the next asynchronous copy before consuming the current tile. Checks every sum for 1, 2, 3, and 8 tiles, including buffer reuse and the final drain. |
| `compare.py`, `requirements.txt`, `expectations_{hardware_key}.json` | Harness hooks plus regression thresholds for every example. |

## Running the Benchmarks
Use the benchmark harness for quick comparisons or drive the Typer CLI when you need repeatable artifact capture.
```bash
python -m ch09.compare
python -m cli.aisp bench list-targets --chapter ch09
python -m cli.aisp bench run --targets ch09 --profile minimal
```
- Override `--profile` or `--iterations` per workload when capturing Nsight traces.
- Benchmark validity profile defaults to strict. Virtualization is warning-only; use `--validity-profile portable` for broader compatibility on hardware-limited environments.
- Expectation baselines live next to each chapter in `expectations_{hardware_key}.json`; refresh with `--update-expectations` after validating new hardware. In portable mode, add `--allow-portable-expectations-update` to write expectation files explicitly.

## Validation Checklist
- On B200, run `make -C ch09 ARCH=sm_100 two_stage_pipeline_sm100 && ./ch09/two_stage_pipeline_sm100`. Two stages use twice the shared memory of a single stage. The check verifies the output. It does not measure overlap or speedup.
- Chapter 9's `profile-nsys`, `profile-ncu`, `profile-hta`, `profile-perf`, and `profile-all` Make targets now process every built example. To limit replay cost, select binaries explicitly, for example `make -C ch09 ARCH=sm_100 TARGETS=two_stage_pipeline_sm100 profile-ncu`. Each binary gets separate output. The sweep continues after failures and returns a nonzero status if any step fails.
- `python -m cli.aisp bench run --targets ch09:compute_bound ch09:memory_bound --profile minimal` reports `roofline.arithmetic_intensity` of about 1 FLOP/byte for both compute_bound arms, 0.125 for baseline_memory_bound and 16 for the fused optimized_memory_bound. Only the fused memory_bound arm crosses its ridge point, and only on B200 (`roofline.is_compute_bound` = 1).
- `python -m cli.aisp bench run --targets ch09:cublaslt_gemm --profile minimal` reruns the repaired pair on the same device. Treat its performance as unpublished until the new result passes the current correctness and timing gates.
- `python -m cli.aisp bench verify --targets ch09:fused_l2norm` checks the complete outputs against the pair's numerical contract.

## Notes
- The FP32 cuBLASLt pair performs 32 GEMMs with the same input matrices per batch and reports device time per matrix. The candidate selects a cuBLASLt algorithm before timing. Both arms retain the complete batch output for verification.
- `inline_ptx_example.cu` demonstrates how to wrap tcgen05 intrinsics safely with architecture guards.
- `requirements.txt` includes the shared source pins for PyTorch 2.14.1 and Triton 3.8.0. Current Linux x86-64 CPython 3.12 installs consume `requirements_torch2141_linux_x86_64.lock`.
- `optimized_cublaslt_gemm_fp4` is intentionally capability-gated: if cuBLASLt cannot provide the native block-scaled NVFP4 heuristic, the benchmark reports a clean skip instead of silently falling back to a different FP4 mode.
- The FP4, FP8, and FP16 cuBLASLt performance references are retired pending matched runs with fixed heuristic selection.

## Related fast.cu experiments

The [fast.cu lab](../labs/fast_cu/README.md) includes every H100 and GB300 example
and adds benchmark pairs for this repository, including B200 adaptations.
Its [optimization guide](../labs/fast_cu/optimization_guide.md) maps the examples
to this chapter and explains which require SM100 or SM103.
