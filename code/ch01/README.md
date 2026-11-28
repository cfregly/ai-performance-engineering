# Chapter 1 - Performance Fundamentals

## Summary
Establishes the baseline benchmarking discipline with a simple training-loop goodput benchmark and a small CUDA GEMM case study. The goal is to ground later optimizations in repeatable measurement, equivalent workloads, and verifiable outputs. The repo chapter intentionally blends the book's introductory methodology material with an early hands-on kernel case study so the harness contract is concrete from the start.

## Problem
Chapter 1 sets the measurement contract for the rest of the repo. The useful question here is not "can I make something faster?" but "can I show a repeatable before/after delta without changing the workload or hiding correctness problems?"

## Baseline Path
- eager FP32 or minimally optimized Python training loops
- one-launch-per-work-item CUDA examples
- benchmark setups that make launch overhead and framework overhead visible

## Optimized Path
- fused microbatch execution for the matched FP32 training comparison
- a separate precision-only training target
- batched or strided CUDA launches to amortize dispatch cost
- memory-reduction variants where the main win is footprint, not raw speed

## Measured Delta
The table records historical results from `artifacts/runs/20260303_163946__bench__profile_minimal_targets_20/`. These rows predate the current comparison evidence requirements.

| Target | Baseline | Optimized | Measured delta | What changed |
| --- | ---: | ---: | ---: | --- |
| `gemm` | `0.364 ms` | `0.012 ms` | `29.51x` | strided batched GEMM removes launch overhead |
| `nvfp4_mlp` | `1.130 ms` | `1.167 ms` | `0.97x` | near-flat latency, but `37.9%` lower memory use |

The earlier `performance` and `performance_fusion` results are retired. The full-training check now covers every microbatch and target, initial and final parameters, and completed optimizer updates. The matched FP32 fusion pair needs a fresh B200 measurement.

This chapter intentionally includes both pure speedup examples and one memory-oriented tradeoff so later chapters do not overfit on "speedup only" thinking.

## Training-Loop Variants
The Chapter 1 training loop is intentionally split into three related targets:

| Target | Isolated change | Intended lesson |
| --- | --- | --- |
| `performance` | FP16 math and fused microbatches against FP32 | on hold until a full-training accuracy policy supports the precision change |
| `performance_fp16` | FP16 math only | what tensor-core-friendly precision buys you without changing batching; uses a more compute-heavy local shape so precision is visible |
| `performance_fusion` | fused microbatches in FP32 | isolate launch amortization with FP32 on both sides |

## Profiler Evidence
Use deep-dive harness runs when you want proof of where the win comes from instead of only a runtime delta:

```bash
python -m cli.aisp bench run --targets ch01:gemm --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch01:performance_fusion --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch01:nvfp4_mlp --profile deep_dive --single-gpu
```

The expected profiler story is straightforward:
- `gemm`: fewer launches and lower dispatch overhead
- `performance_fp16`: faster GEMMs from FP16 tensor-core math with the same microbatch structure, using a benchmark-local compute-heavy shape so the precision delta is not drowned out by Python overhead
- `performance_fusion`: fewer forward/backward launches at unchanged FP32 math
- `nvfp4_mlp`: reduced memory footprint rather than a large wall-clock win

## Repro Commands
```bash
python -m ch01.compare
python -m cli.aisp bench list-targets --chapter ch01
python -m cli.aisp bench run --targets ch01 --profile minimal
python -m cli.aisp bench run --targets ch01:gemm --profile deep_dive --single-gpu
```

## Learning Goals
- Profile a minimal PyTorch training loop with the shared harness and reason about throughput vs latency.
- Separate precision wins from batching wins instead of treating all training-loop speedups as one bundle.
- Compare hand-written GEMM kernels in batched vs. strided forms to understand arithmetic intensity.

## Directory Layout
| Path | Description |
| --- | --- |
| `baseline_performance.py`, `optimized_performance.py`, `baseline_performance_fp16.py`, `optimized_performance_fp16.py`, `optimized_performance_fusion.py` | Training-loop variants covering the baseline, the combined FP16+fusion path, the FP16-only pair with a benchmark-local compute-heavy shape, and the fusion-only path. |
| `baseline_gemm.cu`, `optimized_gemm_batched.cu`, `optimized_gemm_strided.cu` | CUDA GEMM variants (single, batched, strided) used to illustrate launch amortization and memory coalescing. |
| `compare.py`, `workload_config.py`, `arch_config.py`, `expectations_{hardware_key}.json` | Harness entrypoint, workload shapes, architecture overrides, and stored expectation thresholds. |

## Running the Benchmarks
Use the benchmark harness for quick comparisons or drive the Typer CLI when you need repeatable artifact capture.
```bash
python -m ch01.compare
python -m cli.aisp bench list-targets --chapter ch01
python -m cli.aisp bench run --targets ch01 --profile minimal
```
- Override `--profile` or `--iterations` per workload when capturing Nsight traces.
- Benchmark validity profile defaults to strict. Virtualization is warning-only; use `--validity-profile portable` for broader compatibility on hardware-limited environments.
- Expectation baselines live next to each chapter in `expectations_{hardware_key}.json`; refresh with `--update-expectations` after validating new hardware. In portable mode, add `--allow-portable-expectations-update` to write expectation files explicitly.

## Validation Checklist
- Run `python -m cli.aisp bench run --targets ch01:performance_fusion --profile deep_dive --single-gpu` to check the matched FP32 training pair on hardware.
- Running `make && ./baseline_gemm_sm100` vs `./optimized_gemm_batched_sm100` shows a substantial drop in launch count and total runtime.

## Notes
- `requirements.txt` pins lightweight extras (Typer, tabulate) used by helper scripts.
- `Makefile` builds the CUDA GEMM binaries with SM-specific suffixes for quick diffing.
