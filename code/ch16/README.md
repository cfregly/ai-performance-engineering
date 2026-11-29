# Chapter 16 - Production Inference Optimization

## Summary
Focuses on real-world inference services: paged attention, Flash SDP, FP8 serving, telemetry hooks, schedulers, and Blackwell-friendly load-test harnesses.

For compiled serving, use the [Chapter 14 recompilation guide](../ch14/recompilation.md)
to define warmup coverage and guard-miss policy before measuring service tail latency.

## Problem
Chapter 16 is where "serving optimization" stops being a collection of tricks and becomes a latency budget. The chapter is most useful when it proves which serving-path changes actually improve steady-state latency, scheduling efficiency, or memory behavior under the shared harness.

## Baseline Path
- straightforward serving loops with conservative attention and scheduling choices
- little or no graph capture, cache-aware staging, or backend specialization
- easier to debug, but usually too expensive for production latency targets

## Optimized Path
- Flash SDP, block-sparse attention, and scheduler-aware execution where they help
- selective graph/compilation techniques for steady-state serving paths
- the same benchmark harness contract as the rest of the repo, so the gains are comparable and reproducible

## Measured Delta
The table records historical results from `artifacts/runs/20260303_163946__bench__profile_minimal_targets_20/`. These rows predate the current comparison evidence requirements.

| Target | Baseline | Optimized | Measured delta | What changed |
| --- | ---: | ---: | ---: | --- |
| `flash_sdp` | `0.322 ms` | `0.198 ms` | `1.63x` | Flash SDP path |
| `flashinfer_block_sparse` | `0.941 ms` | `0.239 ms` | `3.94x` | block-sparse attention path |

The earlier `runtime_scheduler` timing is retired. Remeasure both schedules with the actual GEMM, CPU-preparation, and transfer inputs verified.

The earlier `regional_compilation` expectations are retired. Its baseline runs the BF16 transformer eagerly. The optimized arm compiles repeated layer regions with Inductor, warms the fixed input shape, and captures the compiled forward in a CUDA graph. The timed result measures steady-state replay. Cold compilation and graph capture are reported separately.

Both the regional and `piece_graphs` comparisons verify the weights and the full measured output. Graph paths poison their replay buffers before timing to catch stale outputs. Both comparisons need fresh B200 measurements.

The standalone GPT tool compares eager and compiled execution of the same
partitioned model. Its `--tensor-parallel-gpus` flag assigns whole layers to
devices. The JSON records the requested and resolved attention and FP8 paths.
The native `weight-only` mode stores E4M3 weights and quantizes activations for
each GEMM. The GEMM returns BF16 before conversion to the model dtype.

Run the precision-scoped energy sweep with its required calibration receipt:

```bash
python -m scripts.precision_power_sweep --device cuda:0 --energy-counter-calibration <receipt.json>
```

The command records measurements on the workload GPU. Model creation, warmup,
compilation, control timing,
numerical validation, and cleanup stay outside the energy window. Compiled runs pair
compiled tokens with compiled energy. With `--skip-compile`, the script measures the
eager window. If NVML cumulative energy is unavailable or invalid, the results retain
throughput and withhold tokens per joule and cost. Create the receipt with
`python -m ch03.capture_energy_counter_calibration` under the same UUID, driver,
workload and device settings. The loader keeps legacy receipts readable but labels their
condition evidence unavailable. New receipts must match the exact measurement driver and
configured and enforced limits at both measured boundaries or energy is withheld. The
sweep checks eager and compiled outputs within each
mode. Cross-precision accuracy is not evaluated because the sweep does not retain a
common reference. Tokens per joule is labeled within-mode-only rather than an
accuracy-qualified cross-precision ranking. Structured results call the diagnostic
field `sampled_max_power_watts` so it cannot be confused with attributed average power.

## Profiler Evidence
Use deep-dive runs when you want Nsight-backed evidence for backend selection and scheduling behavior:

```bash
python -m cli.aisp bench run --targets ch16:flash_sdp --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch16:flashinfer_block_sparse --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch16:runtime_scheduler --profile deep_dive --single-gpu
```

Those targets answer different questions:
- `flash_sdp`: better attention backend choice
- `flashinfer_block_sparse`: structured sparsity payoff
- `runtime_scheduler`: queueing and scheduling overhead reduction

This chapter now also includes a first-class post-training quantization target family:
- `awq_gptq_smoothquant`: reference dense serving path versus explicit AWQ, GPTQ, and SmoothQuant benchmark variants

## Repro Commands
```bash
python -m ch16.compare
python -m cli.aisp bench list-targets --chapter ch16
python -m cli.aisp bench run --targets ch16 --profile minimal
python -m cli.aisp bench run --targets ch16:flash_sdp --profile deep_dive --single-gpu
```

## Token-fair scheduling and serving traces
[fair_scheduler.py](fair_scheduler.py) adds Virtual Token Counter admission to
the scheduling material: counter lift on client re-entry, input-token charges,
and charges for output tokens actually produced. `peek()` allows memory admission
before queue mutation; the caller supplies decode feedback and completion.
`fair_scheduler` compares linear and heap selection over identical complete
admission sequences. It measures CPU policy work, without claiming LLM execution.

```bash
python -m cli.aisp bench run --targets ch16:fair_scheduler --profile minimal
python -m pytest tests/test_serving_policies.py tests/test_serving_trace.py -q
python -m cli.aisp tools serving-trace -- --trace requests.jsonl --ttft-ms 250 --tpot-ms 50 --output metrics.json
```

The CPU policy is usable without CUDA; the main benchmark CLI still skips chapters
without CUDA, and strict timing validity requires Linux. Existing runtime scheduler
and vLLM monitoring measurements keep their own event/Prometheus definitions.
[Serving trace analysis](../core/analysis/serving_trace.md) computes request SLOs from
observed timestamps and preserves failure details and partial outputs.
Source: [Virtual Token Counter](https://arxiv.org/abs/2401.00588).

## Learning Goals
- Profile large decoder workloads to spot hotspots before deploying models.
- Adopt paged attention, Flash SDP, and piecewise compilation to hit latency targets.
- Integrate FP8 quantization, symmetric memory, and cache monitoring in serving loops.
- Simulate production loads (multi-node, MoE) while validating accuracy via perplexity checks.

## Directory Layout
| Path | Description |
| --- | --- |
| `inference_optimizations_blackwell.py`, `inference_profiling.py`, `inference_server_load_test.py`, `inference_serving_multigpu.py` | Top-level orchestration scripts for profiling and load testing multi-GPU inference deployments. |
| `baseline_flash_sdp.py`, `optimized_flash_sdp.py`, `baseline_dense_attention_flash.py`, `optimized_dense_attention_flash.py`, `optimized_dense_attention_flash_blackwell_variant.py` | Attention kernels that compare naive implementations versus Flash backends, including an explicit non-canonical hardware variant for the Blackwell-tagged dense-attention path. |
| `baseline_piece_graphs.py`, `optimized_piece_graphs.py`, `baseline_regional_compilation.py`, `optimized_regional_compilation.py` | Piecewise graph capture and regional Inductor compilation. The regional pair reports compile and warmup time, graph capture time, and steady-state replay separately. |
| `baseline_awq_gptq_smoothquant.py`, `optimized_awq_gptq_smoothquant_awq.py`, `optimized_awq_gptq_smoothquant_gptq.py`, `optimized_awq_gptq_smoothquant_smoothquant.py`, `awq_gptq_smoothquant_benchmarks.py` | First-class post-training quantization benchmark family comparing a dense reference MLP against explicit AWQ, GPTQ, and SmoothQuant serving-style transforms. |
| `fp8_transformer_engine.py`, `test_fp8_quantization_real.py` | Transformer Engine utilities and a standalone FP32, FP16, and native FP8 linear comparison. The three arms share model weights, token IDs, and the math attention backend. Full measured logits must pass before the script reports timing. |
| `symmetric_memory_inference.py`, `multi_gpu_validation.py` | Symmetric-memory and multi-GPU inference checks. |
| `moe_performance_benchmark.py`, `synthetic_moe_inference_benchmark.py`, `moe_workload.py` | MoE inference harnesses that stress router placement and per-expert batching. |
| `cache_monitoring.py`, `dcgm_prometheus_exporter.py`, `scheduler.py`, `perplexity_eval.py` | Telemetry, scheduling, and accuracy utilities wired into the inference pipeline. |
| `compare.py`, `requirements.txt`, `Makefile`, `expectations_{hardware_key}.json` | Harness entry and dependencies for inference-focused verification. |

## Running the Benchmarks
Use the benchmark harness for quick comparisons or drive the Typer CLI when you need repeatable artifact capture.
```bash
python -m ch16.compare
python -m cli.aisp bench list-targets --chapter ch16
python -m cli.aisp bench run --targets ch16 --profile minimal
```
- Override `--profile` or `--iterations` per workload when capturing Nsight traces.
- Benchmark validity profile defaults to strict. Virtualization is warning-only; use `--validity-profile portable` for broader compatibility on hardware-limited environments.
- Expectation baselines live next to each chapter in `expectations_{hardware_key}.json`; refresh with `--update-expectations` after validating new hardware. In portable mode, add `--allow-portable-expectations-update` to write expectation files explicitly.

## Validation Checklist
- `python optimized_dense_attention_flash.py --profile minimal` yields fewer page faults and improved throughput relative to the baseline script.
- `python symmetric_memory_inference.py --validate` confirms NVLink-backed KV replicas stay in sync with negligible skew.
- `python inference_server_load_test.py --duration 120` exercises the scheduler and should report stable TTFT/TPOT metrics after warm-up.
- `python -m cli.aisp bench run --targets ch16:regional_compilation --profile minimal --single-gpu` should emit `regional_compilation.compile_warmup_ms`, `regional_compilation.capture_ms`, `regional_compilation.graph_bucket_count`, and `regional_compilation.steady_state_only=1`.

## Notes
- `dcgm_prometheus_exporter.py` emits per-GPU metrics consumable by Prometheus/Grafana without extra setup.
- `cache_monitoring.py` can be run standalone to sanity-check allocator health between runs.
- `optimized_dense_attention_flash_blackwell_variant.py` is an explicit non-canonical hardware variant of `baseline_dense_attention_flash.py`; keep it out of canonical expectation coverage unless it grows real hardware-specific behavior.
