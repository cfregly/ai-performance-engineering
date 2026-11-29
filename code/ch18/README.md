# Chapter 18 - Advanced Attention & Decoding

## Summary
Collects modern decoder techniques-FlexAttention, FlexDecoding, speculative and paged attention workflows-implemented in both PyTorch and CUDA/Triton so you can iterate quickly while validating kernels on real hardware.

## Problem
Chapter 18 is the "does decoder complexity actually buy you anything?" checkpoint. It puts flexible masking, speculative decoding, tensor-core kernels, and serving integration on the same chapter surface so you can see which tricks reduce latency and which ones only add engineering cost.

## NVFP4 TensorRT-LLM tool
Run the integration tool from `code/` with a real, single-rank TensorRT-LLM
NVFP4 engine:

```bash
TRT_LLM_ENGINE=/absolute/path/to/nvfp4-engine python -m cli.aisp tools nvfp4-trtllm
```

The engine directory must contain `config.json` and a nonempty `rank0.engine`.
The supported TensorRT-LLM 1.1.0 configuration declares `NVFP4` or
`W4A8_NVFP4_FP8` quantization and `mapping.world_size=1`. CUDA on Blackwell
or newer and the TensorRT-LLM runtime are required. Missing prerequisites
produce an explicit `SKIPPED` diagnostic and a nonzero exit; the tool does
not substitute FP16 framework execution. Validate a supplied engine with
`AISP_TEST_NVFP4_TRTLLM_ENGINE=/absolute/path/to/nvfp4-engine python -m pytest -q tests/test_nvfp4_trtllm_tool.py`.

## Baseline Path
- straightforward FlexAttention / decode execution
- conservative serving integration without aggressive caching or graph replay
- good correctness anchor, but usually too much launch and data-movement overhead

## Optimized Path
- FlexDecoding, tensor-core-specialized kernels, and cache-aware paths
- graph replay and serving-integrated decode paths where they help
- still benchmarked through the shared harness instead of one-off scripts

## Measured Delta
The table records historical results from `artifacts/runs/20260303_163946__bench__profile_minimal_targets_20/`. These rows predate the current comparison evidence requirements.

| Target | Baseline | Optimized | Measured delta | What changed |
| --- | ---: | ---: | ---: | --- |
| `flexdecoding` | `161.596 ms` | `81.980 ms` | `1.97x` | baseline masks the full KV cache; optimized slices to the active decode window |
| `eos_early_exit` | `11.694 ms` | `2.481 ms` | `4.71x` | optimized stops after 16/128 decode steps once all rows are EOS |
| `rope_q_cache` | `106.429 ms` | `4.523 ms` | `23.53x` | cache-aware rope/Q-path reuse |

Result status: the earlier `vllm_decode_graphs` expectations are retired because this revision changes the real baseline work, input bank, and retained decode output. Remeasure the repaired pair before publishing another result.

The legacy-named `vllm_decode_graphs` pair measures eager vLLM unified attention. The baseline submits each ragged active batch and allocates a new output. The optimized arm rounds each batch to a fixed bucket, copies the sequence lengths with inactive padded rows, and supplies a distinct reusable output slot. `modeled_output_mib` sums the output tensor footprints for one replay, including the optimized arm's padded rows. `modeled_compactions` counts decisions in the host-side KV policy model. Use a device trace to measure actual launches and copies.

Before each timed replay, both arms poison the output storage retained from the prior replay. The ragged baseline records each poisoned start address and byte span, then releases the tensor before its timed replacement. The new output must start at one of those addresses and fit within that span. The optimized arm rewrites its explicit reusable slots. Post-timing checks require every active row from every step to be finite before a comparison can qualify.

The earlier `tensor_cores` result is retired pending matched FP32 and BF16 output calibration on B200.

The `eos_early_exit` row is from `artifacts/runs/codex_ch18_eos_early_exit_light_20260630_214000/`. The chapter has a mix of "moderate but real" improvements and "big kernel-level" improvements. Treat those as different stories rather than averaging them together into one headline number. `flexdecoding` is the chapter-native work-reduction story: the baseline scores the full KV cache with a sliding-window mask, while the optimized path trims the decode step down to the active window before attention. Re-measure it on your hardware before treating the chapter numbers as a decision threshold.

## Profiler Evidence
Use deep-dive harness runs when you want Nsight evidence for cache reuse, launch count, and kernel selection:

```bash
python -m cli.aisp bench run --targets ch18:flexdecoding --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch18:eos_early_exit --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch18:tensor_cores --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch18:rope_q_cache --profile deep_dive --single-gpu
```

The vLLM V1 pair uses the same model, prompts, and precision for eager execution and decode graph replay with prefix caching. Both arms repeat the warmup prompts during measurement. The optimized arm measures serving after those prefixes have been warmed.

The CUDA Graph bucketing simulator models bucket selection on the CPU. Use its standalone modes to inspect cache-policy behavior. The separate vLLM decode-bucketing benchmark launches eager fused decode kernels with fixed bucket shapes and reusable workspaces. It does not capture or replay a CUDA graph.

## Repro Commands
```bash
python -m ch18.compare
python -m cli.aisp bench list-targets --chapter ch18
python -m cli.aisp bench run --targets ch18 --profile minimal
python -m cli.aisp bench run --targets ch18:flexdecoding --profile deep_dive --single-gpu
```

## Learning Goals
- Prototype FlexAttention/FlexDecoding workloads with custom masks, score mods, and KV-cache integration.
- Evaluate speculative decoding pipelines that trade extra compute for lower latency.
- Test tensor-core optimized attention kernels tailored for Blackwell tmem limits.
- Validate integration points with serving frameworks (vLLM) using the provided runners.
- Separate EOS polling overhead from early-exit work reduction when a batch finishes before the max decode budget.
- Compare prefill and decode schedules through [FA4 S/P ping-pong](../labs/flashattention4/colfax_optimization_diaries.md), and keep that kernel-internal TMEM experiment distinct from FlexAttention masking and score-mod sweeps.

## Directory Layout
| Path | Description |
| --- | --- |
| `baseline_flexdecoding.py`, `optimized_flexdecoding.py`, `optimized_flexdecoding_graphs.py`, `v1_engine_loop.py`, `v1_engine_loop_common.py` | FlexDecoding benchmarks plus a V1 polling-loop correctness tool (not a benchmark pair). |
| `baseline_eos_sync_polling.py`, `optimized_eos_sync_polling.py`, `baseline_eos_early_exit.py`, `optimized_eos_early_exit.py`, `eos_early_exit_common.py` | EOS synchronization and early-exit decode-loop comparisons, including a lightweight fixed-buffer benchmark for skipped tail decode work. |
| `baseline_paged_attn_backend.py`, `optimized_paged_attn_backend.py`, `baseline_paged_attn_layout.py`, `optimized_paged_attn_layout.py`, `paged_attn_split_common.py` | Split paged-attention comparisons: dense math-versus-flash backend selection and dense masked decode versus block-table-driven FlexAttention sparse kernels. |
| `baseline_tensor_cores.py`, `optimized_tensor_cores.py`, `flashmla_kernel.cu`, `warp_specialized_triton.py` | Tensor-core attention kernels plus Triton equivalents for rapid validation. |
| `flex_attention_native.py`, `flex_attention_enhanced.py`, `flex_attention_large_model.py`, `kv_cache_integration_example.py` | FlexAttention examples ranging from toy sizes to large models with KV-cache reuse. |
| `baseline_vllm_v1_integration.py`, `optimized_vllm_v1_integration.py`, `baseline_vllm_decode_graphs.py`, `optimized_vllm_decode_graphs.py`, `configs/`, `spec_configs/`, `workload_config.py` | Serving integrations and config presets for pushing workloads through vLLM or custom harnesses. |
| `speculative_decode/spec_config_sweep.py` | Tooling to sweep speculative-decoding configs and summarize latency/throughput tradeoffs. |
| `compare.py`, `expectations_{hardware_key}.json`, `test_flex_attention.py` | Harness entry, regression thresholds, and pytest coverage for FlexAttention APIs. |

## Running the Benchmarks
Use the benchmark harness for quick comparisons or drive the Typer CLI when you need repeatable artifact capture.
```bash
python -m ch18.compare
python -m cli.aisp bench list-targets --chapter ch18
python -m cli.aisp bench run --targets ch18 --profile minimal
```
- Override `--profile` or `--iterations` per workload when capturing Nsight traces.
- Benchmark validity profile defaults to strict. Virtualization is warning-only; use `--validity-profile portable` for broader compatibility on hardware-limited environments.
- Expectation baselines live next to each chapter in `expectations_{hardware_key}.json`; refresh with `--update-expectations` after validating new hardware. In portable mode, add `--allow-portable-expectations-update` to write expectation files explicitly.

## Validation Checklist
- `python -m ch18.compare` runs the chapter baseline/optimized sweep through the shared harness.
- Run `python -m cli.aisp bench verify --targets ch18:vllm_v1_integration --verify-phase gate` to compare all generated tokens.
- `python -m pytest -q ch18/test_flex_attention.py` passes locally, confirming mask/score-mod helpers are wired correctly.
- `ch18:eos_early_exit` reports fewer decoded steps on the optimized path while preserving the generated-token verification buffer.

## Notes
- `flex_attention` scripts accept env vars like `BLOCK_SIZE`, `DOC_SPAN`, and `SEQ_LEN` so you can sweep shapes without editing code.
- `flashmla_kernel.cu` includes the Blackwell-specific tensor memory guard to keep compilation healthy on SM121 hardware.
- `paged_attn_backend` isolates SDPA backend choice on a dense layout, while `paged_attn_layout` converts a real per-batch block table into both a dense reference mask and a fused FlexAttention block-mask kernel.
