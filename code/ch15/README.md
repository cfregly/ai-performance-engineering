# Chapter 15 - Disaggregated Inference & KV Management

## Summary
Addresses large-scale inference concerns: disaggregated compute/storage, KV-cache pooling over NVLink, continuous batching, and mixture-of-experts serving patterns. The repo chapter captures the disaggregated serving and KV-management themes directly, while the NIXL-specific connector story from the manuscript is only represented indirectly.

## Problem
Chapter 15 is where inference-system ideas have to justify themselves with end-to-end measurements. The useful question is not "can we disaggregate or batch this?" but "which orchestration changes actually reduce latency or increase throughput once KV movement and scheduling overhead are included?"

## Baseline Path
- monolithic or minimally coordinated inference execution
- straightforward KV management and queue draining
- easy to reason about, but expensive once prefill/decode and cache movement start to dominate

## Optimized Path
- disaggregated prefill/decode and batched scheduling where they help
- NVLink-pooled KV-cache strategies and topology-aware routing
- still measured through the shared benchmark harness, so the chapter is a performance case study instead of a pile of demos

## Measured Delta
The table records historical results from `artifacts/runs/20260303_163946__bench__profile_minimal_targets_20/`. These rows predate the current comparison evidence requirements.

| Target | Baseline | Optimized | Measured delta | What changed |
| --- | ---: | ---: | ---: | --- |
| `continuous_batching` | `52.955 ms` | `12.719 ms` | `4.16x` | queueing and batching strategy |
| `kv_cache_nvlink_pool` | `1047.860 ms` | `171.477 ms` | `6.11x` | pooled KV-cache path |
| `guided_decoding` | `12.702 ms` | `2.131 ms` | `5.96x` | guided decode path |
| `greedy_sampler` | `3.221 ms` | `0.907 ms` | `3.55x` | skips full-vocab probability materialization for greedy decode |
| `speculative_decoding` | `103.323 ms` | `26.761 ms` | `3.86x` | speculative decode orchestration |

The `greedy_sampler` row is from `artifacts/runs/codex_ch15_greedy_sampler_20260630_212500/`. It is a semantically narrow serving fast path where temperature-positive greedy decode uses logits argmax directly instead of building a probability tensor. The chapter mixes system-level wins from queueing/orchestration with fabric/cache-path wins. Those are both valuable, but they are not the same optimization story.

The `inference_placement` simulator compares placement policies on the same prompt and decode lengths. Verification checks every completed request. The latency, throughput, KV moves, and collective counts are estimates from the model.

## Profiler Evidence
Use deep-dive harness runs when you want to attribute the gains to scheduling, cache movement, or decode behavior instead of only quoting the runtime delta:

```bash
python -m cli.aisp bench run --targets ch15:continuous_batching --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch15:kv_cache_nvlink_pool --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch15:greedy_sampler --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch15:speculative_decoding --profile deep_dive --single-gpu
```

Those runs are the right place to check whether the win came from less queue idle time, less cache movement, or fewer wasted decode steps.

## Repro Commands
```bash
python -m ch15.compare
python -m cli.aisp bench list-targets --chapter ch15
python -m cli.aisp bench run --targets ch15 --profile minimal
python -m cli.aisp bench run --targets ch15:kv_cache_nvlink_pool --profile deep_dive --single-gpu
```

## Categorical LM-head sampling reference
[lm_head_sampling.py](lm_head_sampling.py) projects the vocabulary in tiles,
adds Gumbel noise indexed by draw, row, and vocabulary position, and keeps the
largest perturbed score per row. With independent standard Gumbels, this selects
from the full categorical distribution without constructing softmax probabilities.
Both paths support float32 and float64 inputs and disable ambient autocast
for the projection. Selection carries the rounding residual from adding the
Gumbel noise to each scaled logit. When rounded scores tie, the residual
retains the ordering that ordinary addition can lose. The result reports the
winning token and its rounded float64 score.

This independently written example follows the tiled reduction described by
Tomas Ruiz, Zhen Qin, Yifan Zhang, Xuyang Shen, Yiran Zhong, and Mengdi Wang in
[FlashSampling](https://arxiv.org/abs/2603.15854v4). The paper fuses this work into
the GPU matmul epilogue. This reference uses separate PyTorch operations on the
selected CPU or CUDA device and reports the largest individual projection tensor.
It supports categorical sampling with a supplied mask.

Smaller tiles bound the projection tensor but add Python calls and smaller GEMMs.
The reference generates Philox noise on the CPU. On CUDA it copies each noise
tile to the device and synchronizes to check scores for overflow. Use it to check
correctness before implementing a fused kernel. The existing greedy sampler is
simpler when the policy needs only argmax. Projection, bias addition, and
temperature scaling can still round nearly tied scores. The same `(seed, draw_id)`
reproduces one draw. Row numbering starts at zero on each call, so use distinct
draw IDs when splitting a batch into independent calls.

From `code/`, run the CPU demo or select CUDA explicitly:

```bash
python -m cli.aisp demos ch15-lm-head-sampling -- --vocab-size 1025 --tile-size 128
python -m cli.aisp demos ch15-lm-head-sampling -- --trace /tmp/lm-head-sampling-cpu.json
python -m cli.aisp demos ch15-lm-head-sampling -- --device cuda --trace /tmp/lm-head-sampling-cuda.json
```

The demo compares both paths on the same unmasked inputs. The sampler tests
separately exercise bias and masks. The optional trace records operation shapes,
and CUDA traces must contain GPU kernels. The command saves a complete trace at
a new path before checking parity, so a mismatch still leaves evidence.

## Learning Goals

Use the [serving comparison tool](../labs/serving_comparison/README.md) for fixed
GPU-budget comparisons across engines and monolithic or phase-disaggregated
deployments. The tool retains request evidence and separates actual KV handoff
from whole-request routing.

- Benchmark monolithic vs disaggregated inference paths and quantify fabric costs.
- Design KV-cache managers that gracefully span local and remote HBM pools.
- Implement continuous batching and queueing so decode throughput stays high.
- Use decode-policy fast paths so greedy serving avoids unnecessary probability tensors.
- Serve MoE models efficiently by pairing routing with optimized communication.

## Communication Buffers in Serving

Use the [NCCL group guide](../ch04/nccl_groups.md) and
[common halo-exchange lab](../labs/multi_gpu_communication/README.md) before
applying grouped transfers to KV movement or expert dispatch. Batch transfers
whose payloads are ready together. A decoder or expert consuming received data
still needs a completion dependency, and grouping dependent phases can delay
useful work.

For stable communication buffers,
[NCCL user registration](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html)
can reduce internal copies on supported paths. Register once and reuse when the
steady-state benefit amortizes setup. Keep registration consistent across ranks,
retain the allocation through every transfer, and complete outstanding work
before deregistering and freeing it. Allocator, algorithm, transport, and topology
requirements still apply. A successful registration does not guarantee zero-copy
execution. Short-lived request buffers may be simpler to leave unregistered.

The topology-aware MoE routing pair uses the same tokens, shared expert weights,
dispatch implementation, and fixed GEMM row size in both arms. It compares
uniform assignments with assignments to local expert slots on one GPU. This
models the dispatch cost of those assignments. The exchange benchmarks exercise
the inter-GPU transfers separately.

## Directory Layout
| Path | Description |
| --- | --- |
| `baseline_inference_monolithic.py`, `optimized_inference_monolithic.py` | Single-box inference loops that establish the baseline before disaggregation. |
| `disaggregated_inference_multigpu.py` | Disaggregated inference demo that layers speculative decoding on top of prefill/decode pools. |
| `baseline_single_gpu_kv_handoff.py`, `optimized_single_gpu_kv_handoff.py`, `baseline_disaggregated_inference_multigpu.py`, `optimized_disaggregated_inference_multigpu.py`, `baseline_prefill_decode_disagg.py`, `optimized_prefill_decode_disagg.py`, `baseline_prefill_decode_disagg_multigpu.py`, `optimized_prefill_decode_disagg_multigpu.py`, `disaggregated_inference_single_common.py` | Disaggregated pipelines modeling remote prefills, decode overlap, and NVLink pooling (multi-GPU), plus a supplementary single-GPU KV-handoff comparison pair. |
| `baseline_kv_cache_management.py`, `optimized_kv_cache_management.py`, `kv_cache_management_math.py`, `baseline_kv_cache_nvlink_pool.py`, `optimized_kv_cache_nvlink_pool.py`, `baseline_kv_cache_nvlink_pool_multigpu.py`, `optimized_kv_cache_nvlink_pool_multigpu.py` | KV-cache orchestration with local and NVLink-pooled variants and a standalone CUDA math SDPA tool. |
| `baseline_continuous_batching.py`, `optimized_continuous_batching.py` | Single-GPU continuous batching scheduler for TTFT-aware queueing. |
| `baseline_continuous_batching_multigpu.py`, `optimized_continuous_batching_multigpu.py` | Multi-GPU continuous batching scheduler for scaled queueing throughput. |
| `baseline_greedy_sampler.py`, `optimized_greedy_sampler.py`, `greedy_sampler_common.py` | Greedy decode sampler comparison showing that positive-temperature argmax can skip full-vocab softmax materialization. |
| `lm_head_sampling.py`, `lm_head_sampling_demo.py` | CPU and CUDA reference for categorical LM-head sampling over vocabulary tiles, with indexed noise and optional tracing. |
| `baseline_moe_inference.py`, `optimized_moe_inference.py` | Inference-specific MoE workloads that pair router load with communication control. |
| `baseline_moe_comm_exchange.py`, `optimized_moe_comm_exchange_overlap.py`, `optimized_moe_comm_exchange_hierarchical.py`, `moe_comm_exchange_benchmarks.py`, `baseline_moe_overlap.py`, `optimized_moe_overlap_shared_expert.py`, `baseline_moe_overlap_local_route.py`, `optimized_moe_overlap_local_route.py`, `moe_overlap_local_route_common.py`, `baseline_wide_ep.py`, `optimized_wide_ep.py`, `baseline_moe_dispatch.py`, `optimized_moe_dispatch.py`, `baseline_moe_routing_topology_aware.py`, `optimized_moe_routing_topology_aware.py` | MoE expert-parallel microbenchmarks that split exchange overlap and hierarchy, dispatch-path optimization, direct local routed placement, and topology-aware routing locality so attribution stays clean. |
| `compare.py`, `requirements.txt`, `expectations_{hardware_key}.json`, `Makefile` | Harness entry and dependencies for inference-focused validation. |

## Running the Benchmarks
Use the benchmark harness for quick comparisons or drive the Typer CLI when you need repeatable artifact capture.
```bash
python -m ch15.compare
python -m cli.aisp bench list-targets --chapter ch15
python -m cli.aisp bench run --targets ch15 --profile minimal
```
- Override `--profile` or `--iterations` per workload when capturing Nsight traces.
- Benchmark validity profile defaults to strict. Virtualization is warning-only; use `--validity-profile portable` for broader compatibility on hardware-limited environments.
- Expectation baselines live next to each chapter in `expectations_{hardware_key}.json`; refresh with `--update-expectations` after validating new hardware. In portable mode, add `--allow-portable-expectations-update` to write expectation files explicitly.

## Validation Checklist
- `python -m cli.aisp bench run --targets ch15:disaggregated_inference_multigpu --profile minimal --ncu-replay-mode kernel` compares the arms after validating each sample. The sample time ends when the ranks complete the exchange. Kernel replay avoids NCU application-replay stalls on this workload.
- `python optimized_kv_cache_management.py --validate` confirms eviction + promotion policies keep decode latency within the budget.
- `python compare.py --examples continuous_batching` (single GPU) and `python compare.py --examples continuous_batching_multigpu` (multi-GPU) show optimized scheduling increases tokens/sec vs naive queue draining.
- `python -m cli.aisp bench run --targets ch15:greedy_sampler --profile minimal --single-gpu` verifies the direct-logit argmax path matches the full-probability baseline exactly.
- `python -m cli.aisp bench run --targets ch15:moe_comm_exchange --profile minimal --single-gpu` compares the complete timed output and every token/route input at exact tolerance across the flat, overlap, and hierarchical single-GPU logical-rank paths. Rerun this GPU path after verification changes before treating existing receipts as current-source evidence.

## Notes
- `disaggregated_inference_multigpu.py` can run purely in simulation mode; set `--simulate-network` when hardware isn't wired for NVLink pooling.
- Use `torchrun --nproc_per_node <num_gpus>` to run the disaggregated pipeline on the desired GPU count (defaults to all visible GPUs, even count).
- `Makefile` wraps the MPI/UCX targets needed for the multi-node decode experiments.
