# Blackwell (`sm_100a`) `tcgen05` NVFP4, MXFP4, FP8, NVLink 5, and Hybrid MoE Guide

Field-tested engineering rules and failure modes distilled from custom Blackwell (`sm_100a`, `PyTorch 2.14.1+cu130`, `FlashInfer 0.7.3` field runtime, CUDA `13.0`) decode-engine work on NVIDIA B200 GPUs. Note that `code/requirements_latest.txt` currently pins `flashinfer-python==0.7.2`, so verify exact FlashInfer symbol names and scale contracts against your installed wheel before deploying. Use these rules when designing, quantizing, fusing, or benchmarking high-throughput inference kernels on Blackwell.

## Runnable Examples in This Repository

- **Outlier-safe NVFP4 calibration, MXFP4 `E8M0` comparison, and `mag_ratio` scale verification**: [`code/labs/nvfp4_quantization/nvfp4_outlier_calibration_demo.py`](../labs/nvfp4_quantization/nvfp4_outlier_calibration_demo.py)
- **Blackwell precision-regime selector (`W4A16` vs `W4A4` vs `MXFP4 W4A8`), MoE `M_eff` roofline, and `AutoTuner` isolation**: [`code/ch19/mxfp4_moe_precision_regime_demo.py`](../ch19/mxfp4_moe_precision_regime_demo.py)
- **Zero-NCCL NVLink 5 (`TP=2`) `PUSH` + `.sys` barrier with mandatory L1-bypassing `.cv` loads**: [`code/ch04/nvlink5_p2p_push_cv_demo.cu`](../ch04/nvlink5_p2p_push_cv_demo.cu)
- **Hybrid Gated DeltaNet V-major `[B, H_v, V, K]` layout, paired-V-head ownership, `GemmaRMSNorm (1 + w)` vs `RMSNormGated (w)`, and fused `[Router, SharedGate]` GEMM**: [`code/labs/decode_optimization/gated_deltanet_layout_demo.py`](../labs/decode_optimization/gated_deltanet_layout_demo.py)

## 1. Precision Regime Selection

Choose weight and activation precision from the workload's arithmetic intensity, batch size, and architecture:

- **Low-batch latency (`B = 1..4`)**: Use custom persistent `W4A16` NVFP4 or `W8A8` FP8 megakernels. Decode is HBM weight-bandwidth bound, and persistent grid-synchronized kernels eliminate per-layer launch overhead and intermediate HBM round-trips.
- **High-batch dense (`B >= 5`, especially `B >= 8`)**: Use native `tcgen05` `W4A4` NVFP4 (`flashinfer.mm_fp4`) or `W8A8` FP8 (`torch._scaled_mm`), never `W4A16` (`flashinfer.mm_bf16_fp4` measured `10x` to `25x` slower at `B = 8..128` due to non-native dequant fallbacks). For BF16 dense GEMMs at `B = 8..128`, `torch.mm` (cuBLASLt) outperforms `flashinfer.gemm.bmm_bf16` (`37.8 us` vs `48.7 us` CUTLASS and `153.6 us` auto on `4096 -> 24576`). At `B = 128, seq = 512`, BF16 KV-cache attention (`trtllm_batch_decode_with_kv_cache`) consumes roughly 43% of total step time, which bounds end-to-end dense NVFP4 gains to `10%` to `15%` over FP8 (`31%` to `36%` at `B = 8`).
- **High-batch MoE (`B >= 5`, especially `B >= 8`)**: Routed expert weights stay HBM weight-bandwidth bound to much larger batches than dense projections because each active expert only sees `M_eff = max(1.0, B * top_k / E)` tokens on real mixed-user (`distinct`) routing. Prefer **`MXFP4 (W4A8: MXFP8 activations x MXFP4 weights)`** via `trtllm_fp4_block_scale_moe` as the default MoE FP4 path: it halves expert VRAM (`15.5 GB` vs `31 GB` on 30B-A3B), delivers `+12%` to `+16%` speedup over MXFP8 on mixed-user distinct routing (within `15 us` of `NVFP4 W4A4`), reuses fused MXFP8 RMSNorm with zero extra launches, and preserves `0.9977` cosine parity with **zero activation calibration** because `E8M0` power-of-2 block scales span the full FP32 exponent range (`2^-127` to `2^+127`).

## 2. Outlier-Safe NVFP4 (`W4A4`) Calibration

NVFP4 represents activations as `fp4_e2m1 (max 6.0) * fp8_e4m3_block_scale (max 448.0) / global_scale`, giving a hard clipping ceiling of `2688 / a_gs`:

1. **Profile per-layer BF16 activation `amax` first.** Dense transformers exhibit severe channel outliers in specific SwiGLU `down_proj` layers (for example `Qwen3-8B` reaches `amax = 6,071.75` in Layer 6 and `1,171.5` in Layer 35). A single naive global scale (`a_gs = 32`) clips everything above `84.0` and collapses cosine similarity to `0.72`.
2. **Use zero-overhead per-layer calibrated static activation scales.** Calibrate on disjoint prompts and set `a_gs[l, p] = (6.0 * 448.0) / max(amax[l, p] * 1.5, 1e-3)` (`1.5x` safety headroom). Static scales add zero runtime overhead inside a CUDA Graph.
3. **Apply offline `4-over-6` weight quantization only.** Pass `flashinfer.NVFP44Over6Config()` when quantizing weights offline for free accuracy gains. Avoid runtime `4-over-6` on activations, which doubles activation quantization latency.
4. **Use a surgical BF16 guard on extreme outlier `down_proj` layers plus FP8 `lm_head`.** Routing just 2 of 144 GEMMs (`L6` and `L35` `down_proj` on `Qwen3-8B`) through fused `flashinfer.silu_and_mul` + BF16 `torch.mm` costs `~21 us` (`+0.56%`) while lifting held-out top-1 parity from `75%` to `100%` (`mean_cos = 0.988`).
5. **Fuse SwiGLU and NVFP4 quantization.** Store gate/up weights as concatenated `[gate, up]` rows and invoke `flashinfer.silu_and_mul_nvfp4_quantize` instead of separate SwiGLU + `fp4_quantize` kernels (saving `118 us` at `B = 8` and `41 us` at `B = 128` across 36 layers).

## 3. FlashInfer `0.7.3` `tcgen05` Contracts and Gotchas

- **Clear `AutoTuner` cache per batch size and tune on real non-zero tokens.** FlashInfer `0.7.3` keeps in-memory `AutoTuner` state across engines in the same process and can fall back silently to untuned `tactic=-1` or stale small-batch / zero-token routing tactics across `B = 8 -> 32 -> 64 -> 128` (a `1.5` to `2.5 ms` cliff on `Qwen3-30B-A3B`). Always call `flashinfer.autotuner.AutoTuner.get().clear_cache()` before `autotune()` for each batch size and seed token buffers with real non-zero tokens before warming up `router_logits`.
- **Verify `global_scale` direction with a 1-GEMM `mag_ratio` test instead of trusting docstrings.** In FlashInfer `0.7.3`, `add_rmsnorm_fp4quant` multiplies inputs by `global_scale` (matching `fp4_quantize`), even though its docstring states division. Use `alpha = 1.0 / (a_global_scale * w_global_scale)` and confirm `0.99 <= mag_ratio <= 1.01` on real outputs.
- **Cast `add_rmsnorm_fp4quant` outputs to `uint8` for CuTe-DSL `mm_fp4`.** Pass `y_fp4.view(torch.uint8)` and `y_sf.view(torch.uint8).view(m_pad, k_sf_pad)` where `m_pad = ((M + 127) // 128) * 128` and `k_sf_pad = (((K // 16) + 3) // 4) * 4` (which equals `K // 16` whenever `K % 64 == 0`).
- **Select CuTe-DSL backend by batch size.** Use `backend="cutedsl_low_latency"` for `M <= 8` (`1.57x` faster 36-layer GEMMs than FP8 at `B = 8`, raises `ValueError` for `M > 8`) and autotuned `backend="cute-dsl"` for `M > 8`.
- **Wire `trtllm_fp4_block_scale_moe` `MXFP4 (W4A8)` cleanly.** Quantize weights with `fp4_quantize(..., global_scale=None, sf_vec_size=32, sf_use_ue8m0=True, is_sf_swizzled_layout=False)`, permute weight rows with `epilogue_tile_m=128`, permute scale rows with `num_elts_per_sf=32`, apply batched `block_scale_interleave(...)` (`~20x` faster than per-expert loops), pass `hidden_states_scale=mxfp8_sf.view(torch.float8_e4m3fn)`, and pass `None` for all three `output*_scale*_scalar` arguments.
- **Run `flashinfer.autotune(True)` only from a `.py` file guarded by `if __name__ == "__main__":`.** CuTe-DSL worker spawning fails under stdin heredocs (`FileNotFoundError: '<stdin>'`).

## 4. Zero-NCCL NVLink 5 (`TP=2`) P2P Collectives

- **Use direct NVLink 5 `PUSH` + `.sys` barrier over `cudaIpcMemHandle`.** On 2x B200 (`NV18`), fusing peer writes into `add_rmsnorm` achieves `4.50` to `7.81 us` per AllReduce vs `19.02` to `24.59 us` for NCCL (`3.1x` to `4.2x` faster, saving `~3 ms`/step over 188 AllReduces on 94-layer models).
- **Always read peer-written NVLink buffers with L1-bypassing `.cv` loads (`ld.global.cv.*` / `__ldcv`).** Regular cached loads can silently serve stale L1 lines across layers and CUDA Graph replays, causing non-deterministic corruption.
- **Bootstrap `torchrun` IPC exchange on `gloo` (not `nccl`)** to eliminate NCCL communicator teardown hangs, keep `__syncthreads()` inside uniform CTA loop bounds, and exchange only 8 bytes (`val + idx`) per batch item for `TP=2` global argmax.

## 5. Hybrid Linear Attention (Gated DeltaNet) and Shared-Expert MoE Fusion

- **Store Gated DeltaNet recurrent state `S` in V-major `[B, H_v, V, K]` layout** (contiguous along `K = 128`) so each warp streams rows with 100% coalesced `float4` loads and stores (`32 lanes x 4 floats = 128`).
- **Map `Grid = (B, H_k)` with each CTA owning both paired value heads (`2 * kh`, `2 * kh + 1`)** when `H_v = 2 * H_k`. This eliminates write races on shared `Q`/`K` `conv_state` updates and collapses FP8 QKVZ dequant + causal `conv1d(k=4)` + SiLU + L2-norm + `exp(g)`/`sigmoid(beta)` + state update + `RMSNormGated` into one zero-spill, 40-register kernel.
- **Distinguish zero-centered `GemmaRMSNorm (1.0 + weight)` from standard `RMSNormGated (weight)`.** Hybrid Qwen3.5/3.6 models use `(1 + w)` on `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, and `final_norm`, and standard `w` on `linear_attn.norm`.
- **Fuse `[Router(E), SharedExpertGate(1)]` into one `[H, E + 1]` BF16 GEMM**, and fuse both `shared_expert_down` epilogue dequant and `routed_moe_out` addition into the next layer's `add_rmsnorm` kernel.

## 6. Synced Baselines and CUDA-Graph Measurement Hygiene

- **Pin `vLLM`, `SGLang`, and custom extensions to the exact same PyTorch + CUDA build** (`PyTorch 2.14.1+cu130`) and enable each baseline's fastest Blackwell options (`FULL` / `FULL_DECODE_ONLY` CUDA graphs, PDL, QK-norm+RoPE fusion, and `TP > 1` AllReduce+RMSNorm fusion).
- **Benchmark inside a CUDA Graph, never eager.** Eager FlashInfer Python dispatch adds `15` to `20 us` per GEMM (`>2,000 us` across 144 GEMMs), inverting true NVFP4 vs FP8 rankings.
- **Warm up GPU boost clocks (`>= 40` graph replays) before timed repetitions** and report median latency across `5` reps of `>= 80` iterations each.
- **Verify `graph_diff == 0.0` (or `< 1e-3`)** between eager and graphed logits for every batch size and precision mode, and always compare apples-to-apples using `Full + argmax` latency (including LM-head and sampling) alongside held-out logit cosine, top-1 match, and multi-step greedy match.
