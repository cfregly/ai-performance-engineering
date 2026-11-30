---
name: blackwell-kernel-profiling
description: Profile and debug CUDA, CUTLASS, Triton, and PyTorch kernels on NVIDIA Blackwell GPUs (B200/GB200 SM100, B300/GB300 SM103, RTX Blackwell SM120, GB10 SM121) using Nsight Systems, Nsight Compute, Torch Profiler, and the repository's architecture and abort-attribution rules.
---

# Blackwell Kernel Profiling and Architecture Discipline

Use this skill when compiling, profiling, or debugging GPU kernels across Blackwell
targets under `code/`.

## Architecture identities (never conflate)

- **SM100 (`sm_100` / `sm_100a`)**: B200 / GB200 (the shared CUDA 13.0 + PyTorch
  2.14.1 `setup.sh` baseline).
- **SM103 (`sm_103` / `sm_103a`)**: B300 / GB300 (separate environment and
  qualification path, never substituted with SM100 receipts).
- **SM120 (`sm_120`)** and **SM121 (`sm_121`)**: RTX Blackwell and GB10 (separate
  feature constraints, no datacenter `tcgen05` cluster assumptions).

Use `core/common/cuda_arch.mk` (`ARCH=sm_100`, `sm_103`, `sm_120`, `sm_121`) and
`core/harness/arch_config.py`. Preserve explicit unsupported-target diagnostics
instead of silently rewriting one architecture into another.

## Cold-cache abort and toolchain attribution

Before adding any compiler flag, architecture guard, or kernel workaround for a
Triton, Inductor, CUTLASS, or CUDA failure:

1. Reproduce with cold caches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`,
   `CUDA_CACHE_PATH` pointed at a fresh temp directory) to separate stale cache bugs
   from real toolchain failures.
2. Isolate the exact failing layer (CUDA driver, `nvcc`/`ptxas`, CUTLASS `4.5.2`,
   Triton `3.8.0`, Inductor, or runtime ABI) and capture the raw error message.
3. Prefer fixing the root cause in kernel code or build configuration. Document any
   unavoidable hardware/toolchain boundary with exact version pins and a clear
   `SKIPPED:` or hard diagnostic.

## Profilers and capture hygiene

Run commands from `code/` after sourcing the pinned environment (`runtime-env.sh`):

```bash
# PyTorch profiler (initializes Kineto/CUPTI before capture)
python -m cli.aisp profile torch tests/fixtures/mcp_torch_profile_target.py \
  --mode full --output-name smoke-torch --timeout 60

# Nsight Systems 2026.5.1 timeline (cuda, nvtx, osrt)
python -m cli.aisp profile nsys \
  "python tests/fixtures/mcp_torch_profile_target.py" \
  --output-name smoke-nsys --timeout 60

# Nsight Compute 2026.2.1 kernel metrics (discover real metric names first)
ncu --list-sections
ncu --set basic --export kernel_run_01 python <script>
```

For multi-rank NCCL or distributed captures that deadlock under default NCU process-tree
replay, follow the rank-local TCP workflow in `docs/tooling-and-profiling.md` and
`core/profiling/ncu_torchrun_capture.py`.

## Evidence rules

- Never substitute profiled duration for a separately measured end-to-end timing.
- Confirm that a Torch trace actually contains CUDA kernel, memcpy, or memset events
  with positive durations before citing GPU activity.
- Materialize baseline and candidate profile files directly under named artifact
  paths instead of pairing symlinks.
- Inspect NCU roofline, occupancy, stall reasons, and HBM vs L2 traffic before
  claiming a kernel optimization mechanism.

## `tcgen05` NVFP4, MXFP4, NVLink 5, and CUDA-Graph rules

Read `code/docs/blackwell_tcgen05_nvfp4_guide.md` when authoring or tuning `sm_100a`
FP4/FP8 decode, MoE, hybrid DeltaNet, or `TP=2` NVLink P2P kernels:

- Match precision to batch regime: persistent `W4A16` for `B = 1..4`, native `tcgen05`
  `W4A4`/`W8A8` for dense `B >= 8`, and `MXFP4 (W4A8: MXFP8 acts x MXFP4 weights)` as
  the default high-batch MoE FP4 path (zero activation calibration via `E8M0` scales).
- Clear `flashinfer.autotuner.AutoTuner.get().clear_cache()` per batch size with real
  non-zero tokens before tuning, broadcast Rank 0's winning tactic map to peer TP ranks
  (`dist.broadcast_object_list`) to prevent `+3.7 ms` NVLink barrier skew, and verify
  `global_scale` direction with a 1-GEMM `mag_ratio` test instead of trusting docstrings.
- Read peer-written NVLink 5 P2P buffers with double-buffered IPC slots (`epoch & 1`)
  and L1-bypassing `.cv` loads (`__ldcv` / `ld.global.cv.*`) so CUDA Graph replays
  never serve stale L1 lines or race across epochs.
- Prefer register-direct Tensor Core `mma.m16n8k32.e4m3` / `mma.m16n8k16.bf16` over
  scalar SIMT FP8 GEMVs at `B = 1..8`, overlap Shared Expert with Routed MoE on a
  second CUDA stream inside the CUDA Graph, and absorb `W_uk`/`W_uv` for NoPE MLA.
- Benchmark `tcgen05` decode inside a CUDA Graph after a `>= 40`-replay boost-clock
  warmup, verify `graph_diff < 1e-3`, and report apples-to-apples `Full + argmax`
  latency alongside held-out cosine and top-1 parity.
