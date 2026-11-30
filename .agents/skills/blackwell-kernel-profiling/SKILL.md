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
