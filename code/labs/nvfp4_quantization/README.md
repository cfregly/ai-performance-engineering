# Fused NVFP4 quantization

Each comparison times the full operation. The baseline writes intermediate
tensors to memory. The fused Triton kernel combines the same steps in one
launch, changing both memory traffic and launch overhead.
The six configurations cover
residual add and RMSNorm followed by quantization, standalone quantization,
and SiLU and multiply followed by quantization.

| Pair | Workload configuration | Logical output shape |
| --- | --- | --- |
| `add_rmsnorm` | `rmsnorm_2048` (default) | 128 × 2048 |
| `add_rmsnorm` | `rmsnorm_4096` | 128 × 4096 |
| `add_rmsnorm` | `rmsnorm_8192` | 128 × 8192 |
| `quantize` | `quantize_14336` (default) | 128 × 14336 |
| `silu_mul` | `silu_mul_7168` (default) | 8 × 256 × 7168 |
| `silu_mul` | `silu_mul_14336` | 8 × 256 × 14336 |

[benchmarks.py](benchmarks.py) defines the workloads.
[kernels.py](kernels.py) implements the Triton kernels.
[reference.py](reference.py) defines the format in PyTorch. Scale blocking reuses the existing GEMM layout through
[core/utils/nvfp4_layout.py](../../core/utils/nvfp4_layout.py). The independent
grouped-GEMM numerical oracle is unchanged. Existing [NVFP4 GEMM](../nvfp4_gemm/README.md)
and [block scaling](../block_scaling/README.md) remain the matrix-compute comparisons.

## Numerical and replay contract

FP32 addition order can change a packed byte when RMSNorm lands near a BF16
rounding boundary. Both paths sum adjacent pairs of squares in a fixed tree.
They pad with zeros to a power of two and multiply the sum by the FP32
reciprocal of the original width. Direct division can round differently.
The RMSNorm baseline materializes the squares in PyTorch and reduces each row
in a separate Triton kernel. This keeps the reduction to one launch. The
independent PyTorch reference adds adjacent slices outside the timed region.
Remeasure both paths when comparing with older runs that used `torch.mean`.

- Inputs and transform outputs use BF16. RMSNorm uses FP32 with epsilon `1e-6`.
- E2M1 values occupy two nibbles per byte, even column low, ties to even.
- E4M3FN scales cover 16 values. Dequantization is `E2M1 × block_scale / global_scale`.
- A positive per-batch global multiplier is explicit. Default workloads use 1.
- SiLU/multiply inputs have twice the output width and use masked expert rows,
  128×4 scale tiles, and deterministic zero padding. Other operations use linear scales.
- RMSNorm returns an updated residual separately, preserving the input for equivalent replay.
- Verification compares every packed byte, scale byte, and residual element with
  an independently executed materialized path after timing.

## Run

From `code/` on Blackwell SM100:

```bash
python -m cli.aisp bench list-targets --chapter labs/nvfp4_quantization
python -m cli.aisp bench run --targets labs/nvfp4_quantization:add_rmsnorm --profile minimal
python -m cli.aisp bench run --targets labs/nvfp4_quantization:add_rmsnorm --target-extra-arg 'labs/nvfp4_quantization:add_rmsnorm=--workload rmsnorm_4096' --profile minimal
python -m cli.aisp bench run --targets labs/nvfp4_quantization:silu_mul --target-extra-arg 'labs/nvfp4_quantization:silu_mul=--workload silu_mul_14336' --profile minimal
python -m pytest tests/test_nvfp4_quantization.py tests/test_concept_integration.py -q
```

The override reaches both benchmark arms. Unknown or incompatible configurations
fail explicitly. CPU tests check format bytes, shared layout, padding, and input
contracts. CUDA tests cover ragged cases and all six shapes with changed inputs.
GPU runs require SM100 and Triton. The B200 checks cover correctness, including
the RMSNorm rounding boundary. They do not establish a speedup.

## Workload source

Workload shapes follow the
[pinned public B200 task export](https://github.com/wafer-ai/wafer-data/blob/7be29c1ea2a6681009b6e62ea778cba1d97d4a82/kernel-arena/exports/waferbench-nvfp4-b200/index.json),
whose historical reference is FlashInfer `0.2.6.post1`. These kernels are local
implementations. Upstream timings describe a different implementation.

## Outlier calibration and scale-direction demo

Run [nvfp4_outlier_calibration_demo.py](nvfp4_outlier_calibration_demo.py) to see
why a naive static global scale (`a_gs = 32`) clips extreme SwiGLU `down_proj`
outliers, how disjoint-prompt static activation scaling and surgical BF16 guards
recover parity, how `MXFP4 (W4A8)` `E8M0` block scales avoid calibration, and how
a single-GEMM `mag_ratio` test verifies `global_scale` direction:

```bash
python -m labs.nvfp4_quantization.nvfp4_outlier_calibration_demo
```

See [code/docs/blackwell_tcgen05_nvfp4_guide.md](../../docs/blackwell_tcgen05_nvfp4_guide.md)
for the full Blackwell `tcgen05` precision and calibration guide.
