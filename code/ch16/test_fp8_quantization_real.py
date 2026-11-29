"""Compare FP32, FP16 and FP8 linear inference on the same seeded GPT model.

The FP8 arm pre-packs E4M3 weights before warmup, then quantizes activations
and uses scaled matmul during the forward pass. Embedding and normalization
stay in FP16. Every arm uses the math attention backend. Check the complete
measured logits before reporting any arm's timings.
"""

import json
import math
from dataclasses import asdict, dataclass
from itertools import chain
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from ch16.gpt_large_benchmark import convert_linear_layers_to_fp8
from core.benchmark.numerical_accuracy import (
    ScaleInvariantAccuracyLimits,
    measure_scale_invariant_errors,
)


_SEED = 42
_REQUIRED_FP8 = (
    "Requires CUDA, Hopper or newer, and PyTorch row-wise E4M3 scaled matmul "
    "with and without bias"
)
_FP16_LIMITS = ScaleInvariantAccuracyLimits(relative_l2=0.01, normalized_max_abs=0.01)
# A 12-layer dequantized CPU control measured 0.053 relative L2 and 0.062 normalized max error.
_FP8_LIMITS = ScaleInvariantAccuracyLimits(relative_l2=0.075, normalized_max_abs=0.10)


@dataclass
class BenchmarkResult:
    """Store benchmark results"""
    precision: str
    time_ms: float
    memory_mb: float
    throughput_tokens_per_sec: float
    model_params: int
    batch_size: int
    seq_len: int
    error_vs_fp32: dict[str, float] | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def check_fp8_support() -> bool:
    """Check the prerequisites for the native FP8 linear path."""
    if (
        torch.version.cuda is None
        or not torch.cuda.is_available()
        or not hasattr(torch, "float8_e4m3fn")
        or not hasattr(torch, "_scaled_mm")
    ):
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 9:
        return False
    if major != 12:
        return True

    # SM 12.x support depends on the installed row-wise kernel. CUDA and the
    # presence of _scaled_mm also allow builds with only tensor-wise support.
    inputs = torch.ones((128, 128), dtype=torch.float16, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.ones((128, 1), dtype=torch.float32, device="cuda")
    bias = torch.zeros(128, dtype=torch.bfloat16, device="cuda")
    try:
        # The comparison converts both biased transformer projections and the
        # bias-free language-model head. Admit SM 12.x only when both kernel
        # forms are available.
        for probe_bias in (bias, None):
            torch._scaled_mm(
                inputs, inputs.t(), scales, scales.t(), bias=probe_bias,
                out_dtype=torch.bfloat16, use_fast_accum=False,
            )
        torch.cuda.synchronize()
    except RuntimeError as exc:
        detail = str(exc)
        if "Rowwise scaling is not currently supported on your device" in detail or (
            "CUBLAS_STATUS_NOT_SUPPORTED" in detail and "cublasLtMatmulAlgoGetHeuristic" in detail
        ):
            return False
        raise
    return True


class SimpleTransformerBlock(nn.Module):
    """Simple transformer block for testing"""
    def __init__(self, d_model: int = 2048, n_heads: int = 16, d_ff: int = 8192):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # Attention
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # FFN
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Simplified attention (no masking for benchmark)
        residual = x
        x = self.norm1(x)
        
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(batch, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = (tensor.transpose(1, 2) for tensor in qkv.unbind(dim=2))
        
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(batch, seq_len, self.d_model)
        x = self.out_proj(attn) + residual
        
        # FFN
        residual = x
        x = self.norm2(x)
        x = self.fc2(torch.nn.functional.gelu(self.fc1(x)))
        x = x + residual
        
        return x


class SimpleGPT(nn.Module):
    """Simple GPT model for benchmarking"""
    def __init__(self, n_layers: int = 12, d_model: int = 2048, 
                 n_heads: int = 16, d_ff: int = 8192, vocab_size: int = 50304):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            SimpleTransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_f(x)
        return self.lm_head(x)


def get_model_memory_mb(model: nn.Module) -> float:
    """Count parameter and buffer storage, including FP8 weights and scales."""
    total_bytes = sum(tensor.nbytes for tensor in chain(model.parameters(), model.buffers()))
    return total_bytes / (1024 ** 2)


def benchmark_model(
    model: nn.Module,
    input_ids: torch.Tensor,
    precision: str,
    model_params: int,
    warmup: int = 5,
    iters: int = 20
) -> tuple[BenchmarkResult, torch.Tensor]:
    """Benchmark model at given precision"""
    print(f"\nBenchmarking {precision}...")
    print(f"  Warmup: {warmup} iterations")
    
    # Warmup
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(input_ids)
    torch.cuda.synchronize()
    
    # Benchmark
    print(f"  Running: {iters} iterations")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    current_stream = torch.cuda.current_stream(input_ids.device)
    with torch.inference_mode():
        start.record(current_stream)
        for _ in range(iters - 1):
            model(input_ids)
        output = model(input_ids)
        end.record(current_stream)
    end.synchronize()
    elapsed_ms = start.elapsed_time(end)
    
    # Metrics
    avg_time_ms = elapsed_ms / iters
    if not math.isfinite(avg_time_ms) or avg_time_ms <= 0:
        raise RuntimeError(f"{precision} produced an invalid measured time: {avg_time_ms}")
    tokens = input_ids.numel()
    throughput = tokens / (avg_time_ms / 1000.0)
    memory_mb = get_model_memory_mb(model)
    return BenchmarkResult(
        precision=precision,
        time_ms=avg_time_ms,
        memory_mb=memory_mb,
        throughput_tokens_per_sec=throughput,
        model_params=model_params,
        batch_size=input_ids.shape[0],
        seq_len=input_ids.shape[1]
    ), output


def run_precision_comparison(
    batch_size: int = 4,
    seq_len: int = 2048,
    n_layers: int = 12,
    warmup: int = 5,
    iters: int = 20
) -> Dict[str, BenchmarkResult]:
    """Measure three precisions using the same model weights and token IDs."""
    if min(batch_size, seq_len, n_layers, iters) <= 0 or warmup < 0:
        raise ValueError("Batch, sequence, layer and iteration counts must be positive, and warmup nonnegative")

    device = torch.device("cuda", torch.cuda.current_device())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_SEED)
        model = SimpleGPT(n_layers=n_layers).to(device).eval()
    input_generator = torch.Generator(device=device).manual_seed(_SEED)
    input_ids = torch.randint(
        model.embed.num_embeddings, (batch_size, seq_len), device=device, generator=input_generator,
    )
    model_params = sum(parameter.numel() for parameter in model.parameters())

    with sdpa_kernel(SDPBackend.MATH):
        original_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            fp32, reference = benchmark_model(model, input_ids, "FP32", model_params, warmup, iters)
        finally:
            torch.set_float32_matmul_precision(original_precision)

        model.half()
        fp16, output = benchmark_model(model, input_ids, "FP16", model_params, warmup, iters)
        fp16.error_vs_fp32 = measure_scale_invariant_errors(output, reference, label=fp16.precision)
        _FP16_LIMITS.check(fp16.error_vs_fp32, label=fp16.precision)
        del output

        converted = convert_linear_layers_to_fp8(model, dtype=torch.float16)
        if converted != 4 * n_layers + 1:
            raise RuntimeError(f"Expected every GPT linear layer to use FP8, converted {converted}")
        fp8, output = benchmark_model(model, input_ids, "FP8 E4M3 linear", model_params, warmup, iters)
        fp8.error_vs_fp32 = measure_scale_invariant_errors(output, reference, label=fp8.precision)
        _FP8_LIMITS.check(fp8.error_vs_fp32, label=fp8.precision)
    return {"fp32": fp32, "fp16": fp16, "fp8": fp8}


def test_fp8_native() -> None:
    if not check_fp8_support():
        import pytest

        pytest.skip(_REQUIRED_FP8)

    from torch.utils._python_dispatch import TorchDispatchMode

    gemm_operands: list[tuple[torch.dtype, torch.dtype]] = []

    class ObserveScaledGemm(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._scaled_mm.default:
                gemm_operands.append((args[0].dtype, args[1].dtype))
            return func(*args, **(kwargs or {}))

    with ObserveScaledGemm():
        results = run_precision_comparison(batch_size=1, seq_len=16, n_layers=1, warmup=1, iters=1)
    assert gemm_operands == [(torch.float8_e4m3fn, torch.float8_e4m3fn)] * 10
    assert results["fp8"].error_vs_fp32 is not None
    assert results["fp8"].memory_mb < results["fp16"].memory_mb


def print_summary(results: Dict[str, BenchmarkResult]):
    """Print summary comparison"""
    if not results:
        return
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("Shared weights, token IDs, and math attention backend")
    print("FP8 forward time includes activation quantization. Weight packing precedes warmup.")
    print("="*80)
    
    print(f"\n{'Precision':<17} {'Time (ms)':<12} {'Model (MiB)':<15} {'Tokens/s':<15} {'Speedup':<10}")
    print("-"*80)
    
    for result in results.values():
        speedup = results["fp32"].time_ms / result.time_ms
        print(f"{result.precision:<17} "
              f"{result.time_ms:>10.2f}   "
              f"{result.memory_mb:>13.2f}   "
              f"{result.throughput_tokens_per_sec:>13.0f}   "
              f"{speedup:>8.2f}x")
        if result.error_vs_fp32 is not None:
            errors = result.error_vs_fp32
            print(f"  Relative L2 {errors['relative_l2']:.4%}, normalized max error {errors['normalized_max_abs']:.4%}")


def main() -> int:
    """Main benchmark"""
    import argparse
    parser = argparse.ArgumentParser(description='FP8 Quantization Benchmark')
    parser.add_argument('--batch', type=int, default=4, help='Batch size')
    parser.add_argument('--seq', type=int, default=2048, help='Sequence length')
    parser.add_argument('--layers', type=int, default=12, help='Number of layers')
    parser.add_argument('--warmup', type=int, default=5, help='Warmup iterations')
    parser.add_argument('--iters', type=int, default=20, help='Benchmark iterations')
    parser.add_argument('--output', type=str, help='Output JSON file')
    args = parser.parse_args()
    
    if not check_fp8_support():
        print(f"SKIPPED: {_REQUIRED_FP8}")
        return 3

    results = run_precision_comparison(
        batch_size=args.batch,
        seq_len=args.seq,
        n_layers=args.layers,
        warmup=args.warmup,
        iters=args.iters
    )
    
    print_summary(results)
    
    # Save results
    if args.output and results:
        with open(args.output, 'w') as f:
            json.dump({k: v.to_dict() for k, v in results.items()}, f, indent=2)
        print(f"\n[OK] Results saved to {args.output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
