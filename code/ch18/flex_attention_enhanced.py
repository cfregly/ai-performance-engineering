"""
FlexAttention with Custom Block Masks and Dynamic Shapes

Demonstrates FlexAttention patterns on Blackwell B200 and compatible CUDA GPUs:
- Sliding window + causal masking
- Variable-length sequences with dynamic shapes
- Custom attention patterns (local + sparse global)
- torch.compile integration
- Complete output checks against math SDPA for each defined mask

The example keeps Q, K, and V in CUDA memory. It does not measure CPU-GPU
interconnects or host-memory placement.
"""
import os

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from typing import Tuple

from core.benchmark.numerical_accuracy import (
    assert_low_precision_attention_accuracy,
    low_precision_attention_limits,
)
from core.utils.compile_utils import enable_tf32, compile_model

QUICK_MODE = any(
    os.getenv(flag, "0") == "1"
    for flag in ("QUICK_PROFILE", "BENCHMARK_QUICK", "RUN_ALL_CHAPTERS")
)
DEFAULT_COMPILE_MODE = "reduce-overhead" if QUICK_MODE else "default"
COMPILE_MODE = os.getenv("TORCH_COMPILE_MODE", DEFAULT_COMPILE_MODE)
COMPILE_KWARGS = {"mode": COMPILE_MODE, "dynamic": None}
DTYPE = torch.bfloat16
BASE_WARMUP = 5 if QUICK_MODE else 50
BASE_ITERS = 10 if QUICK_MODE else 200
COMPILED_WARMUP = 10 if QUICK_MODE else 100


def _is_known_compile_failure(error_text: str) -> bool:
    """Return True when the error likely stems from unsupported GPU/PTX."""
    lowered = error_text.lower()
    return (
        "ptxas" in lowered
        or "novalidchoiceserror" in lowered
        or "gpu-name" in lowered
        or "internaltorchdynamoerror" in lowered
    )


def _summarize_error_text(error_text: str, max_lines: int = 4) -> str:
    """Compress multi-line error messages for concise logging."""
    lines = [line.strip() for line in error_text.splitlines() if line.strip()]
    return " ".join(lines[:max_lines])


def configure_for_enhanced_flex_attention():
    """Configure PyTorch for Enhanced FlexAttention"""
    print("=" * 80)
    print("Enhanced FlexAttention Configuration")
    print("=" * 80)
    if QUICK_MODE:
        print(" Quick mode active (reduced sizes / iterations)")
    
    enable_tf32()
    
    # Enable all attention backends
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)  # Disable fallback
    
    # Inductor settings for best compilation
    if hasattr(torch, "_inductor"):
        cfg = torch._inductor.config
        cfg.triton.cudagraphs = True
        cfg.max_autotune = True
        cfg.max_autotune_gemm_backends = "CUTLASS,TRITON,ATEN"
        if hasattr(cfg, "aggressive_fusion"):
            cfg.aggressive_fusion = True
    
    print("Configuration complete\n")


class SlidingWindowCausalAttention(nn.Module):
    """
    Sliding window + causal masking for efficient long-context attention
    
    Benefits:
    - Reduces O(n²) to O(n*w) where w is window size
    - Causal constraint for autoregressive models
    - Reduces the number of logically allowed query-key pairs

    Timing depends on the sequence length, window, and generated kernel.
    """
    def __init__(self, window_size=2048):
        super().__init__()
        self.window_size = window_size
        
        # Pre-define mask function to avoid torch.compile issues
        def _mask_fn(b, h, q_idx, kv_idx):
            causal = q_idx >= kv_idx
            window = (q_idx - kv_idx).abs() <= window_size
            return causal & window
        
        self.mask_fn = _mask_fn
    
    def forward(self, Q, K, V):
        B, H, T, D = Q.shape
        block_mask = create_block_mask(self.mask_fn, B, H, T, T, device=Q.device)
        return flex_attention(Q, K, V, block_mask=block_mask)


class LocalGlobalAttention(nn.Module):
    """
    Hybrid local + sparse global attention
    
    Pattern:
    - Attend to local window (e.g., 512 tokens)
    - Plus sparse global tokens (every 64th token)
    
    Use case: Long documents where context is mostly local
    """
    def __init__(self, local_window=512, global_stride=64):
        super().__init__()
        self.local_window = local_window
        self.global_stride = global_stride
        
        def _mask_fn(b, h, q_idx, kv_idx):
            # Local window
            local = (q_idx - kv_idx).abs() <= local_window
            # Sparse global (every Nth token)
            global_token = (kv_idx % global_stride) == 0
            # Causal
            causal = q_idx >= kv_idx
            return causal & (local | global_token)
        
        self.mask_fn = _mask_fn
    
    def forward(self, Q, K, V):
        B, H, T, D = Q.shape
        block_mask = create_block_mask(self.mask_fn, B, H, T, T, device=Q.device)
        return flex_attention(Q, K, V, block_mask=block_mask)


class DynamicSlidingWindowAttention(nn.Module):
    """
    Variable window size per head (for multi-head attention diversity)
    
    Different heads attend to different context windows:
    - Head 0-3: Small window (256)
    - Head 4-7: Medium window (512)
    - Head 8-11: Large window (1024)
    - Head 12-15: Full context
    """
    def __init__(self, num_heads=16, base_window=256):
        super().__init__()
        self.num_heads = num_heads
        self.base_window = base_window
        
        # Compute window size per head
        self.window_sizes = []
        for h in range(num_heads):
            if h < num_heads // 4:
                w = base_window
            elif h < num_heads // 2:
                w = base_window * 2
            elif h < 3 * num_heads // 4:
                w = base_window * 4
            else:
                w = 999999  # Full attention
            self.window_sizes.append(w)

        self.register_buffer(
            "window_sizes_tensor",
            torch.tensor(self.window_sizes, dtype=torch.int32),
            persistent=False,
        )

        def _mask_fn(b, h, q_idx, kv_idx):
            # Different window per head
            window_sizes = self.window_sizes_tensor
            if window_sizes.device != q_idx.device:
                window_sizes = window_sizes.to(q_idx.device)
            if isinstance(h, torch.Tensor):
                idx = h.to(torch.long)
                window_size = torch.take(window_sizes, idx)
            else:
                window_size = window_sizes[int(h)]
            window = (q_idx - kv_idx).abs() <= window_size
            causal = q_idx >= kv_idx
            return causal & window

        self.mask_fn = _mask_fn
    
    def forward(self, Q, K, V):
        B, H, T, D = Q.shape
        block_mask = create_block_mask(self.mask_fn, B, H, T, T, device=Q.device)
        return flex_attention(Q, K, V, block_mask=block_mask)


def compile_module(module: nn.Module, label: str) -> Tuple[nn.Module, bool]:
    """Compile module with torch.compile and propagate failures."""
    try:
        module_to_compile = copy.deepcopy(module)
    except Exception:
        module_to_compile = module
    compiled = compile_model(
        module_to_compile,
        **COMPILE_KWARGS,
    )
    return compiled, True


def benchmark_attention(
    model,
    Q,
    K,
    V,
    name,
    *,
    num_warmup: int = 50,
    num_iters: int = 200,
):
    """Benchmark one mask and return its time plus the complete last timed output."""
    print(f"\nBenchmarking: {name}")
    if QUICK_MODE:
        num_warmup = min(num_warmup, BASE_WARMUP)
        num_iters = min(num_iters, BASE_ITERS)

    with torch.inference_mode():
        for _ in range(num_warmup):
            _ = model(Q, K, V)
    torch.cuda.synchronize()

    count = max(num_iters, 1)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timed_output = None
    with torch.inference_mode():
        current_stream = torch.cuda.current_stream(Q.device)
        start.record(current_stream)
        for _ in range(count):
            timed_output = model(Q, K, V)
        end.record(current_stream)
    end.synchronize()

    if timed_output is None:
        raise RuntimeError("Timed attention loop did not produce an output")

    avg_time_ms = start.elapsed_time(end) / count
    print(f"  Average time: {avg_time_ms:.2f} ms")

    used_compiled = True
    if isinstance(model, torch.nn.Module) and getattr(model, "_orig_mod", None) is None:
        used_compiled = False

    return avg_time_ms, used_compiled, timed_output


def build_dense_attention_mask(mask_fn, Q: torch.Tensor) -> torch.Tensor:
    """Materialize the exact logical mask for the independent math SDPA check."""
    batch_size, num_heads, seq_len, _head_dim = Q.shape
    batch_idx = torch.arange(batch_size, device=Q.device).view(batch_size, 1, 1, 1)
    head_idx = torch.arange(num_heads, device=Q.device).view(1, num_heads, 1, 1)
    query_idx = torch.arange(seq_len, device=Q.device).view(1, 1, seq_len, 1)
    key_idx = torch.arange(seq_len, device=Q.device).view(1, 1, 1, seq_len)
    logical_mask = mask_fn(batch_idx, head_idx, query_idx, key_idx).to(torch.bool)
    return logical_mask.expand(batch_size, num_heads, seq_len, seq_len)


def check_full_output_against_math_sdpa(
    name: str,
    actual: torch.Tensor,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    *,
    mask_fn=None,
    is_causal: bool = False,
) -> dict[str, float | int]:
    """Check every timed output element against an independent math SDPA result."""
    if mask_fn is not None and is_causal:
        raise ValueError("Use either a custom attention mask or is_causal, not both")

    dense_mask = build_dense_attention_mask(mask_fn, Q) if mask_fn is not None else None
    with torch.inference_mode(), sdpa_kernel([SDPBackend.MATH]):
        reference = F.scaled_dot_product_attention(
            Q.double(),
            K.double(),
            V.double(),
            attn_mask=dense_mask,
            is_causal=is_causal,
        ).to(actual.dtype)

    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(reference).all()):
        raise AssertionError(f"{name} produced nonfinite attention output")
    accuracy_limits = low_precision_attention_limits(actual.dtype)
    scale_errors = assert_low_precision_attention_accuracy(actual, reference)

    absolute_error = (actual.float() - reference.float()).abs()
    if dense_mask is None:
        seq_len = Q.shape[-2]
        allowed_fraction = (seq_len + 1) / (2 * seq_len) if is_causal else 1.0
    else:
        allowed_fraction = int(dense_mask.sum(dtype=torch.int64)) / dense_mask.numel()
    receipt = {
        "checked_elements": actual.numel(),
        "allowed_fraction": allowed_fraction,
        "max_abs_error": float(absolute_error.max()),
        "mean_abs_error": float(absolute_error.mean()),
        **scale_errors,
        "relative_l2_limit": accuracy_limits.relative_l2,
        "normalized_max_abs_limit": accuracy_limits.normalized_max_abs,
    }
    print(
        f"  Full-output check: PASS ({receipt['checked_elements']:,} elements, "
        f"logical allowed pairs {100 * allowed_fraction:.2f}%, "
        f"relative L2 {receipt['relative_l2']:.6g} <= "
        f"{receipt['relative_l2_limit']:.6g}, "
        f"normalized max error {receipt['normalized_max_abs']:.6g} <= "
        f"{receipt['normalized_max_abs_limit']:.6g})"
    )
    return receipt


def detect_architecture():
    """Return an architecture label and the actual CUDA device identity."""
    if not torch.cuda.is_available():
        return "cpu", 0, 0, "CUDA unavailable", -1
    
    device_index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device_index)
    device_name = props.name
    
    if props.major == 10 and props.minor == 0 and "B200" in device_name:
        arch_type = "b200"
    elif props.major == 12 and props.minor == 1 and "GB10" in device_name:
        arch_type = "gb10"
    else:
        arch_type = "other"
    return arch_type, props.major, props.minor, device_name, device_index


def main():
    """Measure and verify the defined FlexAttention patterns."""
    
    configure_for_enhanced_flex_attention()
    
    arch_type, major, minor, device_name, device_index = detect_architecture()
    if arch_type == "cpu":
        raise RuntimeError("CUDA is required for the FlexAttention example")
    print(f"CUDA device {device_index}: {device_name}")
    print("Architecture: ", end="")
    if arch_type == "gb10":
        print(f"Blackwell GB10 (SM {major}.{minor})")
    elif arch_type == "b200":
        print(f"Blackwell B200 (SM {major}.{minor})")
    else:
        print(f"Generic GPU (SM {major}.{minor})")
    print("Run scope: Q, K, V, masks, and outputs remain in CUDA memory")
    
    # Test configuration
    batch_size = 2 if QUICK_MODE else 4
    num_heads = 8 if QUICK_MODE else 16
    seq_len = 1024 if QUICK_MODE else 4096
    head_dim = 64
    
    print(f"\nTest Configuration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Num heads: {num_heads}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Head dim: {head_dim}")
    
    # Create inputs
    Q = torch.randn(batch_size, num_heads, seq_len, head_dim, device="cuda", dtype=DTYPE)
    K = torch.randn_like(Q)
    V = torch.randn_like(Q)
    bytes_per_tensor = Q.numel() * Q.element_size()
    
    print(f"  Memory per tensor: {bytes_per_tensor / 1e6:.2f} MB [{DTYPE}]")
    print(f"  Total memory: {3 * bytes_per_tensor / 1e6:.2f} MB")
    
    # Dense causal attention. This is a separate workload, not a correctness
    # baseline for the sparse masks below.
    print("\n" + "=" * 80)
    print("Dense Causal Attention (scaled_dot_product_attention)")
    print("=" * 80)
    baseline_fn = lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)
    baseline_time, _baseline_compiled, baseline_output = benchmark_attention(
        baseline_fn,
        Q,
        K,
        V,
        "Dense Causal Attention",
    )
    baseline_check = check_full_output_against_math_sdpa(
        "Dense Causal Attention",
        baseline_output,
        Q,
        K,
        V,
        is_causal=True,
    )

    results: dict[str, dict[str, object]] = {}
    results["dense_causal"] = {
        "time": baseline_time,
        "compiled": False,
        "check": baseline_check,
        "work": "dense causal mask",
    }
    
    # Test 1: Sliding Window + Causal
    print("\n" + "=" * 80)
    print("Test 1: Sliding Window + Causal (window=1024)")
    print("=" * 80)
    
    model1 = SlidingWindowCausalAttention(window_size=1024).cuda().eval()
    model1_compiled, model1_compiled_ok = compile_module(model1, "Sliding Window + Causal")
    time1, used_compiled1, output1 = benchmark_attention(
        model1_compiled,
        Q,
        K,
        V,
        "Sliding Window + Causal",
        num_warmup=COMPILED_WARMUP,
    )
    check1 = check_full_output_against_math_sdpa(
        "Sliding Window + Causal",
        output1,
        Q,
        K,
        V,
        mask_fn=model1.mask_fn,
    )
    results["sliding_window"] = {
        "time": time1,
        "compiled": model1_compiled_ok and used_compiled1,
        "check": check1,
        "work": "causal window of 1,024 tokens",
    }
    
    # Test 2: Local + Global Sparse
    print("\n" + "=" * 80)
    print("Test 2: Local + Global Sparse (local=512, global_stride=64)")
    print("=" * 80)
    
    model2 = LocalGlobalAttention(local_window=512, global_stride=64).cuda().eval()
    model2_compiled, model2_compiled_ok = compile_module(model2, "Local + Global Sparse")
    time2, used_compiled2, output2 = benchmark_attention(
        model2_compiled,
        Q,
        K,
        V,
        "Local + Global Sparse",
        num_warmup=COMPILED_WARMUP,
    )
    check2 = check_full_output_against_math_sdpa(
        "Local + Global Sparse",
        output2,
        Q,
        K,
        V,
        mask_fn=model2.mask_fn,
    )
    results["local_global"] = {
        "time": time2,
        "compiled": model2_compiled_ok and used_compiled2,
        "check": check2,
        "work": "causal local window of 512 plus every 64th key",
    }
    
    # Test 3: Dynamic per-head windows
    print("\n" + "=" * 80)
    print("Test 3: Dynamic Per-Head Windows (256/512/1024/full)")
    print("=" * 80)
    
    if QUICK_MODE:
        print("  Skipping dynamic windows benchmark in quick mode.")
        results["dynamic_windows"] = {
            "time": None,
            "compiled": False,
            "check": None,
            "work": "per-head causal windows of 256, 512, 1,024, and full context",
        }
    else:
        model3 = DynamicSlidingWindowAttention(num_heads=num_heads, base_window=256).cuda().eval()
        candidate_module, candidate_ok = compile_module(copy.deepcopy(model3).cuda().eval(), "Dynamic Windows")
        model3_compiled = candidate_module
        model3_compiled_ok = candidate_ok
        if candidate_ok:
            with torch.inference_mode():
                candidate_module(Q[:, :, :1], K[:, :, :1], V[:, :, :1])
        else:
            raise RuntimeError("SKIPPED: Dynamic windows compilation unavailable.")

        time3, used_compiled3, output3 = benchmark_attention(
            model3_compiled,
            Q,
            K,
            V,
            "Dynamic Windows",
            num_warmup=COMPILED_WARMUP,
        )
        check3 = check_full_output_against_math_sdpa(
            "Dynamic Windows",
            output3,
            Q,
            K,
            V,
            mask_fn=model3.mask_fn,
        )
        results["dynamic_windows"] = {
            "time": time3,
            "compiled": model3_compiled_ok and used_compiled3,
            "check": check3,
            "work": "per-head causal windows of 256, 512, 1,024, and full context",
        }
    
    # Results summary
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    
    print("Each row uses a different logical mask and therefore a different amount of work.")
    print("Latency ratios across rows are not same-work speedups.")

    for name, entry in results.items():
        time_ms = entry.get("time")
        compiled_ok = entry.get("compiled", False)
        check = entry.get("check")
        work = entry.get("work")
        note = "" if compiled_ok else " (eager)"
        if time_ms is None:
            print(f"{name:30s}: unavailable{note} | work: {work}")
        else:
            allowed_fraction = float(check["allowed_fraction"]) if isinstance(check, dict) else 0.0
            print(
                f"{name:30s}: {time_ms:6.2f} ms{note} | "
                f"logical allowed pairs {100 * allowed_fraction:6.2f}% | work: {work}"
            )
    
    # Run-scope reminder
    print("\n" + "=" * 80)
    print("RUN SCOPE")
    print("=" * 80)
    print(f"  Device: {device_name} (SM {major}.{minor})")
    print("  Placement: Q, K, V, masks, and outputs are CUDA-resident")
    print("  Timing: CUDA events around repeated attention calls")
    print("  Excluded: compilation, mask-reference construction, and correctness checks")
    print("  Not measured: host-memory placement, interconnect bandwidth, or transfer time")
    
    print("\n" + "=" * 80)
    print("KEY PATTERNS FOR PRODUCTION")
    print("=" * 80)
    print("1. Sliding Window + Causal:  Bounded causal history")
    print("2. Local + Global Sparse:    Local history plus strided global keys")
    print("3. Dynamic Windows:          Different causal history per head")
    print("4. Compile FlexAttention before using its fused kernel path")
    print("5. Compare timings only after accounting for each mask's different work")
    print("=" * 80)


if __name__ == "__main__":
    main()
