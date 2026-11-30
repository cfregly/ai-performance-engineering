"""Standalone 5-step Newton-Schulz (NS5) Distributed Muon verification & Blackwell micro-timer.

Verifies whole-matrix quintic 5-step Newton-Schulz orthogonalization on 2D expert
matrices (default 2048 x 7168 in BF16), checks orthogonality convergence, and
measures single-GPU timing + achieved BF16 TFLOP/s against exact analytical FLOPs
5 * (4 * m^2 * n + 2 * m^3) so multi-rack ZeRO-1 Muon overhead can be grounded
in real Blackwell measurements.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch

from labs.moe_parallelism.plan import compute_newton_schulz_5_flops

MUON_A = 3.4445
MUON_B = -4.7750
MUON_C = 2.0315


@dataclass(frozen=True)
class MuonNs5TimingResult:
    device: str
    shape: tuple[int, int]
    num_matrices: int
    avg_ms_total: float
    avg_ms_per_matrix: float
    flops_per_matrix: float
    achieved_tflops: float
    mean_gram_diag: float
    gram_offdiag_rms: float


def newton_schulz_5_bf16(grad: torch.Tensor, *, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Run whole-matrix 5-step quintic Newton-Schulz orthogonalization on a 2D or 3D batch."""
    if grad.ndim not in (2, 3):
        raise ValueError("grad must be 2D [m, n] or 3D [B, m, n]")
    transposed = grad.shape[-2] > grad.shape[-1]
    x = grad.transpose(-2, -1) if transposed else grad
    x = x.to(torch.bfloat16)
    norm = x.float().norm(dim=(-2, -1), keepdim=True).clamp(min=eps).to(x.dtype)
    x = x / norm

    for _ in range(steps):
        a = x @ x.transpose(-2, -1)
        b = MUON_B * a + MUON_C * (a @ a)
        x = MUON_A * x + (b @ x)

    return x.transpose(-2, -1) if transposed else x


def check_orthogonality(ortho: torch.Tensor) -> tuple[float, float]:
    """Return (mean diagonal, off-diagonal RMS) of X @ X^T on the smaller dimension."""
    mat = ortho[0] if ortho.ndim == 3 else ortho
    if mat.shape[0] > mat.shape[1]:
        mat = mat.transpose(0, 1)
    gram = mat.float() @ mat.float().transpose(0, 1)
    m = gram.shape[0]
    diag = gram.diagonal()
    eye = torch.eye(m, device=gram.device, dtype=gram.dtype)
    off = gram * (1.0 - eye)
    off_rms = float(torch.sqrt((off * off).sum() / max(m * (m - 1), 1)).item())
    return float(diag.mean().item()), off_rms


def benchmark_muon_ns5(
    *,
    rows: int = 2048,
    cols: int = 7168,
    num_matrices: int = 16,
    warmup: int = 5,
    iters: int = 20,
    device: str | None = None,
    seed: int = 42,
) -> MuonNs5TimingResult:
    """Measure whole-matrix 5-step Newton-Schulz orthogonalization on CUDA or CPU."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mats = torch.randn(num_matrices, rows, cols, generator=gen, dtype=torch.bfloat16).to(dev)

    with torch.inference_mode():
        for _ in range(warmup):
            out = newton_schulz_5_bf16(mats)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                out = newton_schulz_5_bf16(mats)
            end.record()
            torch.cuda.synchronize(dev)
            elapsed_ms = float(start.elapsed_time(end)) / iters
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                out = newton_schulz_5_bf16(mats)
            elapsed_ms = (time.perf_counter() - t0) * 1e3 / iters

        mean_diag, off_rms = check_orthogonality(out)

    flops_one = compute_newton_schulz_5_flops(rows, cols)
    total_flops = flops_one * num_matrices
    achieved_tflops = (total_flops / (elapsed_ms * 1e-3)) / 1e12 if elapsed_ms > 0 else 0.0

    return MuonNs5TimingResult(
        device=str(dev),
        shape=(rows, cols),
        num_matrices=num_matrices,
        avg_ms_total=elapsed_ms,
        avg_ms_per_matrix=elapsed_ms / max(num_matrices, 1),
        flops_per_matrix=flops_one,
        achieved_tflops=achieved_tflops,
        mean_gram_diag=mean_diag,
        gram_offdiag_rms=off_rms,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="5-step Newton-Schulz (NS5) Distributed Muon micro-timer.")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=7168)
    parser.add_argument("--num-matrices", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    res = benchmark_muon_ns5(
        rows=args.rows,
        cols=args.cols,
        num_matrices=args.num_matrices,
        warmup=args.warmup,
        iters=args.iters,
        device=args.device,
    )
    print(f"Device: {res.device} | Shape: {res.shape[0]}x{res.shape[1]} x {res.num_matrices} matrices")
    print(f"Analytical NS5 FLOPs/matrix: {res.flops_per_matrix / 1e12:.4f} TFLOP")
    print(
        f"Measured: {res.avg_ms_total:.3f} ms total ({res.avg_ms_per_matrix:.3f} ms/matrix) | "
        f"Achieved: {res.achieved_tflops:.1f} BF16 TFLOP/s"
    )
    print(
        f"Orthogonality check (X @ X^T): mean_diag={res.mean_gram_diag:.4f}, "
        f"offdiag_rms={res.gram_offdiag_rms:.5f}"
    )
    # Scale to a 1T-class MoE (60 MoE layers x 384 experts x 3 matrices = 69,120 routed matrices)
    routed_total = 60 * 384 * 3
    for gpus in (1152, 2304):
        per_gpu = routed_total / gpus
        proj_ms = per_gpu * res.avg_ms_per_matrix
        print(f"Projected 1T MoE routed NS5 at {gpus:,} GPUs ({per_gpu:.1f} mats/GPU): {proj_ms:.2f} ms/step")


if __name__ == "__main__":
    main()
