"""Compare accuracy across different precision modes (FP32, FP16, BF16, FP8)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List


PERPLEXITY_EVAL_MODULE = "ch16.perplexity_eval"
PRECISION_REQUESTS = {
    "fp32": ("float32", "none"),
    "fp16": ("float16", "none"),
    "bf16": ("bfloat16", "none"),
    "fp8": ("float16", "auto"),
}


class PrecisionEvaluationError(RuntimeError):
    """A requested precision evaluation did not complete successfully."""


def _build_perplexity_command(
    dataset: Path,
    dtype: str,
    fp8_mode: str,
    seq_len: int,
    stride: int,
    seed: int,
    output_json: Path,
) -> List[str]:
    return [
        sys.executable,
        "-m",
        PERPLEXITY_EVAL_MODULE,
        str(dataset),
        "--seq-len", str(seq_len),
        "--stride", str(stride),
        "--seed", str(seed),
        "--dtype", dtype,
        "--fp8-mode", fp8_mode,
        "--output-json", str(output_json),
    ]


def run_perplexity_eval(
    dataset: Path,
    dtype: str,
    fp8_mode: str = "none",
    seq_len: int = 512,
    stride: int = 256,
    seed: int = 0,
) -> Dict[str, object]:
    """Run perplexity evaluation with specified precision.
    
    Returns metrics dict with perplexity, avg_loss, etc.
    """
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        output_json = Path(f.name)
    output_json.unlink()

    try:
        cmd = _build_perplexity_command(
            dataset,
            dtype,
            fp8_mode,
            seq_len,
            stride,
            seed,
            output_json,
        )
        
        print(f"  Running evaluation: dtype={dtype}, fp8_mode={fp8_mode}")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            details = [
                f"Perplexity evaluation failed for dtype={dtype}, fp8_mode={fp8_mode}",
                f"child exit code: {result.returncode}",
            ]
            if result.stdout.strip():
                details.append(f"child stdout:\n{result.stdout.rstrip()}")
            if result.stderr.strip():
                details.append(f"child stderr:\n{result.stderr.rstrip()}")
            raise PrecisionEvaluationError("\n".join(details))

        if not output_json.exists():
            raise PrecisionEvaluationError(
                f"Perplexity evaluation for dtype={dtype}, fp8_mode={fp8_mode} "
                "completed without writing its metrics file"
            )

        try:
            metrics = json.loads(output_json.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise PrecisionEvaluationError(
                f"Perplexity evaluation for dtype={dtype}, fp8_mode={fp8_mode} "
                f"wrote unreadable metrics: {exc}"
            ) from exc
        if not isinstance(metrics, dict):
            raise PrecisionEvaluationError(
                f"Perplexity evaluation for dtype={dtype}, fp8_mode={fp8_mode} "
                "did not write a JSON object"
            )
        return metrics
    finally:
        if output_json.exists():
            output_json.unlink()


def compare_precisions(
    dataset: Path,
    precisions: List[str],
    seq_len: int = 512,
    stride: int = 256,
    seed: int = 0,
) -> Dict[str, Dict[str, object]]:
    """Compare perplexity across different precision modes."""

    results: Dict[str, Dict[str, object]] = {}
    comparison_receipt: Dict[str, object] | None = None
    
    for precision in precisions:
        print(f"\nEvaluating {precision}...")
        
        try:
            dtype, fp8_mode = PRECISION_REQUESTS[precision]
        except KeyError as exc:
            raise ValueError(f"Unknown precision: {precision}") from exc
        
        metrics = run_perplexity_eval(dataset, dtype, fp8_mode, seq_len, stride, seed)

        required_receipt = {
            "dataset_path": metrics.get("dataset_path"),
            "dataset_sha256": metrics.get("dataset_sha256"),
            "input_token_count": metrics.get("input_token_count"),
            "tokens_evaluated": metrics.get("tokens_evaluated"),
            "sequence_length": metrics.get("sequence_length"),
            "stride": metrics.get("stride"),
            "seed": metrics.get("seed"),
            "workload": metrics.get("workload"),
        }
        missing = [name for name, value in required_receipt.items() if value is None]
        if missing:
            raise PrecisionEvaluationError(
                f"{precision} child receipt lacks required fields: {', '.join(missing)}"
            )
        if (
            metrics.get("dtype") != dtype
            or metrics.get("fp8_mode_requested") != fp8_mode
            or metrics.get("fp8_mode_effective") is None
        ):
            raise PrecisionEvaluationError(
                f"{precision} child receipt does not match its requested precision"
            )
        if required_receipt["seed"] != seed:
            raise PrecisionEvaluationError(
                f"{precision} child used seed {required_receipt['seed']!r}, expected {seed}"
            )
        if comparison_receipt is None:
            comparison_receipt = required_receipt
        elif required_receipt != comparison_receipt:
            differences = [
                name
                for name in required_receipt
                if required_receipt[name] != comparison_receipt[name]
            ]
            raise PrecisionEvaluationError(
                f"{precision} child changed the comparison workload fields: "
                + ", ".join(differences)
            )
        
        if metrics:
            results[precision] = metrics
            print(f"  Perplexity: {metrics.get('perplexity', 'N/A'):.3f}")
            print(f"  Avg Loss: {metrics.get('avg_loss', 'N/A'):.4f}")
            print(
                "  Effective FP8 mode: "
                f"{metrics.get('fp8_mode_effective', metrics.get('fp8_mode_requested', 'unknown'))}"
            )
            print(f"  Seed: {metrics['seed']}")
    
    return results


def generate_comparison_report(
    results: Dict[str, Dict[str, object]],
    dataset_name: str,
    output_path: Path
) -> None:
    """Generate a markdown report comparing precision modes."""
    
    if not results:
        print("No results to generate report")
        return
    
    lines = []
    lines.append("# Precision Accuracy Comparison\n")
    lines.append(f"\n**Dataset**: `{dataset_name}`\n")
    first_metrics = next(iter(results.values()))
    lines.append(f"\n**Dataset SHA-256**: `{first_metrics.get('dataset_sha256', 'unknown')}`\n")
    lines.append(f"\n**Seed**: `{first_metrics.get('seed', 'unknown')}`\n")
    lines.append(f"\n**Input Token Count**: `{first_metrics.get('input_token_count', 'unknown')}`\n")
    lines.append(f"\n## Results\n")
    lines.append("\n| Precision | Effective FP8 Mode | Perplexity | Avg Loss | Tokens Evaluated |\n")
    lines.append("|-----------|--------------------|------------|----------|------------------|\n")
    
    # Sort by precision (fp32 first as baseline)
    precision_order = ["fp32", "fp16", "bf16", "fp8"]
    sorted_precisions = [p for p in precision_order if p in results]
    
    baseline_perplexity = None
    if "fp16" in results:
        baseline_perplexity = results["fp16"].get("perplexity")
    
    for precision in sorted_precisions:
        metrics = results[precision]
        perplexity = metrics.get("perplexity", float('nan'))
        avg_loss = metrics.get("avg_loss", float('nan'))
        tokens = metrics.get("tokens_evaluated", 0)
        fp8_mode = metrics.get(
            "fp8_mode_effective",
            metrics.get("fp8_mode_requested", "unknown"),
        )

        lines.append(
            f"| {precision.upper()} | {fp8_mode} | {perplexity:.3f} | "
            f"{avg_loss:.4f} | {tokens:,} |\n"
        )
    
    # Add analysis section
    lines.append("\n## Analysis\n")
    
    if "fp16" in results and "fp8" in results:
        fp16_ppl = results["fp16"].get("perplexity", float('nan'))
        fp8_ppl = results["fp8"].get("perplexity", float('nan'))
        
        if fp16_ppl > 0 and fp8_ppl > 0:
            delta = ((fp8_ppl - fp16_ppl) / fp16_ppl) * 100
            lines.append(f"\n### FP16 vs FP8\n")
            lines.append(f"- FP16 perplexity: {fp16_ppl:.3f}\n")
            lines.append(f"- FP8 perplexity: {fp8_ppl:.3f}\n")
            lines.append(f"- Delta: {delta:+.2f}%\n")
            
            if abs(delta) < 1:
                lines.append(f"- **Status**: [OK] Negligible accuracy impact (<1%)\n")
            elif abs(delta) < 5:
                lines.append(f"- **Status**: WARNING: Small accuracy impact (<5%)\n")
            elif abs(delta) < 10:
                lines.append(f"- **Status**: WARNING: Moderate accuracy impact (<10%)\n")
            else:
                lines.append(f"- **Status**: 🚨 Significant accuracy impact (>10%)\n")
    
    if "fp16" in results and "bf16" in results:
        fp16_ppl = results["fp16"].get("perplexity", float('nan'))
        bf16_ppl = results["bf16"].get("perplexity", float('nan'))
        
        if fp16_ppl > 0 and bf16_ppl > 0:
            delta = ((bf16_ppl - fp16_ppl) / fp16_ppl) * 100
            lines.append(f"\n### FP16 vs BF16\n")
            lines.append(f"- FP16 perplexity: {fp16_ppl:.3f}\n")
            lines.append(f"- BF16 perplexity: {bf16_ppl:.3f}\n")
            lines.append(f"- Delta: {delta:+.2f}%\n")
    
    lines.append("\n## Recommendations\n")
    lines.append("\n")
    lines.append("- **FP16**: Standard baseline for inference\n")
    lines.append("- **BF16**: Better for training, similar inference accuracy\n")
    lines.append("- **FP8**: Use when accuracy delta is acceptable and performance gain is significant\n")
    lines.append("\n")
    lines.append("Always validate accuracy on your specific workload before deploying FP8.\n")
    
    report = "".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report)
    print(f"\n[OK] Report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare accuracy across precision modes"
    )
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Path to tokenized evaluation dataset")
    parser.add_argument("--precisions", nargs='+',
                        default=["fp16", "bf16", "fp8"],
                        choices=["fp32", "fp16", "bf16", "fp8"],
                        help="Precision modes to compare")
    parser.add_argument("--seq-len", type=int, default=512,
                        help="Sequence length for evaluation")
    parser.add_argument("--stride", type=int, default=256,
                        help="Stride between evaluation windows")
    parser.add_argument("--seed", type=int, default=0,
                        help="Shared demonstration-model seed for every precision")
    parser.add_argument("--output", type=Path,
                        default=Path("precision_comparison.md"),
                        help="Output file for comparison report")
    parser.add_argument("--output-json", type=Path,
                        help="Optional JSON output for metrics")
    args = parser.parse_args()
    
    if not args.dataset.exists():
        print(f"Error: Dataset not found: {args.dataset}")
        return 1
    
    print("=" * 80)
    print("Precision Accuracy Comparison")
    print("=" * 80)
    print(f"\nDataset: {args.dataset}")
    print(f"Precisions: {', '.join(args.precisions)}")
    print(f"Sequence length: {args.seq_len}")
    print(f"Stride: {args.stride}")
    print(f"Seed: {args.seed}")
    
    try:
        results = compare_precisions(
            args.dataset,
            args.precisions,
            args.seq_len,
            args.stride,
            args.seed,
        )
    except (OSError, PrecisionEvaluationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    
    if not results:
        print("\nERROR: No results collected")
        return 1
    
    # Generate report
    generate_comparison_report(
        results,
        args.dataset.name,
        args.output
    )
    
    # Optionally save JSON
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2))
        print(f"[OK] JSON metrics saved to: {args.output_json}")
    
    print("\n" + "=" * 80)
    print("Comparison complete!")
    print("=" * 80)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

