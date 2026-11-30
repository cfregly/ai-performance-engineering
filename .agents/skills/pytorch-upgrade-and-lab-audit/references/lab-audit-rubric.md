# Lab Concept and Correctness Audit Rubric

Use this rubric when auditing chapter or lab benchmark pairs under `code/labs/` during a stack upgrade or repository review.

## Per-lab checklist

Check every discovered target in each lab against these six gates:

1. **Concept fidelity**: The optimized arm implements the actual optimization named by the lab (fusion, quantization, overlap, graph capture, routing, or scheduling) rather than shrinking batch/sequence dimensions, dropping layers, caching setup outputs, or falling back silently to eager execution.
2. **Workload equivalence**: Both `baseline` and `optimized` run identical logical shapes, dtypes (unless precision reduction is the stated optimization), iteration work, and starting weights/state after warmup.
3. **Harness seeding**: Input generation respects the harness verification seed (`resolve_verification_input_seed()` or caller RNG state) rather than overwriting it with a hardcoded `torch.manual_seed(42)` inside helpers.
4. **Discriminating tolerances**: `(rtol, atol)` rejects all-zero and half-scale outputs while accommodating genuine numerical drift for FP16, BF16, FP8, or NVFP4. Verify quantized tolerances against measured baseline-vs-optimized error on target hardware.
5. **Clean capability skips**: Missing hardware features, multi-GPU counts, or optional extensions raise `RuntimeError("SKIPPED: <reason>")` with the exact `SKIPPED:` prefix so the harness records a skip instead of a silent fallback or spurious failure.
6. **Clean timed region**: `benchmark_fn()` avoids `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, allocations, compilation, and graph capture unless the lab specifically measures host sync or compilation overhead.

## Standalone pin discovery checklist

When upgrading PyTorch or CUDA versions, grep for all three forms across the entire repo:

```bash
git grep -n "2\.13\.0"
git grep -n "2\\\\.13\\\\.0"
git grep -n "cu128\|cu129\|cu130"
```

Pay special attention to:
- Per-lab `requirements.txt`, `pyproject.toml`, `Makefile`, and `README.md` files under `code/labs/*/`
- Escaped regex version assertions inside `tests/test_*.py` (easy to miss with a plain substring grep)
- Hardware-specific runner scripts that parse `torch.__version__` or assert exact wheel tags

## Duplicate vs distinct mechanism triage

When two labs expose similarly named targets (for example `labs/kv_cache_compression:kv_cache_nvfp4` and `labs/decode_optimization:decode_fp4`), inspect both implementations before removing either:

- **Keep both** when they isolate different subsystems or mechanisms (such as standalone KV-cache tensor quantize/dequantize bandwidth vs full decode-loop FP4 GEMM/attention integration). Document the distinction clearly if readers could confuse them.
- **Consolidate** only when two targets execute the same timed workload, verify the same tensors, and teach the same bottleneck with no distinct mechanism.
