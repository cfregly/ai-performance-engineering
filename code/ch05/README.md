# Chapter 5 - Storage and IO Optimization

## Summary
Focuses on feeding GPUs efficiently: tune DataLoader workers, vectorize preprocessing, overlap IO with compute, and adopt GPUDirect Storage when NVMe traffic becomes the bottleneck.

## Problem
Chapter 5 exists because GPUs do not care how elegant a kernel is if the input path is late. The useful question is which storage and preprocessing changes actually turn an IO-bound workload into a compute-bound one.

## Baseline Path
- CPU-heavy preprocessing and unvectorized parsing
- storage paths that serialize work on the host
- dataloading behavior that leaves visible GPU idle time

## Optimized Path
- vectorized preprocessing and overlap between IO and compute
- tuned worker/prefetch settings
- GPUDirect Storage or cleaner staging paths where the platform supports them

## Measured Delta
The table records historical results from `artifacts/runs/20260303_163946__bench__profile_minimal_targets_20/`. These rows predate the current comparison evidence requirements.

| Target | Baseline | Optimized | Measured delta | What changed |
| --- | ---: | ---: | ---: | --- |
| `vectorization` | `3.861 ms` | `0.053 ms` | `72.64x` | Python-heavy preprocessing becomes vectorized |

Result status: the earlier `storage_cpu` result is retired because this revision changes its measured workload and verification contract. Remeasure the repaired pair before publishing another result.

The headline win here is often preprocessing, not raw storage hardware. The `ai` pair now stays in the chapter as an informational overlap/control demo instead of a canonical speedup claim.

## Profiler Evidence
Use deep-dive runs to distinguish host-side preprocessing waste from actual storage limits:

```bash
python -m cli.aisp bench run --targets ch05:vectorization --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch05:storage_cpu --profile deep_dive --single-gpu
```

The expected evidence is:
- `vectorization`: dramatically less CPU time in preprocessing
- `storage_cpu`: host copy and device-transfer costs with the source in the page cache
- `ai`: useful as an overlap/control trace, but no longer treated as a canonical speed target

## Repro Commands
```bash
python -m ch05.compare
python -m cli.aisp bench list-targets --chapter ch05
python -m cli.aisp bench run --targets ch05 --profile minimal
python -m ch05.gpudirect_storage_example
python -m ch05.gds_cufile_minimal /tmp/gds_test_file.bin 1048576 --generate
```

## Learning Goals
- Detect IO stalls via harness metrics and restructure pipelines to keep GPUs busy.
- Tune PyTorch DataLoader knobs (workers, prefetch, pinned memory) for large-batch training.
- Evaluate GPUDirect Storage paths vs traditional CPU-mediated reads.
- Benchmark remote storage and distributed data reading strategies.

## Directory Layout
| Path | Description |
| --- | --- |
| `baseline_storage_cpu.py`, `optimized_storage_cpu.py` | Page-cache reads of the same NumPy tensor, with pageable staging in one arm and memory mapping plus reusable pinned staging in the other. |
| `baseline_vectorization.py`, `optimized_vectorization.py` | Vectorized parsing and memory-map examples that remove Python loops from preprocessing. |
| `baseline_ai.py`, `optimized_ai.py`, `storage_io_optimization.py` | LLM-style token pipelines showcasing overlapping compute with streaming reads and prefetch. `ai` is kept as an informational overlap/control demo. |
| `baseline_host_staged_reduction.py`, `optimized_host_staged_reduction.py` | Host-staged and on-device sums with a shared FP64 reference checked after timing. |
| `baseline_distributed_multigpu.py`, `optimized_distributed_multigpu.py` | Actual multi-GPU reduction baseline (CPU staging) vs GPU-side reduce_add. |
| `gds_cufile_minimal.py` | GPUDirect Storage capability probe for the selected mount. |
| `gpudirect_storage_example.py` | In-memory data loader with warm workers, verified access order, and optional CUDA transfers. |
| `compare.py`, `requirements.txt`, `expectations_{hardware_key}.json` | Harness entrypoint plus expectation baselines for spotting regressions. |

## Running the Benchmarks
Use the benchmark harness for quick comparisons or drive the Typer CLI when you need repeatable artifact capture.
```bash
python -m ch05.compare
python -m cli.aisp bench list-targets --chapter ch05
python -m cli.aisp bench run --targets ch05 --profile minimal
```
- Override `--profile` or `--iterations` per workload when capturing Nsight traces.
- Benchmark validity profile defaults to strict. Virtualization is warning-only; use `--validity-profile portable` for broader compatibility on hardware-limited environments.
- Expectation baselines live next to each chapter in `expectations_{hardware_key}.json`; refresh with `--update-expectations` after validating new hardware. In portable mode, add `--allow-portable-expectations-update` to write expectation files explicitly.

## Validation Checklist
- `python -m cli.aisp bench run --targets ch05:storage_cpu --profile minimal` verifies full device delivery and the sum for the same cached file in both arms.
- `python -m ch05.gpudirect_storage_example` uses the same tensors for both access orders and checks every measured row and label.
- `python -m ch05.gds_cufile_minimal /tmp/gds_test_file.bin 1048576 --generate` checks the selected mount and reports `SKIPPED:` when direct GDS is unavailable.
- `python -m ch05.compare` remains useful for inspecting the `ai` overlap/control demo. The current canonical performance claim comes from `vectorization`. Remeasure `storage_cpu` before publishing a replacement result.

## Notes
- The RLE pair expands 256-element runs into the same 1,048,576 values. The CPU path uses the encoded run lengths. The GPU path specializes for that fixed length and times data already on the device. Verification checks every value.
- GPUDirect scripts no longer publish host-mediated fallback numbers under the cuFile/GDS names; unsupported hosts receive explicit `SKIPPED:` diagnostics instead.
- `requirements.txt` captures the limited extra deps (like `lmdb`) needed for the dataset shims.
