---
name: aisp-benchmark-workflow
description: Run, verify, compare, and refresh benchmarks in this repository using `python -m cli.aisp bench`, Tier-1 suites, validity profiles (`strict` vs `portable`), expectation files, and README refreshes. Use when diagnosing Benchmark Validation CI failures, investigating speedups or regressions, updating expectations, or running queue-managed sweeps.
---

# AISP Benchmark Workflow

Use this skill for all benchmark execution, verification, Tier-1 checks, and
expectation or README updates under `code/`.

## Core entrypoints

Run commands from `code/`:

```bash
# Discover chapters, labs, and individual targets
python -m cli.aisp bench list-targets --chapter ch01
python -m cli.aisp bench list-targets --chapter labs/flashattention4

# Run one or more targets (strict validity is the default)
python -m cli.aisp bench run --targets ch01:performance --profile minimal
python -m cli.aisp bench run --targets labs/flashattention4:flashattention4_alibi --profile none

# Verify correctness only (output tolerance, signature, jitter, fresh input)
python -m cli.aisp bench verify --targets ch01:performance

# Run canonical Tier-1 suite (captures and auto-evaluates nsys + ncu minimal metrics)
python -m cli.aisp bench run-tier1 --single-gpu --profile minimal

# Deep-dive profiler explanation from any run JSON, pair dir, .nsys-rep, or .ncu-rep
python -m cli.aisp profile explain artifacts/runs/<run_id>/results/benchmark_test_results.json --format md
python -m cli.aisp profile explain artifacts/runs/<run_id>/profiles/<pair_dir> --include-source
```

Use `--profile none` during fast kernel edit-and-verify loops (`VerifyRunner` + CUDA-Event timing), then promote to `--profile minimal` or `--profile deep_dive` plus `aisp profile explain` (or MCP `profile_explain`) whenever you need `nsys`/`ncu` bottleneck classification, baseline-vs-optimized metric deltas, or source/SASS hotspots to drive the next optimization hypothesis.

Never bypass the CLI with direct `python chXX/baseline_*.py` runs for benchmark
claims. Discoverable benchmark modules expose `get_benchmark()` and must be run
through the harness.

## Validity profiles and clock ownership

- `strict` is the default profile and is required for publishable comparisons and
  expectation updates.
- `portable` must be explicitly passed (`--validity-profile portable`). It relaxes
  only documented clock, application-clock, telemetry, and virtualization checks. It
  never bypasses missing CUDA, unsupported platforms, swap, CPU governor, cgroup, or
  foreign-process failures.
- Never lock clocks manually with `nvidia-smi`. Let the harness lock and restore
  clocks so provenance records the lock state and restores every GPU by UUID.
- Check for active GPU runners before launching a suite (`ps`, `nvidia-smi`, queue
  locks). Do not run concurrent benchmarks on the same GPU.

## Expectations and generated READMEs

- Inspect expectation drift before editing anything:
  ```bash
  python -m cli.aisp bench expectations --hardware b200 --min-speedup 1.05
  python core/analysis/analyze_expectations.py --artifacts-dir artifacts
  ```
- Only update expectations from a verified, matched-hardware, strict run (never from
  an invalid, unverified, or skewed run where mean exceeds p75/median skew limits).
- Never hand-edit generated READMEs (`code/README.md`, `ch*/README.md`, or registered
  `labs/*/README.md`). Update `code/core/scripts/refresh_readmes.py`, regenerate, and
  check parity:
  ```bash
  python -m core.scripts.refresh_readmes --write --target README.md
  python -m core.scripts.refresh_readmes --check
  ```

## Diagnose Benchmark Validation CI failures

1. Match the commit, run ID, attempt, job, and failed step. For the full CPU suite,
   open `pytest-cpu.xml` in `pytest-cpu-<run_id>-<attempt>`. If the run stopped
   before writing XML, use the verbose pytest log. The last test named in an
   interrupted run may still have been running.
2. From `code/`, reproduce each confirmed failure with
   `python -m pytest -v -ra 'tests/test_file.py::test_name[parameter]'`.
   Compare the same node on the base commit before attributing a regression.
3. Keep full collection, live test names, and the JUnit upload in CI. Report
   focused results separately from the full suite and check whether the shell,
   fallback, and benchmark audits ran after pytest.

## Pre-commit verification loop

```bash
cd code
make lint
python -m core.scripts.refresh_readmes --check
```

Report exact commands, target hardware, validity profile, and any skipped or unmeasured
checks plainly.
