---
name: dean-performance-review
description: Evidence-first performance review and optimization workflow adapted from Jeff Dean and Sanjay Ghemawat's Performance Hints for this PyTorch, CUDA, Triton, and distributed benchmark repository. Use for hot-path reviews, latency or throughput regressions, optimization proposals, benchmark design, and performance-sensitive APIs.
---

# Dean/Ghemawat performance review

Use this skill when the request involves performance-sensitive code, a slow path,
an optimization, a benchmark pair, or a performance-oriented API or data structure.
Read `code/AGENTS.md` before changing files under `code/`.

The source is Jeff Dean and Sanjay Ghemawat's
[Performance Hints](https://abseil.io/fast/hints.html). Their document focuses on
single-binary performance and uses mostly C++ examples. This skill adapts the
general principles to this repository without treating those examples as proof
for Python, GPU, distributed, or ML-runtime changes.

## Required posture

- Prefer a faster design at authoring time when it does not materially hurt clarity.
- Measure or estimate before accepting extra complexity. Static review identifies
  hypotheses, not measured wins.
- Preserve the workload, correctness policy, hardware/runtime context, and one
  variable under test across control and candidate runs.
- Optimize the user-visible critical path. Do not move work outside the timer and
  call that an end-to-end win.
- Keep setup, warmup, steady state, and teardown costs separate and named.
- Do not publish a speedup without the repo's clock, provenance, profiler, repeat,
  and correctness gates.

## Workflow

### 1. Define the path and cost model

Fill or update `code/templates/performance_intake.yaml`.

Record:

- the primary KPI and workload shape
- whether the code runs during setup, once per batch, once per request, once per
  token, once per rank, or once per element
- rough counts for bytes moved, allocations, launches, synchronizations, boundary
  crossings, and remote or storage operations
- the expected dominant cost and the largest plausible improvement

Use current measurements for operation costs when available. Treat published
latency tables as intuition, not constants for the active host.

### 2. Establish a trustworthy baseline

Choose the smallest representative layer from
`code/docs/benchmark_methodology.md`: micro, component, or end to end. Freeze the
workload with `code/templates/benchmark_workload_spec.yaml` and capture a baseline
with the repo harness or triage bundle. For multi-iteration autonomous optimization
campaigns, follow `code/docs/autoresearch_campaigns.md` and `core.harness.execution_audit`.

For a benchmark pair, identify what each arm consumes and produces in the measured
invocation. Check actual logical inputs, including shape, dtype, values, and
precision. Confirm that the timed samples cover every advertised shape and
request slot. Slots may have the same shape with different inputs, scales, or
destinations. On multi-GPU paths, distinguish sources in every copied chunk
and include completion on every participating device in the measured boundary.
Record the devices that actually supply and receive the verified tensors in each
arm. Match the measured hardware and validity profile before comparing runs.

For an energy-efficiency claim, use energy from the devices doing the measured
work. Place the energy counter reads around the same synchronized work as the
timer. Exclude setup, compilation, warmup, other variants, and idle devices.
Require an exact UUID-bound calibration receipt taken under the retained driver,
workload, device settings and polling conditions. Record the counter boundary,
the derived minimum window and the calibration observation span. The retained
span must cover the window it qualifies. Withhold energy when the measured window
is too short or exceeds that span. Do not extend the workload automatically or
promote one capture to a universal device cadence.

For a requested-cap comparison, a configured read-back mismatch immediately
after setting ends the run as a configuration failure. At the measured start
and stop, require both the configured and enforced limits to match the request.
Record the positive sample count and share for the software power-cap event,
not only whether any sample was positive. A later measurement-bracket mismatch
or missing cap event leaves the requested-cap efficiency comparison empty.
Keep exact workload output and throughput, plus energy that remains independently
qualified. Preserve an explicitly requested unsampled control.

For a cross-precision efficiency comparison, retain one common accuracy reference
outside the timed work or label each efficiency value with its narrower verified
scope. Same-precision eager-versus-compiled agreement does not qualify an
accuracy-ranked comparison between precision modes.

For benchmark classes, run the static hot-path checks as part of the normal linter:

```bash
cd code
python -m core.scripts.linting.check_benchmarks --include-unpaired --fail-on-warnings
```

Static findings are triage inputs. An allowlist is valid only when the flagged work
is the behavior the benchmark intentionally measures.

### 3. Profile before choosing the edit

Start with the highest-level profile that can locate the cost, then narrow with NCU,
Nsight Systems, allocation profiles, hardware counters, or a focused microbenchmark.
If the profile is flat:

1. inspect loops high in the call stack
2. look for structural work repeated at API boundaries
3. inspect allocation count and cache or memory traffic
4. replace overly general operations with the narrow operation actually needed
5. consider several independently verified small wins rather than inventing one
   large speculative rewrite

### 4. Rank candidates in this order

1. **Algorithm and work avoided:** improve asymptotic behavior, add a common-case
   fast path, precompute, defer, specialize, or cache invariant work, hoist work
   out of loops, and remove hot-path logging and eager stats.
2. **API shape:** batch operations to amortize Python, RPC, process, launch, or lock
   crossings, accept views when ownership is not transferred, and let callers pass
   preallocated buffers or already-known metadata.
3. **Representation and locality:** compact hot state, separate hot and cold data,
   prefer contiguous or batched storage, use arrays or bitsets for dense integer
   domains, and choose layouts that reduce HBM, cache-line, and transaction waste.
4. **Allocation and copying:** preallocate, reserve, reuse scratch state, avoid
   unnecessary materialization, and transfer ownership instead of copying when the
   language or runtime contract permits it.
5. **Parallelism and synchronization:** batch parallel work, overlap independent
   work, amortize locks, shorten critical sections, shard contention, and check for
   false sharing or needless context switches. Confirm that bandwidth or occupancy
   headroom exists before adding parallelism.
6. **Generated code and compilation:** keep common fast paths small, move rare slow
   paths out of line, and avoid needless specialization, graph variants, template or
   code generation, or compilation cache fragmentation.

Prefer the highest item supported by the profile. Do not jump to a lower-level
micro-optimization while a higher-level structural cost dominates.

### 5. Map the principles to this repository

- **Python:** avoid per-iteration Python containers, formatting, logging, regexes,
  repeated attribute or config parsing, subprocesses, and file or network I/O unless
  they are the declared workload.
- **PyTorch:** create tensors and random inputs in `setup()` where semantics allow,
  reuse output and scratch buffers, avoid `.item()`, `.cpu()`, `.numpy()`, `.tolist()`,
  and device transfers in a GPU timed path, and keep compile and graph capture
  outside steady-state replay measurements.
- **CUDA/Triton:** inspect launch count, occupancy, memory transactions, divergence,
  register pressure, synchronization, and code variants. Do not infer a kernel win
  from host timing alone.
- **Distributed:** batch collectives or control-plane calls where semantics allow,
  measure per-rank tails, distinguish useful overlap from hidden synchronization,
  and never generalize the source document's single-binary claims into a distributed
  result without distributed evidence.

### 6. Implement one reversible hypothesis

Keep the public interface stable when possible. Put specialized representation or
layout changes behind a narrow module boundary. Add or update:

- correctness tests
- a regression test for the mechanism
- the representative benchmark or profiler path
- structured metrics and provenance that expose the claimed mechanism

### 7. Verify and report

Run the focused tests, syntax and import validation, the static benchmark linter,
and a real repo invocation when feasible. Verify output from the measured invocation
in full, check that the named optimization runs inside the timed path, and confirm
that warmup leaves both arms with identical measured inputs.

After integrating review fixes, run the blocking repository lint and verify the
generated READMEs before sealing the source for the next review.

Use the assigned GPUs. Check their UUIDs against the scheduler allocation before
launching and isolate performance runs, profiling, and clock changes from other
work. For performance claims, use repeated interleaved control and candidate runs
under locked clocks and report their distributions.

For harness, launcher, worker custody, signal handling, expectation invalidation,
training-pipeline, and distributed verification checklists, read
[references/verification-and-custody-gates.md](references/verification-and-custody-gates.md).

Report these fields:

- `Path`: exact hot path and invocation frequency.
- `Baseline`: artifact and metric distribution.
- `Cost model`: dominant operations and expected ceiling.
- `Evidence`: profiler counters or trace locations.
- `Change`: one mechanism, including complexity or API tradeoff.
- `Result`: measured delta with correctness and variance gates.
- `Boundary`: what remains unmeasured or what the result does not prove.

If target hardware is unavailable, report the code and static checks as verified but
the performance effect as unmeasured.
