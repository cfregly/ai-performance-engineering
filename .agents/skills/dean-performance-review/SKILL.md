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
general principles to this repository; it does not treat those examples as proof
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

- the primary KPI and workload shape;
- whether the code runs during setup, once per batch, once per request, once per
  token, once per rank, or once per element;
- rough counts for bytes moved, allocations, launches, synchronizations, boundary
  crossings, and remote/storage operations;
- the expected dominant cost and the largest plausible improvement.

Use current measurements for operation costs when available. Treat published
latency tables as intuition, not constants for the active host.

### 2. Establish a trustworthy baseline

Choose the smallest representative layer from
`code/docs/benchmark_methodology.md`: micro, component, or end to end. Freeze the
workload with `code/templates/benchmark_workload_spec.yaml` and capture a baseline
with the repo harness or triage bundle.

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
python scripts/linting/check_benchmarks.py
```

Static findings are triage inputs. An allowlist is valid only when the flagged work
is the behavior the benchmark intentionally measures.

### 3. Profile before choosing the edit

Start with the highest-level profile that can locate the cost, then narrow with NCU,
Nsight Systems, allocation profiles, hardware counters, or a focused microbenchmark.
If the profile is flat:

1. inspect loops high in the call stack;
2. look for structural work repeated at API boundaries;
3. inspect allocation count and cache/memory traffic;
4. replace overly general operations with the narrow operation actually needed;
5. consider several independently verified small wins rather than inventing one
   large speculative rewrite.

### 4. Rank candidates in this order

1. **Algorithm and work avoided:** improve asymptotic behavior; add a common-case
   fast path; precompute, defer, specialize, or cache; hoist invariant work out of
   loops; remove hot-path logging and eager stats.
2. **API shape:** batch operations to amortize Python, RPC, process, launch, or lock
   crossings; accept views when ownership is not transferred; let callers pass
   preallocated buffers or already-known metadata.
3. **Representation and locality:** compact hot state; separate hot and cold data;
   prefer contiguous/batched storage; use arrays or bitsets for dense integer
   domains; choose layouts that reduce HBM, cache-line, and transaction waste.
4. **Allocation and copying:** preallocate, reserve, reuse scratch state, avoid
   unnecessary materialization, and transfer ownership instead of copying when the
   language/runtime contract permits it.
5. **Parallelism and synchronization:** batch parallel work, overlap independent
   work, amortize locks, shorten critical sections, shard contention, and check for
   false sharing or needless context switches. Confirm that bandwidth or occupancy
   headroom exists before adding parallelism.
6. **Generated code and compilation:** keep common fast paths small; move rare slow
   paths out of line; avoid needless specialization, graph variants, template/code
   generation, or compilation cache fragmentation.

Prefer the highest item supported by the profile. Do not jump to a lower-level
micro-optimization while a higher-level structural cost dominates.

### 5. Map the principles to this repository

- **Python:** avoid per-iteration Python containers, formatting, logging, regexes,
  repeated attribute/config parsing, subprocesses, and file/network I/O unless they
  are the declared workload.
- **PyTorch:** create tensors and random inputs in `setup()` where semantics allow;
  reuse output/scratch buffers; avoid `.item()`, `.cpu()`, `.numpy()`, `.tolist()`,
  and device transfers in a GPU timed path; keep compile and graph capture outside
  steady-state replay measurements.
- **CUDA/Triton:** inspect launch count, occupancy, memory transactions, divergence,
  register pressure, synchronization, and code variants. Do not infer a kernel win
  from host timing alone.
- **Distributed:** batch collectives or control-plane calls where semantics allow;
  measure per-rank tails; distinguish useful overlap from hidden synchronization;
  never generalize the source document's single-binary claims into a distributed
  result without distributed evidence.

### 6. Implement one reversible hypothesis

Keep the public interface stable when possible. Put specialized representation or
layout changes behind a narrow module boundary. Add or update:

- correctness tests;
- a regression test for the mechanism;
- the representative benchmark or profiler path;
- structured metrics/provenance that expose the claimed mechanism.

### 7. Verify and report

Run the focused tests, syntax/import validation, the static benchmark linter, and a
real repo invocation when feasible. Verify output from the measured invocation
in full. Use a completed-work counter when fewer iterations could produce the
same final values. When outputs occupy distinct slots, retain and check each
slot and test an omitted write after the first slot. Clear reused destinations
before timing and check each measured sample before the next can overwrite it.
For an optional measurement hook, record the precision scopes and forward calls
in both paths. Check that inference mode covers warmup, measured work, and the
hook itself.
For peer transfers, use distinct source and receive storage and test a later
chunk copied from the wrong device. Check that the selected backend implements
the fence on the stream being timed. Delay a peer inside one measured sample
and verify the receiving rank's timer includes the delay. Use the device trace
to count repeated transfers when every transfer writes identical bytes.

After integrating review fixes, run the blocking repository lint and verify the
generated READMEs before sealing the source for the next review.

Check the CLI and launcher paths that consume the evidence. Exercise a genuine
capability skip and a hard worker failure through the real launcher. Inject
receipt faults at the transport the launcher reads. Capture all measured outputs
before teardown or a later run can replace them.

Check that the named optimization actually runs in the timed path. For a
compilation comparison, confirm the compiled callable executes and inspect the
trace for the claimed regions. If graph capture is part of the claim, warm the
compiled shapes before capture, time replay separately, and verify a failed
capture cannot produce a timing for eager execution under the same target.
Run the same preparation and finalization hooks during profiling. Give each
hook its own trace range outside the range for the measured workload.
If an optimized path can fall back on input-dependent rows, count the affected
rows and the full work the fallback performed. Read the counts outside timing.

For training, retain the parameters at the start of measurement and verify the
measured updates, gradients or optimizer state that the workload promises.
Check that warmup leaves both arms with identical measured inputs. If warmup
changes their values, restore the shared start state in place outside timing and
verify that the warmed allocation addresses stay the same.
Measure relative error against the baseline and challenge the policy with
doubled, halved and missing outputs.

Use the assigned GPUs. Check their UUIDs against the scheduler allocation before
launching and isolate performance runs, profiling, and clock changes from other
work. For performance claims, use repeated interleaved control and candidate runs
under locked clocks and report their distributions.

When a change invalidates a published comparison, trace the affected target through
its expectations, README generator, and report readers. Retire superseded numbers
until a matched rerun supplies replacement evidence.
Exercise the normal, portable, and saved-run expectation writers and Tier-1
promotion with mismatched measurements. Check the observed device count in the
selected expectation file as well as the GPU model.
For a failed distributed arm, test an absent optimized receipt, an incomplete
receipt, and a different rank assignment on the same GPU model. Verify the
attribution shown beside the failure and its effect on retained results.
Check both the rank's clock device and the device of its timed tensors. Require
measured inputs and outputs before qualifying a hardware-attributed comparison.

When inputs, outputs, or admission semantics change, advance the comparison
verification version. Feed a receipt from the previous contract to the report
reader, export, and expectation writer. Keep older measurements available for
diagnosis. Exclude them from current rankings when a newer run rejects the same
comparison on matched hardware and validity settings. Check that a skip on
different or unknown hardware leaves existing results eligible. Show a newer
unattributed attempt beside the older result with its own status and reason.
Leave the attempt's hardware attribution unknown.

In the normal launcher, test a known capability skip and a real worker failure
after a skip warning. Keep failure status tied to the worker exit and its
structured result. Reproduce a missing operation after warmup when repeatedly
writing the same buffer could hide lost work.

For worker changes, check the selected factory path and merged run settings
inside the actual child. Loading the same module name from two checkouts can
expose stale module selection.
When strict mode overrides a factory's execution mode, trace inherited
configuration and enumerate the affected registered variants. Verify the
strict worker launches on the assigned device and retain any hardware skip.
When setup or teardown changes workload metadata, recover the work count from
the worker's reported rates and mean time. Check explicit empty fields and older
payloads through the normal parent transport.
Exercise native work that hangs during teardown. Verify the configured stage
limit reaches the parent and the worker exits. Give profiling its configured
budget and check that lengthy provenance work leaves that budget intact.
For distributed cancellation, wait until real workers in separate sessions have
reported their process IDs. Exercise the deadline or interrupt, then verify the
owned workers exited and the diagnostics were retained.
Check startup cancellation when the caller ignores SIGTERM. A launcher can
spawn a detached rank after the first cleanup snapshot. Check for surviving
workers before starting a profiler queue or crediting a timeout test.
On normal completion, test a forked child that inherits the progress pipe.
The child must exit without running the worker's teardown or emitting
another phase receipt. Also check a detached child whose launcher exits zero.
Record any surviving process that belongs to the launch, including through a
nested launcher. Keep the actual launcher exit code with the custody failure.
Close stderr while a descendant is still running. Verify the group drains
before device state is restored and the final receipt identifies the survivor.
Compare process exit with the receipt after a restore warning and after an
uncaught lock or restore error. Verify that open streams show the warning
and traceback.
Signal the child directly in a separate control. Retain its native negative
status and check that the wrapper and its receipt report the same shell exit.
Check the same exit convention through a registered tool and demo. Keep the
raw code available to callers of the subprocess API.
For a native demo, exercise signals to the build tool and to the binary
separately.
Pass a non-default workload option through the registered CLI and verify that
the binary receives it. A fixed-workload demo should reject workload options
before building.
At the suite entry point, verify that a deadline preserves completed results
and leaves later targets unstarted. Exercise forced worker exit and check the
coordinator's restoration of application clocks and persistence by GPU UUID.
Send a signal to the owner group during a real external restore command. Keep
the final readback and record any cleanup diagnostics in the interrupted
suite receipt, including when an explicit abort supersedes a deadline.
Repeat through the profiler and end-to-end entry points. Include a real child
in a separate session, normal profiler exit, a hangup, a forced cancellation, and a
clock transition before checking restoration.
Test timeouts through MCP and Ctrl-C through the registered tool command
when those launch a process that owns device state. Verify that the launcher
retains both streams and the path to any partial receipt after cleanup.
Send TERM or HUP while Ctrl-C cleanup is in progress. Keep the stdio input
open and verify that the server exits and saves both streams while the
client waits for stdout.
Trigger a recoverable E2E failure and wait for the watcher to start the retry.
Check that the MCP job still owns cancellation after the first process exits.
Cancel the live retry in one control and let it finish in another. Check
that the group drains and the job returns the final run receipt.
Block the watcher receipt write after cleanup. Verify the run result and the
original signal survive in both the CLI and the owning job, with the write
error visible. Turn off detached recovery in tests that only check the abort
receipt. Check the job status for a successful first run as well as recovery
after a retry.

For a training pipeline, verify forward outputs and backward gradients from
each measured schedule. Use an independent serial reference with the same loss
in both variants. Inject a missing or corrupted transfer where the expected
value is nonzero. Validate the expected value before trusting the negative
control. Record the NCCL settings resolved inside each worker and compare them
across ranks and variants.

For a compiler option, check the selected framework's argument handling and
generated kernel. For a tool or demo, run the registered CLI with the required
inputs and hardware. Record a capability skip when execution cannot start.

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
