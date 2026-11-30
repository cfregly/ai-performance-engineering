# Verification, Provenance, and Custody Gates

Load this reference when modifying `core/harness/`, `core/benchmark/`, launchers,
MCP async jobs, expectation writers, distributed workers, or training pipelines.

## Measured outputs and optimization truth

- Verify output from the measured invocation in full. Use a completed-work counter
  when fewer iterations could produce the same final values.
- When outputs occupy distinct slots, retain and check each slot and test an omitted
  write after the first slot. Clear reused destinations before timing and check each
  measured sample before the next can overwrite it.
- For an optional measurement hook, record the precision scopes and forward calls in
  both paths. Check that inference mode covers warmup, measured work, and the hook.
- For peer transfers, use distinct source and receive storage and test a later chunk
  copied from the wrong device. Check that the selected backend implements the fence
  on the stream being timed. Delay a peer inside one measured sample and verify the
  receiving rank's timer includes the delay. Use the device trace to count repeated
  transfers when every transfer writes identical bytes.
- Check that the named optimization actually runs in the timed path. For a
  compilation comparison, confirm the compiled callable executes and inspect the
  trace for the claimed regions.
- If graph capture is part of the claim, warm the compiled shapes before capture,
  time replay separately, and verify a failed capture cannot produce a timing for
  eager execution under the same target.
- Run the same preparation and finalization hooks during profiling. Give each hook
  its own trace range outside the range for the measured workload.
- If an optimized path can fall back on input-dependent rows, count the affected rows
  and the full work the fallback performed. Read the counts outside timing.

## Training and distributed pipelines

- Retain the parameters at the start of measurement and verify the measured updates,
  gradients, or optimizer state that the workload promises.
- Check that warmup leaves both arms with identical measured inputs. If warmup changes
  their values, restore the shared start state in place outside timing and verify
  that the warmed allocation addresses stay the same.
- Measure relative error against the baseline and challenge the policy with doubled,
  halved, and missing outputs.
- For a training pipeline, verify forward outputs and backward gradients from each
  measured schedule. Use an independent serial reference with the same loss in both
  variants. Inject a missing or corrupted transfer where the expected value is
  nonzero and validate the expected value before trusting the negative control.
- Record the NCCL settings resolved inside each worker and compare them across ranks
  and variants.

## Expectations, provenance, and retirement

- When a change invalidates a published comparison, trace the affected target through
  its expectations, README generator, and report readers. Retire superseded numbers
  until a matched rerun supplies replacement evidence.
- Exercise the normal, portable, and saved-run expectation writers and Tier-1
  promotion with mismatched measurements. Check the observed device count in the
  selected expectation file as well as the GPU model.
- For a failed distributed arm, test an absent optimized receipt, an incomplete
  receipt, and a different rank assignment on the same GPU model. Verify the
  attribution shown beside the failure and its effect on retained results.
- Check both the rank's clock device and the device of its timed tensors. Require
  measured inputs and outputs before qualifying a hardware-attributed comparison.
- When inputs, outputs, or admission semantics change, advance the comparison
  verification version. Feed a receipt from the previous contract to the report
  reader, export, and expectation writer.
- Keep older measurements available for diagnosis. Exclude them from current rankings
  when a newer run rejects the same comparison on matched hardware and validity
  settings. Check that a skip on different or unknown hardware leaves existing results
  eligible. Show a newer unattributed attempt beside the older result with its own
  status and reason, leaving the attempt's hardware attribution unknown.

## Launcher, worker, signal, and MCP custody

- Check the CLI and launcher paths that consume the evidence. Exercise a genuine
  capability skip and a hard worker failure through the real launcher, including a
  real worker failure after a skip warning. Keep failure status tied to the worker
  exit and its structured result.
- Inject receipt faults at the transport the launcher reads. Capture all measured
  outputs before teardown or a later run can replace them. Reproduce a missing
  operation after warmup when repeatedly writing the same buffer could hide lost work.
- For worker changes, check the selected factory path and merged run settings inside
  the actual child. Loading the same module name from two checkouts can expose stale
  module selection.
- When strict mode overrides a factory's execution mode, trace inherited configuration
  and enumerate the affected registered variants. Verify the strict worker launches on
  the assigned device and retain any hardware skip.
- When setup or teardown changes workload metadata, recover the work count from the
  worker's reported rates and mean time. Check explicit empty fields and older
  payloads through the normal parent transport.
- Exercise native work that hangs during teardown. Verify the configured stage limit
  reaches the parent and the worker exits. Give profiling its configured budget and
  check that lengthy provenance work leaves that budget intact.
- For distributed cancellation, wait until real workers in separate sessions have
  reported their process IDs. Exercise the deadline or interrupt, then verify the
  owned workers exited and the diagnostics were retained.
- Check startup cancellation when the caller ignores SIGTERM. A launcher can spawn a
  detached rank after the first cleanup snapshot. Check for surviving workers before
  starting a profiler queue or crediting a timeout test.
- On normal completion, test a forked child that inherits the progress pipe. The child
  must exit without running the worker's teardown or emitting another phase receipt.
  Also check a detached child whose launcher exits zero. Record any surviving process
  that belongs to the launch, including through a nested launcher, and keep the actual
  launcher exit code with the custody failure.
- Close stderr while a descendant is still running. Verify the group drains before
  device state is restored and the final receipt identifies the survivor. Compare
  process exit with the receipt after a restore warning and after an uncaught lock or
  restore error, and verify that open streams show the warning and traceback.
- Signal the child directly in a separate control. Retain its native negative status
  and check that the wrapper and its receipt report the same shell exit. Check the
  same exit convention through a registered tool and demo while keeping the raw code
  available to callers of the subprocess API.
- For a native demo, exercise signals to the build tool and to the binary separately.
  Pass a non-default workload option through the registered CLI and verify that the
  binary receives it. A fixed-workload demo should reject workload options before
  building.
- At the suite entry point, verify that a deadline preserves completed results and
  leaves later targets unstarted. Exercise forced worker exit and check the
  coordinator's restoration of application clocks and persistence by GPU UUID.
- Send a signal to the owner group during a real external restore command. Keep the
  final readback and record any cleanup diagnostics in the interrupted suite receipt,
  including when an explicit abort supersedes a deadline. Repeat through the profiler
  and end-to-end entry points with a real child in a separate session, normal profiler
  exit, a hangup, a forced cancellation, and a clock transition before checking
  restoration.
- Test timeouts through MCP and Ctrl-C through the registered tool command when those
  launch a process that owns device state. Verify that the launcher retains both
  streams and the path to any partial receipt after cleanup. Send TERM or HUP while
  Ctrl-C cleanup is in progress while keeping stdio input open, and verify that the
  server exits and saves both streams while the client waits for stdout.
- Trigger a recoverable E2E failure and wait for the watcher to start the retry. Check
  that the MCP job still owns cancellation after the first process exits. Cancel the
  live retry in one control and let it finish in another, verifying the group drains
  and the job returns the final run receipt.
- Block the watcher receipt write after cleanup. Verify the run result and original
  signal survive in both the CLI and the owning job with the write error visible. Turn
  off detached recovery in tests that only check the abort receipt. Check the job
  status for a successful first run as well as recovery after a retry.
- For a compiler option, check the selected framework's argument handling and generated
  kernel. For a tool or demo, run the registered CLI with the required inputs and
  hardware, recording a capability skip when execution cannot start.
