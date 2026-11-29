# Chapter 3 - System Tuning

## Summary
Captures the host-level changes-NUMA pinning, governor tweaks, container settings, and Kubernetes manifests-that keep GPU workloads fed before kernel-level optimization begins.

## Problem
Chapter 3 is where "the GPU is slow" often turns out to be a host problem. The chapter matters when CPU affinity, container defaults, or orchestration choices are quietly capping the work that later CUDA kernels can ever see.

## Baseline Path
- NUMA-unaware or scheduler-default execution
- untuned container and Kubernetes settings
- host configuration that leaves throughput on the floor before kernels even matter

## Optimized Path
- NUMA pinning and topology-aware process placement
- container and cluster settings that stop starving the GPU
- host-level tuning that is measurable through the same shared harness

## Measured Delta
The table records historical results from `artifacts/runs/20260303_163946__bench__profile_minimal_targets_20/`. These rows predate the current comparison evidence requirements.

| Target | Baseline | Optimized | Measured delta | What changed |
| --- | ---: | ---: | ---: | --- |
| `pinned_prefetch_mlp` | `4.456 ms` | `1.225 ms` | `3.64x` | pinned-memory prefetch removes blocking host staging |
| `gemm` | `0.548 ms` | `0.189 ms` | `2.90x` | comparison GEMM shows how host/runtime launch overhead caps achievable FLOP/s |
| `double_buffered_batch_provisioning` | `1.734 ms` | `1.076 ms` | `1.61x` | double-buffered provisioning overlaps batch copies with compute |

Result status: the earlier `rack_prep` expectation is retired because this revision changes its timing clock and full-device synchronization. Remeasure the repaired pair before publishing another result.

The magnitude is smaller than the headline CUDA chapters, but the lesson is important: host tuning changes are often prerequisite wins, not optional polish.
`gemm` is intentionally a comparison workload for host/runtime overhead, while `rack_prep` is the more chapter-native staged-copy example for locality-aware host preparation. Structured metrics mark `gemm` with `story.comparison_pair=1` and `story.chapter_native_exemplar=0`, and structured story metadata marks it as a supplementary comparison pair with chapter-native targets like `pageable_copy` and `rack_prep`, so downstream reports can keep that distinction explicit.

## Profiler Evidence
For this chapter, pair the harness runtime with host/GPU traces so the bottleneck story stays grounded:

```bash
python -m cli.aisp bench run --targets ch03:pinned_prefetch_mlp --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch03:gemm --profile deep_dive --single-gpu
python -m cli.aisp bench run --targets ch03:double_buffered_batch_provisioning --profile deep_dive --single-gpu
```

Expected evidence:
- `pinned_prefetch_mlp`: pinned-memory prefetch removes blocking host staging
- `gemm`: lower host overhead around the same kernel without changing the math
- `double_buffered_batch_provisioning`: double buffering reduces batch-provisioning stalls

## Repro Commands
```bash
python -m ch03.compare
python -m cli.aisp bench list-targets --chapter ch03
python -m cli.aisp bench run --targets ch03 --profile minimal
python -m ch03.power_perf_watt_tool --iterations <explicit-count> --warmup 10 --energy-counter-calibration <receipt.json>
python -m ch03.power_tuning_tool --power-limits 300,350 --iterations <explicit-count> --warmup 10 --energy-counter-calibration <300-receipt.json> --energy-counter-calibration <350-receipt.json>
```

The power tools finish input allocation and warmup before measurement. The selected
GPU's NVML cumulative energy covers only the timed GEMMs. Energy attribution also requires
an exact UUID-bound calibration receipt. The receipt records observed counter-transition
intervals and the accepted fraction of window time that may lie at the two counter
boundaries. The minimum window is
`2 * max_interval_upper_bound / boundary_fraction`.
Both the timed work and its enclosing counter window must meet that minimum.
The opening configured and enforced limit reads happen before the opening counter
read. The closing counter read happens before the closing limit reads. These
observations therefore bracket the complete attributed counter window.
The tools do not increase the iteration count or repeat a sweep. A shorter window keeps
the requested workload's output and throughput, then withholds energy and perf-per-watt.
For a multi-cap comparison, repeat `--energy-counter-calibration` once per cap. The
tool matches receipts to arms by their stable observed configured and enforced limits,
regardless of flag order. Multiple receipts require one exact match for every arm.
A single receipt remains accepted for compatibility and is reused across the sweep,
so independently valid throughput and diagnostic energy remain visible. A requested-cap
perf-per-watt comparison additionally requires `matched` calibration conditions for the
controlled UUID. Legacy, unavailable, incomplete or mismatched condition evidence keeps
that cap comparison unavailable. The uncapped tool can still report independently valid
diagnostic energy and perf-per-watt from a readable legacy receipt.
NVIDIA documents total energy as cumulative millijoules since the driver loaded, but the
[NVML energy query](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
does not define its update cadence. The separate power query may return a one-second
average on newer GPUs. Treat labeled sampled power as a diagnostic, not as counter cadence.

Create the calibration receipt under representative steady load with the read-only
module command shown below. Supply the exact full UUID and describe the workload through
`--condition`. The command records configured and enforced power limits, application
or effective clocks and persistence mode at its opening and closing boundaries. An
unavailable NVML value stays present with `status: unavailable` and a reason. The
operator-supplied context remains separate from observed state and does not establish
comparability with another run. The command validates the output directory before NVML
polling. It does not change GPU settings or impose an observation duration. It runs until
Ctrl-C, SIGTERM or SIGHUP and preserves partial raw samples for those stops and after an
NVML counter-read failure. A failed counter read is recorded separately from a cleanly
exhausted input stream and returns a nonzero status after publication. The command
prints the retained stop reason. A partial receipt from an operator or signal stop can
qualify when its counter, span and observed-condition checks pass. A receipt with a
capture or NVML read error remains available for diagnosis, but its energy is withheld.

```bash
python -m ch03.capture_energy_counter_calibration \
  --device-uuid <exact-GPU-UUID> \
  --poll-interval-seconds <caller-selected-interval> \
  --maximum-boundary-time-fraction <accepted-fraction> \
  --condition workload=<run-identity> \
  --output <new-receipt.json>
```

The command polls `nvmlDeviceGetTotalEnergyConsumption` with monotonic query
boundaries and retains the NVML driver version. It publishes the fsynced receipt
atomically without replacing an existing path. If publication fails, the command keeps
the fsynced pending receipt and prints its exact path. A SIGTERM or SIGHUP exit preserves
the receipt and returns `128 + signal number`. The loader derives the actual
observation span from the first query start through the last query finish.
Retain every timestamp and millijoule reading in `counter_samples`. A transition can happen
after its preceding poll and remain unseen until the first changed poll. For each adjacent
transition pair, the loader therefore bounds the interval from the prior transition's
preceding poll through the next transition's first changed poll. It uses the largest such
upper bound. If the receipt records `query_started_monotonic_s` and
`query_finished_monotonic_s`, the bound includes the time spent reading NVML.
The loader rejects decreasing counters, unordered timestamps, receipts with fewer
than two transitions and captures whose observation span is shorter than their own
derived minimum window. A benchmark window longer than the calibration span withholds
energy rather than extrapolating the cadence. This bound applies only to the retained
UUID, driver, workload, device settings and polling conditions. It is not a universal
device cadence. Choose
`maximum_boundary_time_fraction` from the comparison's accepted time-scope uncertainty.
Do not infer this cadence from `--sample-interval` or from NVML power samples.

```json
{
  "schema_version": 1,
  "device_uuid": "GPU-<exact UUID>",
  "operator_supplied_context": {
    "workload": "<run identity>"
  },
  "capture_metadata": {
    "nvml_driver_version": "<observed driver>",
    "stop_reason": "<Ctrl-C, signal, EOF or read-error reason>",
    "capture_error": null
  },
  "device_state_boundaries": {
    "opening": {
      "configured_power_limit_watts": {
        "status": "observed",
        "value": "<watts>",
        "source": "nvmlDeviceGetPowerManagementLimit"
      }
    },
    "closing": {
      "configured_power_limit_watts": {
        "status": "observed",
        "value": "<watts>",
        "source": "nvmlDeviceGetPowerManagementLimit"
      }
    }
  },
  "counter_samples": [
    {
      "monotonic_s": "<query-finish>",
      "query_started_monotonic_s": "<query-start>",
      "query_finished_monotonic_s": "<query-finish>",
      "energy_millijoules": "<counter>"
    }
  ],
  "maximum_boundary_time_fraction": "<accepted fraction between 0 and 1>"
}
```

Each opening and closing object includes `configured_power_limit_watts`,
`enforced_power_limit_watts`, `sm_clock_mhz`, `memory_clock_mhz` and
`persistence_mode_enabled`. Replace every placeholder with the observed value.
The loader intentionally rejects the template so it cannot become an accidental
calibration.

The benchmark compares the exact measurement driver plus the configured and enforced
limits at both measured boundaries with the calibration receipt. A new receipt with
missing, changing or mismatched conditions withholds energy. Legacy receipts without
those fields remain loadable, but the output labels their condition evidence unavailable.
The capture command prints the receipt's condition-evidence status after publication.

The output records the UUID, start and end counters, elapsed counter window, calibrated
update period, period coverage, calibration hash and labeled sampled maximum. A cap run
also records requested, configured and enforced limits. A configured-limit read-back
mismatch immediately after setting ends the run as a configuration failure. After warmup,
the tools read both configured and enforced limits at the measured start and stop. A
missing or mismatched measurement-bracket value preserves exact workload output and
throughput, plus independently qualified energy, but withholds the requested-cap
perf-per-watt attribution. A cap arm reports that attribution only when every bracketed
limit matches the request and NVML reports the
[software power-cap clock event](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlClocksEventReasons.html)
during that arm. The receipt prints the positive event sample count, total and share.
The sampled maximum remains a diagnostic because the power API
can average across a one-second interval. NVML defines the enforced limit as the effective
result of all limiters, which can differ from the configured management limit. Preserve the
pre-run cap and clock state. After Ctrl-C, verify both values returned to that state before
using any arm in a comparison. For a physical result, retain an explicitly requested
unsampled control and apply the experiment's declared observer-overhead criterion. The tools
do not add that control automatically. A cap sweep's calibration evidence must cover every
configured and enforced state used in the sweep. Use the largest retained adjacent-transition
upper bound and do not interpolate an unobserved state.

## Learning Goals

For packet paths, TCP windows, path MTU and retained packet captures, use the
[network diagnosis tool and guide](network_diagnosis.md). It collects evidence
and runs explicitly selected probes through `aisp tools network-diagnose`.

- Diagnose CPU and memory affinity issues that throttle GPU pipelines.
- Harden Docker and Kubernetes environments for sustained GPU throughput on shared clusters.
- Automate repeatable system tuning via shell scripts so lab machines stay consistent.
- Use comparison workloads like GEMM and rack-prep to quantify host/runtime overhead, locality, and launch latency.

## Directory Layout
| Path | Description |
| --- | --- |
| `baseline_pageable_copy.py`, `optimized_pageable_copy.py`, `bind_numa_affinity.py`, `numa_topology_script.sh` | Host-transfer and NUMA-adjacent helpers: the benchmark pair covers pageable-vs-pinned async copies, while the scripts handle CPU/GPU socket placement and topology inspection. |
| `baseline_rack_prep.py`, `optimized_rack_prep.py`, `grace_blackwell_topology.py` | Topology-aware staging comparison pair: baseline uses blocking pageable staging, while optimized adds affinity planning plus pinned double-buffered copy/compute overlap. |
| `baseline_pinned_prefetch_mlp.py`, `optimized_pinned_prefetch_mlp.py`, `docker_gpu_optimized.dockerfile`, `system_tuning.sh`, `gpu_setup_commands.sh` | Pinned-memory prefetch comparison pair plus host/container setup scripts that toggle persistence mode, huge pages, IRQ steering, and MIG visibility. |
| `baseline_double_buffered_batch_provisioning.py`, `optimized_double_buffered_batch_provisioning.py`, `kubernetes_mig_pod.yaml`, `kubernetes_topology_pod.yaml` | Batch-provisioning overlap pair plus Kubernetes manifests demonstrating topology-aware scheduling and MIG partitioning for multi-tenant fleets. |
| `cpu_gpu_numa_optimizations.sh`, `system_tuning.sh`, `gpu_setup_commands.sh` | Workflow scripts for aligning CPU governors, cgroup limits, persistence mode, and driver settings with the benchmark harness. |
| `baseline_gemm.py`, `optimized_gemm.py`, `train.py` | Comparison GEMM + training loops that expose host/runtime launch overhead in measurable FLOP/s without claiming a NUMA-specific kernel optimization. |
| `compare.py`, `requirements.txt`, `expectations_{hardware_key}.json` | Harness entry, Python deps, and regression thresholds. |

## Running the Benchmarks
Use the benchmark harness for quick comparisons or drive the Typer CLI when you need repeatable artifact capture.
```bash
python -m ch03.compare
python -m cli.aisp bench list-targets --chapter ch03
python -m cli.aisp bench run --targets ch03 --profile minimal
```
- Override `--profile` or `--iterations` per workload when capturing Nsight traces.
- Benchmark validity profile defaults to strict. Virtualization is warning-only; use `--validity-profile portable` for broader compatibility on hardware-limited environments.
- Expectation baselines live next to each chapter in `expectations_{hardware_key}.json`; refresh with `--update-expectations` after validating new hardware. In portable mode, add `--allow-portable-expectations-update` to write expectation files explicitly.

## Validation Checklist
- `python -m ch03.mig_mps_tool --device 0` reports the active MIG/MPS state before you change host-level scheduling policy.
- The Chapter 3 power tools report requested-cap perf-per-watt only with an exact UUID calibration receipt, adequate counter-period and calibration-span coverage, matching configured and enforced cap read-back at measured start and stop, and an observed software power-cap clock event with its positive sample share.
- `python -m ch03.compare` keeps the chapter baseline/optimized tuning pairs runnable through the shared harness.

## Notes
- `cpu_gpu_numa_optimizations.sh` is safe to rerun after every reboot; it re-applies irqbalance pinning and governor settings.
- Kubernetes manifests document the necessary annotations for NVLink/NVSwitch affinity without pointing to external repos.
- `rack_prep` accepts `--reserve N`, `--nic NAME` (repeatable) and `--apply` (root only), for example `--target-extra-arg ch03:rack_prep="--reserve 4 --nic eth0"`. The baseline records them and stays topology-unaware. A missing `--nic`, or `--apply` without root, fails the target.
