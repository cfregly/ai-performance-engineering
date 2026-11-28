# Lab - Distributed Training Playbook

## Summary
This lab covers DDP, FSDP, ZeRO-1/2/3, symmetric memory, and FlashAttention
training. Plain DDP, ZeRO-1/2/3, and symmetric-memory comparisons publish
checked outputs from their training processes. The pipeline selectors retain
their separate fail-closed advisory below. The direct FSDP and FSDP2 scripts
remain demonstrations rather than qualified eager-versus-FlashAttention pairs.

## Training process verification

The shared launcher requires a child-result contract to admit a comparison.
Plain DDP publishes complete logits and loss after training. It evaluates the
final batch and a changed input through the same trained weights to check the
forward wrapper. Verification of optimizer updates needs its own reference.
ZeRO-2 uses a dedicated result adapter.

The ZeRO-1 and ZeRO-3 public selectors use one fixed full-size workload. It has
seven width-10,000 linear layers separated by GELUs, a batch of 16 rows per
rank, eager FP32 math with TF32 disabled, fused AdamW at learning rate 1e-4,
the input-derived target `y = 0.25 * x`, gradient clipping at 1.0, one warmup
update, and 100 measured updates. The ZeRO-1 candidate changes replicated
AdamW state ownership to `ZeroRedundancyOptimizer`. The ZeRO-3 candidate
changes replicated DDP to FSDP `FULL_SHARD`. The paired data, model,
optimizer math, and timing boundary otherwise stay fixed.

Each ZeRO-1/3 child publishes the complete actual final input, target,
prediction, and loss for every rank. A separately instantiated dense replay
reproduces every rank's batches and checks measured losses, every model
parameter, and every AdamW state tensor at `rtol=1e-5, atol=1e-6`. Exact input
and target identity plus a finite nonzero prediction response are separate
requirements. Full state is checked inside the child rather than serialized
as a smaller substitute for the timed model.

Timing reports the slowest rank's complete measured update interval. The
retained B200 launcher pass verified all four ZeRO-1/3 targets, but none met
the unchanged 1.05x speed goal. Single-GPU ZeRO-1 measured 1.000x and ZeRO-3
measured 0.697x. The two-rank results were 0.818x and 0.478x respectively.
The single-GPU targets are correctness controls, not evidence of distributed
sharding or memory savings. These results support the numerical contracts but
do not support a speedup claim.

## Symmetric-memory transport

The two symmetric-memory selectors use two ranks. They train the same seeded
model with the same inputs, normalized squared loss, and optimizer updates.
Only the parameter broadcast transport changes. The result includes complete
outputs and compares them with an independent NCCL replay. Reported step time
uses the training interval of the slowest rank.

## Pipeline schedules

The direct pipeline scripts keep their schedule and microbatch settings. Each
tested arm matched its independent sequential replay of the same microbatch
schedule. The paired schedules produced different FP32 training results,
including with TF32 disabled. The public selectors withhold speed comparisons
until there is an accepted numerical bound for those differences.

## Training runtime prerequisites
The Hugging Face examples need `datasets` and `accelerate` in the Python
environment that launches the workers. The optimized FlashAttention training
paths use the **FlashAttention-2** distribution and its public `flash_attn`
APIs. A FlashAttention-4 namespace import alone does not satisfy that
requirement. Keep these environments separate when their packages overlap;
installing a training dependency must not replace another workload's PyTorch
or attention runtime.

Check the selected training interpreter before launching:

```bash
python -c 'import torch, datasets, accelerate; from flash_attn import flash_attn_func, flash_attn_varlen_func; print(torch.__version__, torch.version.cuda)'
```

The September 2026 direct B200 pass exercised all 61 discovered training
variants (27 one-rank and 34 two-rank runs) with Torch 2.9.1+cu130 and the
matching FlashAttention 2.8.3 CUDA 13/Torch 2.9/CXX11 ABI wheel. All scripts
exited successfully; this does not make their generic wrappers qualified
benchmarks. See the [dated validation checkpoint](../../../docs/reviews/2026-09-06-codebase-repair-checkpoint.md)
for the source identity, retained failures and execution limits. Direct
`torchrun` commands work without Slurm.

## DDP accumulation
In the optimized DDP and FlashAttention DDP entrypoints, `--steps` caps consumed
microbatches, up to the available data. `--grad-accum` groups them into optimizer
updates. A final partial group uses its actual size and still updates the model;
for example, `--steps 3 --grad-accum 2` performs two optimizer updates. Both
forward and backward stay inside the same gradient synchronization context.

The plain optimized multi-GPU DDP path also accepts the explicit
`--overlap-optimizer` experiment. It updates fused AdamW parameter buckets on a
dedicated CUDA stream after each DDP all-reduce. The synchronous optimizer stays
the default. The opt-in requires exactly two ranks, `--grad-accum 1`, and no
`--compile`; requesting it outside that scope fails before model construction.
The paired baseline remains synchronous. A three-update exact gate matched all
parameters and AdamW state. The retained two-B200, full-epoch, two-seed A/B/B/A
screen matched complete inputs, logits, and losses, while training-loop speedup
was `1.023626x` geometric mean. Whole-process ratios were mixed, so this is a
scoped loop result rather than an end-to-end speedup claim.

The DDP result transport retains all four full output/reference mappings.
After full reference checks, byte-identical references share serialized tensor
storage; distinct values, including signed zeros, keep their own storage. The
1 GiB per-rank file limit remains enforced. This avoids redundant full-logit
files without reducing the batch, output coverage, or accuracy requirements.

The public two-B200 three-update comparison passes full input/output checks
with this transport. Its short-run ratio is 0.929x, so it is a correctness
integration check, not a new speedup claim. The synchronous path remains the
default. See the [retained result](../../../docs/reviews/2026-09-08-b200-remaining-followthrough.md#ddp-public-integration-bounded-full-output-transport).

The DDP FlashAttention and gradient-compression direct pairs use one explicit
model, dataset, sampler, and training seed. Direct execution defaults to 1337.
An opted-in child-result launch keeps the harness seed instead. The fallback
corpus and sample order are therefore repeatable across paired entrypoints.
The DDP FlashAttention baseline also uses the candidate's AdamW betas and
weight decay. Its optimizer remains unfused, while the candidate retains the
fused implementation. These controls remove unrelated input and optimizer
hyperparameter changes. They do not provide a child-result contract by
themselves.

For this target, the harness maps `--iterations 3` to child `--steps 3`; the
fixed `--grad-accum 1` therefore performs three optimizer updates per rank. Run
the public integration check with:

```bash
python -m cli.aisp bench run --targets labs/train_distributed:ddp_multigpu \
  --launch-via torchrun --nproc-per-node 2 --iterations 3 --warmup 0 \
  --profile none --validity-profile portable \
  --target-extra-arg 'labs/train_distributed:ddp_multigpu=--overlap-optimizer'
```

## FSDP training semantics
In the FSDP and FSDP2 entrypoints, `--steps` counts optimizer updates. Each
update consumes `--grad-accum` full per-rank microbatches, continuing into
another data epoch when necessary. For example, `--steps 3 --grad-accum 2`
consumes six microbatches and performs three updates. Empty per-rank loaders fail
explicitly.

Packed and synthetic labels already contain the next token at each input
position. The shared training helper computes cross-entropy against these
targets directly, avoiding a second causal shift inside the model. Direct runs
seed model initialization and data order with 42; harness-owned seeds are
preserved. Synthetic data uses a separate generator so data creation does not
change model initialization.

Model weights use BF16 while rotary-position frequency buffers stay in FP32.
Device placement preserves those buffer dtypes, and FSDP1's mixed-precision
policy also keeps buffers in FP32. Rounding inverse frequencies to BF16 before
the rotary calculation introduces position-dependent errors that grow with
sequence length.

The FSDP and FSDP2 entrypoints report synchronized milliseconds per optimizer
update on rank 0, using the slowest rank's complete training interval. This
includes data loading, transfers, forward, backward, optimizer updates, and
training logging; it excludes model startup and teardown. The optimized paths
retain their FlashAttention, resharding, FP8, and fused AdamW behavior where
supported.

For reproducible FlashAttention 2 training checks, explicitly set
`FLASH_ATTENTION_DETERMINISTIC=1` for both compared runs. A fixed model/data seed
alone does not make the default FlashAttention backward pass bitwise repeatable.
Keep this setting consistent across compared runs and record it with timings.
Matching an independent model with the same attention backend does not establish
bitwise equality with eager attention or an application-level accuracy budget.
These direct-run diagnostics do not enable the generic wrapper's child-result
verification for either FSDP family; the wrappers remain fail-closed until they
publish actual trained outputs and an independent reference.

## Problem
Distributed training has too many "optimized" labels that mean different things. This lab is here to keep DDP compression, pipeline schedules, and symmetric-memory training as separate benchmarked choices so you can see what actually helps on the current stack.

## ZeRO comparison validity
The ZeRO-2 named pair uses a shared seven-linear-layer GELU model, FP32 model parameters, BF16 CUDA autocast, identical rank-specific inputs, accumulation, AdamW settings, clipping, one warmup update and the same measured training loop. The optional communication payload is BF16 in both variants. The optimized path shards optimizer state and uses reduce-scatter/all-gather to restore complete gradients; it does not overlap optimizer updates or keep gradients sharded through the optimizer step.

The original single baseline used ReLU and executed two training runs, while its optimized peer used GELU and one run. Other precision, clipping and timing differences also invalidated that comparison. Historical ZeRO timings are not accepted evidence for the repaired pair. The generic torchrun wrapper's small signature model has been withdrawn because it did not verify child-process training. Acceptance requires the separate full training tests, including actual two-GPU NCCL/BF16 checks, before any new speed or memory claim.

Inner training throughput counts batch rows as samples, not hidden-vector elements as tokens. Harness process-wall timing includes startup and warmup and must remain labeled separately.

## Baseline Path
- conservative DDP, pipeline, and symmetric-memory paths
- useful for correctness and topology sanity
- enough communication overhead to make overlap/compression visible

## Optimized Path
- overlap-aware pipeline schedules
- compression-aware DDP variants
- symmetric-memory parameter broadcasts and sharding examples

## Historical Delta (not requalified by this audit)
Stored historical results from `artifacts/runs/20260302_full_strict_chapter_lab_singlegpu_v2/`; this audit does not requalify their original verification or timing contracts:

| Target | Baseline | Optimized | Measured delta |
| --- | ---: | ---: | ---: |
| `ddp_compression` | `1135.768 ms` | `408.656 ms` (`powersgd`) | `2.78x` |
| `pipeline_1f1b` | `159.060 ms` | `105.125 ms` | `1.51x` |
| `pipeline_dualpipe` | `154.106 ms` | `105.111 ms` | `1.47x` |
| `symmem_training` | `177.269 ms` | `167.167 ms` | `1.06x` |

These records remain available for lineage. Fresh source, workload, actual-output and timing evidence is required before repeating their performance claims; generic wrapper metadata is not child-training evidence.

FSDP2 wrapper execution is also unavailable until actual child training is verified. Future FSDP2 qualification must distinguish single-GPU behavior from real multi-GPU sharding; old labels do not certify either.

## Profiler workflow status
```bash
python -m cli.aisp profile torch --help
python -m cli.aisp bench run --help
```

These commands inspect options. Use an allocated target and keep the profiler
capture tied to the same workload and source as its verification result.

## Repro Commands
```bash
python -m cli.aisp bench list-targets --chapter labs/train_distributed
python -m pytest -q tests/test_audit_wave1_zero2_parity.py tests/test_audit_wave1_torchrun_verification.py
```

## Learning Goals
- Benchmark standard DDP vs optimized overlap-aware variants.
- Exercise FSDP and ZeRO strategies with shared helper utilities.
- Validate symmetric-memory training modes that pool NVLink bandwidth.
- Reuse launcher utilities (torchrun) with consistent configuration.

## Grouping Pipeline Transfers

Chapter 4's [pipeline helper](../../ch04/pipeline_parallel_common.py) already
uses `batch_isend_irecv` for opposing neighbor transfers. It drains completion
requests before buffers are reused. Preserve activation/gradient order for each
peer and match counts and dtypes. The
[NCCL group guide](../../ch04/nccl_groups.md) maps this pattern to native groups.

Group transfers that are ready at the same schedule step. A later microbatch's
payload may depend on an earlier receive, so grouping a whole pipeline schedule
is not a safe substitute for those dependencies. The
[common halo-exchange lab](../multi_gpu_communication/README.md) isolates the
additional stream/event work needed for overlap. Use that simpler workload to
understand the cost before adding scheduling and buffer-lifetime complexity to
training. The wrapper verification limits above still apply.

## Directory Layout
| Path | Description |
| --- | --- |
| `baseline_ddp.py`, `optimized_ddp.py`, `baseline_ddp_flash.py`, `optimized_ddp_flash.py`, `baseline_ddp_multigpu.py`, `optimized_ddp_multigpu.py`, `baseline_ddp_flash_multigpu.py`, `optimized_ddp_flash_multigpu.py`, `baseline_ddp_compression_multigpu_int8.py`, `optimized_ddp_compression_multigpu_int8.py`, `baseline_ddp_compression_multigpu_powersgd.py`, `optimized_ddp_compression_multigpu_powersgd.py`, `ddp.py` | DDP workloads including flash-attention and compression variants (single + multi GPU). |
| `baseline_fsdp.py`, `optimized_fsdp.py`, `baseline_fsdp_multigpu.py`, `optimized_fsdp_multigpu.py`, `baseline_fsdp2.py`, `optimized_fsdp2.py`, `baseline_fsdp2_multigpu.py`, `optimized_fsdp2_multigpu.py`, `train_fsdp.py`, `train_fsdp2.py` | FSDP/FSDP2 scripts that demonstrate shard-by-shard memory savings. |
| `baseline_pipeline_1f1b.py`, `optimized_pipeline_1f1b.py`, `baseline_pipeline_gpipe.py`, `optimized_pipeline_gpipe.py`, `baseline_pipeline_dualpipe.py`, `optimized_pipeline_dualpipe.py`, `baseline_pipeline_dualpipev.py`, `optimized_pipeline_dualpipev.py`, `baseline_pipeline_1f1b_multigpu.py`, `optimized_pipeline_1f1b_multigpu.py`, `baseline_pipeline_gpipe_multigpu.py`, `optimized_pipeline_gpipe_multigpu.py`, `baseline_pipeline_1f1b_to_gpipe_multigpu.py`, `optimized_pipeline_1f1b_to_gpipe_multigpu.py`, `baseline_pipeline_gpipe_to_dualpipe_multigpu.py`, `optimized_pipeline_gpipe_to_dualpipe_multigpu.py`, `baseline_pipeline_gpipe_to_dualpipev_multigpu.py`, `optimized_pipeline_gpipe_to_dualpipev_multigpu.py`, `baseline_pipeline_dualpipe_multigpu.py`, `optimized_pipeline_dualpipe_multigpu.py`, `baseline_pipeline_dualpipev_multigpu.py`, `optimized_pipeline_dualpipev_multigpu.py`, `pipeline_*.py` | Pipeline parallelism schedules (single GPU simulations + multi-GPU execution). |
| `baseline_symmem_training.py`, `optimized_symmem_training.py`, `baseline_symmem_training_multigpu.py`, `optimized_symmem_training_multigpu.py` | Symmetric-memory strategies for optimizer state replication. |
| `baseline_zero1.py`, `baseline_zero2.py`, `baseline_zero3.py`, `optimized_zero1.py`, `optimized_zero2.py`, `optimized_zero3.py`, `baseline_zero1_multigpu.py`, `baseline_zero2_multigpu.py`, `baseline_zero3_multigpu.py`, `optimized_zero1_multigpu.py`, `optimized_zero2_multigpu.py`, `optimized_zero3_multigpu.py`, `zero1.py`, `zero2.py`, `zero3.py` | ZeRO implementations (1/2/3) plus helpers for parameter partitioning. |
| `training_utils/`, `utils.py`, `__init__.py` | Shared launch utilities, argument parsing, and harness exports. |

## Discovery and local validation
Run from code/. These commands inspect metadata and exercise local contracts; they do not launch a qualified training benchmark.
```bash
python -m cli.aisp bench list-targets --chapter labs/train_distributed
python -m cli.aisp bench run --help
python -m pytest -q tests/test_audit_wave1_zero2_parity.py tests/test_audit_wave1_torchrun_verification.py
```
- Selectors without a child-result contract stop before benchmark execution.
- Canonical or publish-grade GPU results require bare metal. A virtualized current-host rerun requires explicit user approval, locked clocks, recorded provenance and a non-canonical label.

## Validation Checklist
- From `code/`, run `python -m pytest -q tests/test_audit_wave1_zero2_parity.py tests/test_audit_wave1_zero2_single.py tests/test_audit_wave1_zero2.py` for the local source/CPU checks; CUDA skips remain unverified.
- Actual two-GPU training checks are in `tests/test_audit_wave1_zero2_parity_cuda.py`. Run only with an allocated compatible CUDA/NCCL target; local CPU passes do not qualify sharding, streams, memory savings or performance.
- Use `python -m cli.aisp bench list-targets --chapter labs/train_distributed` to inspect registered workload names before selecting a run. A successful launch alone does not verify child training.

## Notes
- Inspect `python -m cli.aisp bench run --help` and `training_utils/torchrun_harness.py` for the supported launcher configuration; use the allocated topology and preserve launcher arguments with results.
- FSDP and FSDP2 wrappers select `labs/train_distributed/data/tinystories_packed_seq1024.jsonl` and `labs/train_distributed/data/tinyllama_config.json`. FSDP selects 22 layers for single-GPU and 12 for multi-GPU; FSDP2 selects eight layers, per-rank microbatch size two, and accumulation two. Override direct-run inputs with `AISP_TINYSTORIES_PACKED_PATH`, `AISP_TINYSTORIES_LOCAL_PATH`, `AISP_TINYSTORIES_CONFIG_PATH`, or `AISP_TINYSTORIES_LAYERS`.
- Scale up by increasing `AISP_TINYSTORIES_LAYERS` or swapping to a larger config and pairing it with a packed dataset that matches the new sequence length.
- Set `AISP_FSDP_DISABLE_FP8=1` to keep the minimal BF16 path; unset it when you want to exercise the FP8 conversion on larger workloads.
- The generic `fsdp2` wrapper retains metadata but rejects harness execution. Direct script execution is not a substitute for a child-result contract or multi-GPU correctness evidence.
