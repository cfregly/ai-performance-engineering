# Lab - MoE Parallelism Planner

## Summary
Analytical scenario planning tool and design playbook for multi-rack mixture-of-experts clusters: memory budgeting, NVL72 rack alignment, folded CP/EP roofline cliffs, DualPipeV scheduling, and whole-matrix ZeRO-1 Distributed Muon modeling.

All charts and tables in this directory are **analytical model outputs** (not live cluster measurements). For empirical 1-2 GPU Blackwell verification of the underlying `wgrad` roofline cliff, NVLink dual-stream EP overlap, and Muon 5-step Newton-Schulz timing, run the companion GPU pairs in [`labs/moe_cuda`](../moe_cuda/README.md).

## Frontier-1T MoE GB200 NVL72 Design Rules (Analytical Model)
Run `python -m labs.moe_parallelism.run_lab --scenario frontier_moe_gb200 --racks 16` (or `--racks 32`, `--interconnect ndr400|xdr800`, `--kv-heads 1|8`) to compare a naive imbalanced layout (`PP16 / EP24 / CP8`, `1F1B`, AdamW, flat IB sync) against a rack-aligned 2-rack replica layout (`PP6 / EP24 / CP4`, `DualPipeV`, FLOP-aware ZeRO-1 Muon, hierarchical `EP -> DP` sync) for a public 1T-class sparse MoE (`61` layers = `1` dense L0 with `I_dense=18432` + `60` MoE with `384` routed top-8 + `1` shared expert, `D=7168`, `I_moe=2048`, `16k` context, `61.40 GF/tok` exact causal useful attention FLOPs):

| Design Lever | Naive (`PP16/EP24/CP8`, `1F1B`, AdamW) | Balanced (`PP6/EP24/CP4`, `DualPipeV`, Muon) | Why It Matters |
| --- | --- | --- | --- |
| NVL72 rack alignment (`72` GPUs/rack) & PP IB duty | `5.33` fractional racks/replica (`5` cross-rack PP edges) | Exact `2.00` racks/replica (`1` cross-rack PP edge, `1.1%-2.2%` IB duty, `117.4 MB/MB`) | Keeps `EP=24` inside NVSwitch (`16` experts/GPU cuts dynamic skew variance `1.73x` vs `EP=72`, paired with periodic EPLB) |
| Folded CP (`ep % cp == 0`) & FP32 `beta=1` `dW` AI | `CP=8` -> `M_exp = 1,024` (`220.6 FLOP/B`, **HBM-bound**) | `CP=4` -> `M_exp = 2,048` (`387.5 FLOP/B`, **compute-bound**) | Eliminates the `wgrad` HBM cliff (verified live on 1x B200 in `labs/moe_cuda:moe_wgrad_cliff` at **1.55x**) |
| MQA `dK`/`dV` backward (`64:1` Q:KV) | `G=1` (`128` CTAs = `0.86` waves, `14%` SMs idle) or `G=64` (`1,342 MB`, L2 spill) | Split-head **`G=4`** (`16` Q-heads/CTA, `512` CTAs = `3.46` waves, `83.9 MB` FP32 partials <= `126 MB` L2) | Full Blackwell SM occupancy with zero atomics and `~15 us` L2 reduction (`10.49 MB` BF16 KV = `~15 us` NVLink AG) |
| Pipeline schedule & Stage-0 HBM3e (`186 GB` usable) | `1F1B` (`24%` bubble at `48` mb, exposed NVLink EP) | `DualPipeV` (`4%` bubble, `[9,10,11,11,10,10]` stages, `~146-151 GB / 186 GB` peak incl. `9.6 GB` deferred-W) | Hides NVLink EP dispatch/combine (`labs/moe_cuda:moe_ep_overlap_multigpu`, **1.21x** on 2x B200). Zero-GEMM-recompute skew valves (`>1.5x` skew): NVLink `X_disp` re-dispatch (`~40-44%` MoE act savings, `~0.65 ms/layer`) + async Grace NVLink-C2C offload (`~7.7 ms` for Chunk 0's `~5.4 GB/MB` @ `700 GB/s`) |
| Optimizer & Stage-0 non-routed sync (`3.97 B`) | AdamW (`12 B/param`), flat IB sync (`~521-558 ms` NDR / `~261-279 ms` XDR) | FLOP-aware ZeRO-1 Muon (`8 B/param`, `-33%` opt HBM) + hierarchical `EP -> DP -> EP` (`~53-55 ms` NDR / `~43 ms` XDR, **24x less IB**) | At `975.5 BF16 TFLOP/s` (live B200 `muon_ns5_microbench.py`), a single Dense-L0 FFN (`7168x18432`) takes `22.62 TFLOP` (`23.2 ms` alone). Dedicating 3 Stage-0 ranks exclusively to Dense-L0 avoids `~35.6 ms` co-placement spikes, with per-head `W_q` QK-Clip for MQA |

![Topology and Stage Balance](charts/topology_and_stage_balance.png)

![GB200 BF16 Weight-Gradient Roofline](charts/gb200_bf16_wgrad_roofline.png)

![MFU and Throughput Sensitivity](charts/mfu_step_time_sensitivity.png)

![Strict Stage-0 HBM3e, Hierarchical EP->DP Sync and Dense-L0 Muon NS5](charts/hbm_breakdown_and_overlap.png)

## Learning Goals
- Quantify memory budgets for BF16 weights, FP32 gradient accumulators, ZeRO-1 AdamW vs Muon states, and selective vs zero recompute activations.
- Check NVL72 rack alignment, static expert divisibility (`gcd(E, ep)`), and cross-rack PP edge counts.
- Model folded Context Parallelism (`ep % cp == 0`) and catch the FP32 `beta=1` `wgrad` (`dW`) roofline cliff before allocating cluster runs.
- Compare `1F1B` vs `DualPipeV` pipeline schedules and NDR 400G vs XDR 800G InfiniBand bucketed Reduce-Scatter overlap.

## Directory Layout
| Path | Description |
| --- | --- |
| `run_lab.py`, `scenarios.py`, `plan.py` | Tool entry point (`--scenario`, `--racks`, `--interconnect`, `--kv-heads`) plus scenario definitions and analytical sizing/roofline/Muon models. |
| `generate_charts.py`, `charts/*.png` | Reproducible Matplotlib generator and 4 analytical charts (topology balance, BF16 `dW` roofline, MFU sensitivity, HBM3e + DualPipeV overlap). |
| `benchmarking.py` | Optional harness-compatible wrapper for ad-hoc integration, not currently a public baseline/optimized benchmark pair. |
| `../moe_cuda/baseline_moe_wgrad_cliff.py`, `../moe_cuda/optimized_moe_wgrad_cliff.py`, `../moe_cuda/baseline_moe_ep_overlap_multigpu.py`, `../moe_cuda/optimized_moe_ep_overlap_multigpu.py`, `../moe_cuda/muon_ns5_microbench.py` | Companion empirical 1-2 GPU Blackwell benchmarks and Muon NS5 micro-timer grounding the analytical model. |

## Running the Tool
Use the tool entrypoint or the module command when you want reproducible scenario comparisons. This lab does not currently expose public baseline/optimized harness targets.
```bash
python -m labs.moe_parallelism.run_lab --scenario frontier_moe_gb200 --racks 16
python -m labs.moe_parallelism.run_lab --scenario frontier_moe_gb200 --racks 32 --interconnect ndr400
python -m labs.moe_parallelism.generate_charts
python -m cli.aisp tools moe-parallelism -- --scenario memory_budget
python -m cli.aisp tools moe-parallelism -- --scenario gpt_gb200
python -m labs.moe_parallelism.run_lab --scenario deepseek_gb200
```
- `python -m cli.aisp bench list-targets --chapter labs/moe_parallelism` intentionally returns no benchmark pairs today.
- Run the empirical Blackwell GPU counterparts via `python -m cli.aisp bench run --targets labs/moe_cuda:moe_wgrad_cliff labs/moe_cuda:moe_ep_overlap_multigpu --profile none`.

## Validation Checklist
- `python -m labs.moe_parallelism.run_lab --scenario frontier_moe_gb200 --racks 16` compares naive `PP16/EP24/CP8 1F1B` against rack-aligned `PP6/EP24/CP4 DualPipeV + Muon`.
- `python -m cli.aisp tools moe-parallelism -- --scenario memory_budget` runs a single scenario via the tool registry.
- `python -m pytest -q tests/test_moe_parallelism_frontier.py tests/test_audit_wave1_moe_planning_router.py tests/test_audit_fix_r09.py` verifies roofline, rack divisibility, DualPipeV, and Muon NS5 math.

## Notes
- This is a workflow-oriented analytical scenario and playbook lab, not a benchmark-pair lab.
- Baseline vs optimized here are analytical planning scenarios (different designs), not measured multi-rack timings.
- The first five scenarios use the 128-GPU DGX A100 sizing preset, `gpt_gb200` and `deepseek_gb200` keep their 576-GPU presets, and `frontier_moe_gb200` defaults to 16 NVL72 racks (1,152 GPUs, configurable via `--racks`).
- `scenarios.py` binds each design to its cluster/model preset and `plan.py` supplies the sizing, roofline, topology, and Muon models. EP=1 has no expert all-to-all, and network messages use the configured interconnect and rates.
