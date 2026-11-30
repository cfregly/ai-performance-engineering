# Lab - MoE Parallelism Planner

## Summary
Analytical scenario planning tool and design playbook for multi-rack mixture-of-experts clusters: memory budgeting, NVL72 rack alignment, folded CP/EP roofline cliffs, DualPipeV scheduling, and whole-matrix ZeRO-1 Distributed Muon modeling.

All charts and tables in this directory are **analytical model outputs** (not live cluster measurements). For empirical 1-2 GPU Blackwell verification of the underlying `wgrad` roofline cliff, NVLink dual-stream EP overlap, and Muon 5-step Newton-Schulz timing, run the companion GPU pairs in [`labs/moe_cuda`](../moe_cuda/README.md).

## Frontier-1T MoE GB200 NVL72 Design Rules (Analytical Model)
Run `python -m labs.moe_parallelism.run_lab --scenario frontier_moe_gb200 --racks 16` (or `--racks 32`, `--interconnect ndr400|xdr800`, `--kv-heads 1|8`) to compare a naive imbalanced layout (`PP16 / EP24 / CP8`, `1F1B`, AdamW, exposed DP) against a rack-aligned 2-rack replica layout (`PP6 / EP24 / CP4`, `DualPipeV`, ZeRO-1 Muon, bucketed backward Reduce-Scatter) for a public 1T-class sparse MoE (`61` layers = `1` dense + `60` MoE, `384` routed top-8 + `1` shared expert, `D=7168`, `I_moe=2048`, `16k` context):

| Design Lever | Naive (`PP16/EP24/CP8`, `1F1B`, AdamW) | Balanced (`PP6/EP24/CP4`, `DualPipeV`, Muon) | Why It Matters |
| --- | --- | --- | --- |
| NVL72 rack alignment (`72` GPUs/rack) | `5.33` fractional racks/replica (`5` cross-rack PP edges) | Exact `2.00` racks/replica (`1` cross-rack PP edge) | Keeps `EP=24` inside NVSwitch and avoids straddling rack boundaries |
| Folded CP (`ep % cp == 0`) & routed `M_exp` | `CP=8` -> `M_exp = 1,024` | `CP=4` -> `M_exp = 2,048` | Halving CP doubles routed expert rows per microbatch |
| FP32 `beta=1` `dW` arithmetic intensity | `220.6 FLOP/B` (**HBM-bound** vs `312.5` GB200 / `281.25` B200 ridge) | `387.5 FLOP/B` (**compute-bound** above both ridges) | Eliminates the `wgrad` HBM cliff verified empirically in `labs/moe_cuda:moe_wgrad_cliff` |
| Pipeline schedule & EP overlap | `1F1B` (`24%` bubble at `48` mb, exposed NVLink EP) | `DualPipeV` (`4%` bubble, F+B overlaps NVLink EP A2A) | Pairs chunk 0 + `lm_head` and hides EP dispatch/combine (`labs/moe_cuda:moe_ep_overlap_multigpu`) |
| Optimizer & backward DP comm | AdamW (`12 B/param`), exposed DP all-reduce | Whole-matrix ZeRO-1 Muon (`8 B/param`, `-33%` opt HBM), bucketed FP32 RS | 5-step Newton-Schulz costs `~15-31 ms/GPU` (`labs/moe_cuda/muon_ns5_microbench.py`), with per-head `W_q` QK-Clip for MQA |

![Topology and Stage Balance](charts/topology_and_stage_balance.png)

![GB200 BF16 Weight-Gradient Roofline](charts/gb200_bf16_wgrad_roofline.png)

![MFU and Step-Time Sensitivity](charts/mfu_step_time_sensitivity.png)

![Per-Stage HBM3e Breakdown and DualPipeV Overlap](charts/hbm_breakdown_and_overlap.png)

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
