"""Optimized 1F1B demo with tuned micro-batching and async transfers."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import torch

from labs.train_distributed.pipeline import (
    PipelineConfig,
    PipelineExperiment,
    PipelineTelemetry,
    add_pipeline_args,
    format_telemetry,
    resolve_n_stages,
    parse_device_ids,
)
from labs.train_distributed.training_utils.pipeline_child_result import (
    make_pipeline_child_result_contract,
    make_numerically_unavailable_pipeline_benchmark,
    prepare_pipeline_child_result,
    publish_pipeline_child_result,
)

def parse_args():
    parser = argparse.ArgumentParser(description="Optimized 1F1B pipeline.")
    add_pipeline_args(parser)
    parser.add_argument(
        "--micro-batch-target",
        type=int,
        default=8,
        help="Number of microbatches to target when not explicitly configured.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device_ids = parse_device_ids(args.device_ids)
    stage_count = resolve_n_stages(args.n_stages)
    micro = args.micro_batch_size
    if micro is None:
        micro = max(stage_count * 2, args.batch_size // max(1, args.micro_batch_target))

    config = PipelineConfig(
        schedule="1f1b",
        n_stages=stage_count,
        batch_size=args.batch_size,
        micro_batch_size=micro,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        learning_rate=args.learning_rate,
        non_blocking=True,
        device_ids=device_ids,
        seed=args.seed,
    )

    experiment = PipelineExperiment(config)
    cumulative = PipelineTelemetry(config.n_stages, schedule=config.schedule)
    total_loss = 0.0
    inputs = torch.empty(config.batch_size, config.input_dim, dtype=config.dtype)
    targets = torch.empty_like(inputs)
    child_result = prepare_pipeline_child_result(experiment)
    start = perf_counter()

    for step in range(args.steps):
        inputs.normal_()
        targets.normal_()
        loss, telemetry = experiment.run_batch(inputs, targets)
        cumulative.merge(telemetry)
        total_loss += loss

        if step % args.log_every == 0:
            print(
                f"[optimized-1f1b] step {step + 1}/{args.steps} loss={loss:.4f} "
                f"micro_batch={config.micro_batch_size}"
            )

    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    elems = args.steps * config.batch_size * config.input_dim
    elems_per_sec = elems / elapsed if elapsed > 0 else 0.0
    avg_loss = total_loss / max(1, args.steps)

    print(
        f"[optimized-1f1b] done in {elapsed:.2f}s | avg_loss={avg_loss:.4f} | "
        f"elements/s={elems_per_sec:,.0f}"
    )
    print(format_telemetry("optimized-1f1b", cumulative))
    publish_pipeline_child_result(
        experiment=experiment,
        context=child_result,
        final_training_input=inputs,
        final_training_target=targets,
        completed_iterations=args.steps,
        elapsed_seconds=elapsed,
    )


def get_benchmark():
    return make_numerically_unavailable_pipeline_benchmark(
        script_path=Path(__file__).parent / "pipeline_1f1b.py",
        base_args=[
            "--mode",
            "optimized",
            "--n-stages",
            "2",
            "--device-ids",
            "0,0",
            "--batch-size",
            "256",
            "--micro-batch-size",
            "64",
            "--hidden-dim",
            "2048",
            "--depth",
            "12",
        ],
        config_arg_map={"iterations": "--steps", "seed": "--seed"},
        target_label="labs/train_distributed:1f1b_2stages",
        default_nproc_per_node=1,
        multi_gpu_required=False,
        name="optimized_pipeline_1f1b_2stages",
        child_result_contract=make_pipeline_child_result_contract(
            "pipeline-1f1b",
            batch_size=256,
            hidden_dim=2048,
            depth=12,
        ),
    )
