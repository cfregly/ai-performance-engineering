"""Baseline DDP training loop using eager attention (flash disabled)."""

from __future__ import annotations

import argparse
import os

from core.common.device_utils import resolve_local_rank
from time import perf_counter
from pathlib import Path

from core.benchmark.gpu_requirements import require_min_gpus
from labs.train_distributed.training_utils.torchrun_harness import TorchrunScriptBenchmark


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50, help="Number of optimization steps.")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-rank batch size.")
    parser.add_argument("--max-length", type=int, default=1024, help="Pad sequences to a fixed length.")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="AdamW learning rate.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Shared RNG seed. Direct pairs default to 1337; the harness keeps its seed.",
    )
    return parser.parse_args()


def main():
    require_min_gpus(2, script_name="baseline_ddp_flash_multigpu.py")
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from labs.train_distributed.training_utils.utils import (
        build_dataloader,
        build_text_model,
        build_tokenizer,
        get_dataset,
        initialize_comparison_seed,
        make_causal_lm_labels,
        set_seed,
    )

    args = parse_args()
    local_rank = resolve_local_rank()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if not dist.is_initialized() and "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl", device_id=local_rank)

    rank = dist.get_rank() if dist.is_initialized() else 0
    is_main = rank == 0
    active_seed = initialize_comparison_seed(args.seed)

    tokenizer = build_tokenizer()
    dataset = get_dataset(tokenizer=tokenizer)["train"]
    dataloader = build_dataloader(
        dataset,
        tokenizer,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        distributed=dist.is_initialized() and dist.get_world_size() > 1,
        num_workers=2,
        prefetch_factor=2,
        max_length=args.max_length,
        seed=active_seed,
    )

    model = build_text_model()
    model.to(device)
    model.train()

    ddp_model = model
    if dist.is_initialized() and dist.get_world_size() > 1:
        ddp_model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            gradient_as_bucket_view=False,
            find_unused_parameters=False,
            bucket_cap_mb=1,
        )

    optimizer = torch.optim.AdamW(
        ddp_model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    set_seed(active_seed)

    num_steps = min(args.steps, len(dataloader))
    start = perf_counter()
    total_tokens = 0
    loss_value_buffer = torch.empty(1, dtype=torch.float64, device=device)

    for step, batch in enumerate(dataloader):
        if step >= num_steps:
            break

        optimizer.zero_grad(set_to_none=True)

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        batch["labels"] = make_causal_lm_labels(
            batch["input_ids"], batch["attention_mask"]
        )
        outputs = ddp_model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_tokens += batch["input_ids"].numel()

        if is_main and step % 10 == 0:
            loss_value_buffer[0].copy_(loss.detach())
            loss_value = float(loss_value_buffer.detach().cpu()[0])
            print(f"[baseline-ddp-flash] step {step}/{num_steps} | loss={loss_value:.4f}")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    if is_main:
        toks_per_sec = total_tokens / elapsed if elapsed > 0 else 0.0
        print(f"[baseline-ddp-flash] finished {num_steps} steps in {elapsed:.1f}s "
              f"({toks_per_sec:,.0f} toks/s per rank)")

    if dist.is_initialized():
        dist.destroy_process_group()


def get_benchmark():
    """Expose torchrun-wrapped benchmark for the harness."""
    return TorchrunScriptBenchmark(
        script_path=Path(__file__).parent / "ddp.py",
        base_args=[
            "--mode",
            "baseline_flash",
            "--variant",
            "multigpu",
            "--batch-size",
            "16",
            "--max-length",
            "1024",
        ],
        config_arg_map={"iterations": "--steps"},
        multi_gpu_required=True,
        target_label="labs/train_distributed:ddp_flash_multigpu",
        default_nproc_per_node=None,
        name="baseline_ddp_flash_multigpu",
    )
