"""Check a CPU tiled categorical sampler against a materialized LM head."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from ch15.lm_head_sampling import (
    IndexedGumbel,
    materialized_lm_head_sample,
    tiled_lm_head_sample,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=1025)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--draw-id", type=int, default=0)
    parser.add_argument(
        "--trace", type=Path, help="Write an optional CPU Chrome trace to a new path"
    )
    args = parser.parse_args()
    if min(args.batch_size, args.hidden_size, args.vocab_size, args.tile_size) < 1:
        parser.error("batch, hidden, vocab, and tile sizes must be positive")
    noise = IndexedGumbel(args.seed, args.draw_id)
    if args.trace is not None:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.trace.open("x"):
                pass
        except FileExistsError:
            parser.error("--trace must name a new file")
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    hidden = torch.randn(
        args.batch_size, args.hidden_size, generator=generator, dtype=torch.float64
    )
    weight = torch.randn(
        args.vocab_size, args.hidden_size, generator=generator, dtype=torch.float64
    )
    hidden /= args.hidden_size**0.5
    context = (
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True)
        if args.trace is not None
        else nullcontext()
    )
    with context as profile:
        with torch.profiler.record_function("lm_head_sampling.materialized"):
            reference = materialized_lm_head_sample(
                hidden,
                weight,
                noise=noise,
                temperature=args.temperature,
            )
        with torch.profiler.record_function("lm_head_sampling.tiled"):
            tiled = tiled_lm_head_sample(
                hidden,
                weight,
                noise=noise,
                temperature=args.temperature,
                tile_size=args.tile_size,
            )
    torch.testing.assert_close(tiled.token_ids, reference.token_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        tiled.perturbed_scores, reference.perturbed_scores, rtol=1e-12, atol=1e-12
    )
    if args.trace is not None:
        profile.export_chrome_trace(str(args.trace))

    module_path = Path(__file__).with_name("lm_head_sampling.py")
    report = {
        "kind": "cpu_algorithm_reference",
        "shape": {"batch": args.batch_size, "hidden": args.hidden_size, "vocab": args.vocab_size},
        "tile_size": args.tile_size,
        "temperature": args.temperature,
        "seed": args.seed,
        "draw_id": args.draw_id,
        "token_ids": tiled.token_ids.tolist(),
        "all_token_ids_match": torch.equal(tiled.token_ids, reference.token_ids),
        "max_winning_score_abs_error": (tiled.perturbed_scores - reference.perturbed_scores)
        .abs()
        .max()
        .item(),
        "largest_projection_tensor_elements": {
            "materialized": reference.largest_projection_elements,
            "tiled": tiled.largest_projection_elements,
        },
        "vocabulary_tiles": tiled.tiles,
        "trace": str(args.trace) if args.trace is not None else None,
        "trace_activities": ["CPU"] if args.trace is not None else [],
        "module_sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
        "runtime": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "performance_measured": False,
        "model_quality_measured": False,
        "gpu_fusion_implemented": False,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
