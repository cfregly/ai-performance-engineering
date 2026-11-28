"""Matched replicated-AdamW versus ZeRO-1 training entry point."""

from __future__ import annotations

from labs.train_distributed.training_utils.zero13_training import (
    parse_zero13_args,
    run_zero13_training,
)


def main():
    args = parse_zero13_args(family="zero1")
    run_zero13_training(args, family="zero1")


if __name__ == "__main__":
    main()
