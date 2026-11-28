#!/usr/bin/env python3

"""Minimal cuFile/GDS capability probe.

This script no longer publishes host-mediated throughput under a GPUDirect
Storage name. It either confirms that usable cuFile/GDS support is present or
fails fast with `SKIPPED:`.
"""

from __future__ import annotations

import sys

import argparse
import os
from pathlib import Path

import torch

from ch10 import cufile_gds_example as storage


def _ensure_test_file(path: Path, size: int) -> None:
    """Create a test file filled with random bytes if missing or undersized."""
    if path.exists() and path.stat().st_size >= size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(os.urandom(size))
    print(f"[OK] Generated test file: {path} ({size} bytes)")


def _require_gds_support() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("SKIPPED: gds_cufile_minimal requires CUDA")

    demo = storage.GPUDirectStorageDemo()
    try:
        try:
            demo.require_direct_gds()
        except storage.GDSUnavailable as exc:
            raise RuntimeError(
                "SKIPPED: gds_cufile_minimal requires usable cuFile/GDS support: "
                f"{exc}"
            ) from exc
        if storage.cufile is None:
            raise RuntimeError(
                "SKIPPED: gds_cufile_minimal requires usable cuFile/GDS support"
            )
        return str(storage.cufile.get_version())
    finally:
        demo.cleanup()


def run_gds_probe(path: Path, num_bytes: int, *, version: str | None = None) -> None:
    """Read and verify exactly the requested bytes through the cuFile path."""
    if num_bytes <= 0:
        raise ValueError("num_bytes must be positive")
    if version is None:
        version = _require_gds_support()

    demo = storage.GPUDirectStorageDemo()
    try:
        try:
            demo.read_gds(str(path), device=0, num_bytes=num_bytes)
        except storage.GDSUnavailable as exc:
            raise RuntimeError(
                "SKIPPED: gds_cufile_minimal requires usable cuFile/GDS support: "
                f"{exc}"
            ) from exc
    finally:
        demo.cleanup()

    print(f"[OK] cuFile bindings detected (version: {version})")
    print(f"[OK] GDS read verified: {path} ({num_bytes} bytes)")
    print(
        "[OK] Capability probe passed after a real cuFile read. "
        "Use a timed cuFile benchmark on this mount for throughput numbers."
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path("/tmp/gds_test_file.bin"),
        help="Path to the binary file to read (default: /tmp/gds_test_file.bin).",
    )
    parser.add_argument(
        "num_bytes",
        type=int,
        nargs="?",
        default=1 << 20,
        help="Number of bytes to read (default: 1 MiB).",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Create the file with random bytes if it is missing or too small.",
    )
    parser.add_argument(
        "--profile-output-dir",
        type=Path,
        default=None,
        help="Optional profiler output directory (ignored).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    path = args.path

    try:
        if args.num_bytes <= 0:
            raise ValueError("num_bytes must be positive")
        if not args.generate:
            size = path.stat().st_size
            if size < args.num_bytes:
                raise ValueError(
                    f"File '{path}' has {size} bytes, but {args.num_bytes} were requested"
                )
    except (OSError, ValueError) as exc:
        print(f"ERROR: Unable to prepare file '{path}': {exc}")
        return 2

    try:
        version = _require_gds_support()
    except RuntimeError as exc:
        message = str(exc).strip()
        if message.startswith("SKIPPED:"):
            print(message)
            return 3
        raise

    try:
        if args.generate:
            _ensure_test_file(path, args.num_bytes)
    except (OSError, ValueError) as exc:
        print(f"ERROR: Unable to prepare file '{path}': {exc}")
        return 2

    try:
        run_gds_probe(path, args.num_bytes, version=version)
    except RuntimeError as exc:
        message = str(exc).strip()
        if message.startswith("SKIPPED:"):
            print(message)
            return 3
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
