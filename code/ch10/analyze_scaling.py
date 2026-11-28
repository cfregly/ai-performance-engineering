#!/usr/bin/env python3

"""Explain GEMM throughput scaling using illustrative stored latencies."""


def main() -> None:
    small_dim = 512
    large_dim = 2048
    work_ratio = (large_dim / small_dim) ** 3
    timings_us = (
        ("Naive", 43.5, 1608.5),
        ("Pipeline", 175.4, 6185.6),
    )

    print(f"Kernel Scaling Analysis for {small_dim}³ and {large_dim}³ GEMMs")
    print("These illustrative latencies have unspecified GPU and launch settings.")
    print(f"The larger GEMM performs {work_ratio:.0f}× as many FLOPs.")
    for name, small_us, large_us in timings_us:
        latency_ratio = large_us / small_us
        throughput_ratio = work_ratio / latency_ratio
        print(f"\n{name} kernel")
        print(f"  {small_dim}³ takes {small_us:.1f} μs.")
        print(f"  {large_dim}³ takes {large_us:.1f} μs.")
        print(f"  Latency rises {latency_ratio:.2f}× and FLOPs per second rise {throughput_ratio:.2f}×.")

    print("\nTo investigate cache effects on B200, measure L2 hit rate and DRAM bytes for both sizes.")


if __name__ == "__main__":
    main()
