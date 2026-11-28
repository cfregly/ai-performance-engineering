"""The recorded kernel-launch result must come from every measured step."""

from types import SimpleNamespace

import pytest
import torch

from ch12.baseline_kernel_launches import BaselineKernelLaunchesBenchmark, many_small_ops_regular
from ch12.optimized_kernel_launches import OptimizedKernelLaunchesBenchmark


@pytest.mark.parametrize("replayed_steps", [0, 2, 999, 1000])
def test_graph_output_requires_all_timed_steps(replayed_steps):
    reference = BaselineKernelLaunchesBenchmark()
    reference.device = torch.device("cpu")
    reference.size = (2, 4)
    reference.setup()
    reference.benchmark_fn()
    reference.capture_verification_payload()

    replay = OptimizedKernelLaunchesBenchmark()
    replay.device = torch.device("cpu")
    replay.x_input = reference.x
    replay._verify_input = reference.x
    replay.graph_output = reference.get_verify_output()
    replay._verify_output_buffer = torch.empty_like(replay.graph_output)
    replay.graph = SimpleNamespace(
        replay=lambda: many_small_ops_regular(replay.x_input, replayed_steps, out=replay.graph_output),
    )

    replay.prepare_timed_iteration()
    replay.benchmark_fn()
    if replayed_steps == replay.iterations:
        replay.capture_verification_payload()
        assert torch.equal(reference.get_verify_output(), replay.get_verify_output())
    else:
        with pytest.raises(RuntimeError, match="does not contain all 1000 kernel-launch steps"):
            replay.capture_verification_payload()
