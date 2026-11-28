from __future__ import annotations

import pytest
import torch

from labs.nanochat_fullstack.baseline_nanochat_inference import (
    BaselineNanochatInferenceBenchmark,
)
from labs.nanochat_fullstack.optimized_nanochat_inference import (
    OptimizedNanochatInferenceBenchmark,
)


@pytest.mark.parametrize(
    "benchmark_type",
    (BaselineNanochatInferenceBenchmark, OptimizedNanochatInferenceBenchmark),
)
def test_verification_signature_describes_captured_request_tensors(benchmark_type) -> None:
    benchmark = benchmark_type()
    benchmark.batch_size = 1
    benchmark.prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    benchmark.decode_tokens = torch.tensor([[4, 5]], dtype=torch.long)
    benchmark.output = torch.ones((1, 1, 7), dtype=torch.bfloat16)
    benchmark._verify_output_buffer = torch.empty_like(
        benchmark.output,
        dtype=torch.float32,
    )
    benchmark.model = object()
    benchmark._payload_parameter_count = 11

    benchmark.capture_verification_payload()

    signature = benchmark.get_input_signature()
    inputs = benchmark.get_verify_inputs()
    assert signature.shapes == {
        "prompt": (1, 3),
        "decode_tokens": (1, 2),
        "output": (1, 1, 7),
    }
    assert set(inputs) == {"prompt", "decode_tokens"}
    assert signature.dtypes["prompt"] == "int64"
    assert signature.dtypes["decode_tokens"] == "int64"
    assert signature.dtypes["output"] == "float32"
    assert signature.batch_size == benchmark.batch_size
    assert signature.parameter_count == 11
