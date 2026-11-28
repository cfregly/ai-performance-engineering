from __future__ import annotations

import inspect

import pytest
import torch

from labs.trtllm_phi_3_5_moe.baseline_trtllm_phi_3_5_moe import (
    BaselineTrtLlmPhi35MoeBenchmark,
)
from labs.trtllm_phi_3_5_moe.optimized_trtllm_phi_3_5_moe import (
    OptimizedTrtLlmPhi35MoeBenchmark,
)


@pytest.mark.parametrize(
    ("benchmark_cls", "with_beam_dimension"),
    [
        (BaselineTrtLlmPhi35MoeBenchmark, False),
        (OptimizedTrtLlmPhi35MoeBenchmark, True),
    ],
)
def test_trtllm_capture_retains_every_request_and_live_prompt(
    benchmark_cls,
    with_beam_dimension: bool,
) -> None:
    bench = benchmark_cls()
    bench.batch_size = 3
    bench.max_new_tokens = 12
    bench.pad_token_id = 0
    bench.input_ids = torch.tensor(
        [
            [11, 12, 0],
            [21, 22, 23],
            [31, 0, 0],
        ],
        dtype=torch.long,
    )
    bench.attention_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0],
        ],
        dtype=torch.long,
    )
    bench.prompt_lengths = [2, 3, 1]
    generated = torch.tensor(
        [
            [11, 12, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 0],
            [21, 22, 23, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212],
            [31, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 0, 0],
        ],
        dtype=torch.int32,
    )
    if with_beam_dimension:
        decoy_beam = torch.full_like(generated, 999)
        generated = torch.stack((generated, decoy_beam), dim=1)
    bench._generated_output_ids = generated
    bench._verify_output_buffer = torch.empty(
        bench.batch_size,
        bench.max_new_tokens,
        dtype=torch.long,
    )

    bench.capture_verification_payload()

    expected = torch.tensor(
        [
            [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112],
            [201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212],
            [301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312],
        ],
        dtype=torch.long,
    )
    assert torch.equal(bench.get_verify_output(), expected)
    assert bench.get_verify_output().dtype == torch.int64
    assert bench.get_output_tolerance() == (0.0, 0.0)

    verify_inputs = bench.get_verify_inputs()
    assert set(verify_inputs) == {"input_ids", "attention_mask", "prompt_lengths"}
    assert verify_inputs["input_ids"].data_ptr() == bench.input_ids.data_ptr()
    assert verify_inputs["attention_mask"].data_ptr() == bench.attention_mask.data_ptr()
    assert torch.equal(verify_inputs["input_ids"], bench.input_ids)
    assert torch.equal(verify_inputs["attention_mask"], bench.attention_mask)
    assert torch.equal(
        verify_inputs["prompt_lengths"],
        torch.tensor(bench.prompt_lengths, dtype=torch.long),
    )

    changed = generated.clone()
    if with_beam_dimension:
        changed[1, 0, 13] = 777
    else:
        changed[1, 13] = 777
    bench._generated_output_ids = changed
    bench.capture_verification_payload()

    changed_output = bench.get_verify_output()
    assert torch.equal(changed_output[0], expected[0])
    assert changed_output[1, 10].item() == 777
    assert not torch.equal(changed_output, expected)

    setup_source = inspect.getsource(benchmark_cls.setup)
    assert "self._verify_output_buffer = torch.empty(\n            self.batch_size," in setup_source
    assert "self.max_new_tokens," in setup_source
    assert "verification_token_prefix_length" not in setup_source
