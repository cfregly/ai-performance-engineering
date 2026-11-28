"""Focused contracts for complete NVFP4 dual-GEMM verification."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from labs.nvfp4_dual_gemm.verification_contract import (
    INPUT_NAMES,
    PACKED_FP4_JITTER_BOUNDS,
    verification_inputs,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPERS = (
    REPO_ROOT / "labs" / "nvfp4_dual_gemm" / "baseline_nvfp4_dual_gemm.py",
    REPO_ROOT / "labs" / "nvfp4_dual_gemm" / "optimized_nvfp4_dual_gemm.py",
)


def _payload() -> tuple[torch.Tensor, ...]:
    tensors = tuple(
        torch.arange(index + 2, dtype=torch.uint8).reshape(1, index + 2)
        for index in range(9)
    )
    return (*tensors, torch.empty(2, 3, dtype=torch.float16))


def test_contract_retains_complete_matrix_and_both_scale_layouts_as_aliasing_byte_views() -> None:
    payload = _payload()
    inputs = verification_inputs(payload)

    assert tuple(inputs) == INPUT_NAMES
    assert tuple(inputs) == (
        "packed_a",
        "packed_b1",
        "packed_b2",
        "scale_a_logical",
        "scale_b1_logical",
        "scale_b2_logical",
        "scale_a_physical",
        "scale_b1_physical",
        "scale_b2_physical",
    )
    for source, captured in zip(payload[:9], inputs.values(), strict=True):
        assert captured.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
        assert captured.numel() == source.untyped_storage().nbytes()
        assert captured.dtype is torch.uint8


def test_contract_rejects_an_incomplete_submission_payload() -> None:
    with pytest.raises(ValueError, match="10-field"):
        verification_inputs(_payload()[:-1])


def test_jitter_targets_actual_packed_fp4_bytes_without_mutating_fp8_scale_layouts() -> None:
    assert INPUT_NAMES[0] == "packed_a"
    assert PACKED_FP4_JITTER_BOUNDS == {"packed_a": (0, 256)}


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_wrappers_capture_full_measured_output_and_resolve_fresh_input_seed(wrapper: Path) -> None:
    source = wrapper.read_text(encoding="utf-8")

    assert "seed=resolve_verification_input_seed(self.seed)" in source
    assert "inputs=verification_inputs(self._input_data)" in source
    assert "output=self.output" in source
    assert "_verify_output_buffer" not in source
    assert "min(64" not in source
