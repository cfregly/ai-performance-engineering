from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import labs.top_k_kernel.top_k_kernel_common as topk_common
from core.benchmark.verify_runner import VerifyRunner
from labs.top_k_kernel.top_k_kernel_common import TopKKernelBenchmark, TopKKernelWorkload

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_top_k_verification_varies_the_input_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(topk_common, "resolve_device", lambda: torch.device("cpu"))
    args = (
        "--mode fwd_bwd --batch-size 1 --heads 2 --kv-heads 1 --q-len 8 "
        "--compressed-k-len 32 --head-dim 32 --top-k 2 --selection-block-size 8"
    ).split()
    baseline = TopKKernelBenchmark(backend="baseline", label="reference")
    optimized = TopKKernelBenchmark(backend="baseline", label="comparison")
    baseline.apply_target_overrides(args)
    optimized.apply_target_overrides(args)

    result = VerifyRunner(cache_dir=tmp_path / "cache").verify_pair(baseline, optimized)

    assert result.passed, result.to_dict()


def test_softmax_topk_backward_reuses_grad_probs_cast() -> None:
    source = (REPO_ROOT / "labs" / "top_k_kernel" / "top_k_kernel_common.py").read_text(
        encoding="utf-8"
    )
    backward_section = source.split("def _softmax_topk_backward", maxsplit=1)[1].split(
        "def _reshape_group_rows", maxsplit=1
    )[0]

    assert "grad_probs_float = grad_probs.float()" in backward_section
    assert backward_section.count("grad_probs.float()") == 1
    assert "q[..., 0] += 1.0" in source
    assert "torch.tensor(1.0" not in source


def test_top_k_input_block_bias_uses_position_arithmetic() -> None:
    source = (REPO_ROOT / "labs" / "top_k_kernel" / "top_k_kernel_common.py").read_text(
        encoding="utf-8"
    )
    build_inputs_section = source.split("def build_inputs", maxsplit=1)[1].split(
        "def _group_q",
        maxsplit=1,
    )[0]

    assert ".repeat_interleave(workload.positions_per_block)" not in build_inputs_section
    assert "torch.arange(workload.compressed_k_len, dtype=torch.int64)" in build_inputs_section
    assert '.div_(workload.positions_per_block, rounding_mode="floor")' in build_inputs_section


def test_top_k_repeats_k_heads_with_expand_reshape() -> None:
    source = (REPO_ROOT / "labs" / "top_k_kernel" / "top_k_kernel_common.py").read_text(
        encoding="utf-8"
    )
    repeat_section = source.split("def _repeat_k_over_query_heads", maxsplit=1)[1].split(
        "def _build_block_k",
        maxsplit=1,
    )[0]

    assert "repeat_interleave(" not in repeat_section
    assert ".expand(batch_size, kv_heads, workload.gqa_size, k_len, head_dim)" in repeat_section
    assert ".reshape(batch_size, kv_heads * workload.gqa_size, k_len, head_dim)" in repeat_section

    workload = TopKKernelWorkload(heads=4, kv_heads=2, compressed_k_len=3, head_dim=1)
    k = torch.arange(6, dtype=torch.float32).view(1, 2, 3, 1)

    repeated = topk_common._repeat_k_over_query_heads(k, workload)

    expected = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5], dtype=torch.float32).view(1, 4, 3, 1)
    torch.testing.assert_close(repeated, expected)


def test_top_k_verification_preserves_full_outputs_order_and_dtype() -> None:
    source = (REPO_ROOT / "labs" / "top_k_kernel" / "top_k_kernel_common.py").read_text(
        encoding="utf-8"
    )
    probs = torch.tensor(
        [
            0.7, 0.2, 0.1, 0.0,
            0.4, 0.3, 0.2, 0.1,
            0.9, 0.05, 0.04, 0.01,
            0.25, 0.25, 0.25, 0.25,
        ],
        dtype=torch.float32,
    ).view(1, 1, 4, 4)
    indices = torch.tensor(
        [3, 1, 2, 0, 7, 5, 4, 6, 8, 11, 10, 9, 13, 12, 15, 14],
        dtype=torch.long,
    ).view(1, 1, 4, 4)
    q_grad = torch.arange(16, dtype=torch.float16).view(1, 1, 2, 8)
    k_grad = torch.arange(16, 32, dtype=torch.float16).view(1, 1, 2, 8)
    forward_outputs = topk_common.TopKKernelOutputs(
        probs=probs,
        indices=indices,
        q_grad=None,
        k_grad=None,
    )
    backward_outputs = topk_common.TopKKernelOutputs(
        probs=probs,
        indices=indices,
        q_grad=q_grad,
        k_grad=k_grad,
    )
    forward_verify = topk_common.build_verification_outputs(forward_outputs)
    assert set(forward_verify) == {"probability_log_receipt", "indices"}
    assert forward_verify["indices"].data_ptr() == indices.data_ptr()
    assert forward_verify["probability_log_receipt"].shape == probs.shape
    assert forward_verify["indices"].shape == indices.shape
    assert forward_verify["probability_log_receipt"].dtype == torch.float32
    assert forward_verify["indices"].dtype == torch.int64
    assert torch.equal(forward_verify["indices"], indices)
    positive = probs > 0
    decoded_positive = (forward_verify["probability_log_receipt"][positive] - 1.0).exp()
    torch.testing.assert_close(decoded_positive, probs[positive])
    smallest_positive = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0))
    assert torch.equal(
        forward_verify["probability_log_receipt"][~positive],
        smallest_positive.log().expand_as(forward_verify["probability_log_receipt"][~positive]),
    )

    backward_verify = topk_common.build_verification_outputs(backward_outputs)
    assert set(backward_verify) == {
        "probability_log_receipt",
        "indices",
        "q_grad",
        "k_grad",
    }
    assert backward_verify["q_grad"].shape == q_grad.shape
    assert backward_verify["k_grad"].shape == k_grad.shape
    assert backward_verify["q_grad"].dtype == torch.float16
    assert backward_verify["k_grad"].dtype == torch.float16
    assert torch.equal(backward_verify["q_grad"], q_grad)
    assert torch.equal(backward_verify["k_grad"], k_grad)

    capture_section = source.split("def capture_verification_payload", maxsplit=1)[1].split(
        "def get_verify_output",
        maxsplit=1,
    )[0]
    assert "self._verify_outputs: Optional[dict[str, torch.Tensor]] = None" in source
    assert "self._verify_outputs = build_verification_outputs(self.outputs)" in capture_section
    assert "output_tolerances=self.get_output_tolerances()" in capture_section
    assert "[:1, :1, :4, :4]" not in source
    assert ".sort(dim=-1)" not in source
    assert "_verify_output_buffer" not in source


def test_top_k_benchmark_publishes_exact_indices_and_numeric_tolerances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(topk_common, "resolve_device", lambda: torch.device("cpu"))
    benchmark = TopKKernelBenchmark(backend="baseline", label="topk_full_payload_test")
    q = torch.zeros((1, 1, 2, 2), dtype=torch.float16)
    k = torch.zeros((1, 1, 2, 2), dtype=torch.float16)
    probs = torch.tensor([[[[0.75, 0.25], [0.6, 0.4]]]], dtype=torch.float32)
    indices = torch.tensor([[[[9, 2], [7, 5]]]], dtype=torch.int64)
    benchmark.inputs = topk_common.TopKKernelInputs(
        q=q,
        k=k,
        loss_weights=torch.ones_like(probs),
    )
    benchmark.outputs = topk_common.TopKKernelOutputs(
        probs=probs,
        indices=indices,
    )

    benchmark.capture_verification_payload()

    payload = benchmark.get_verify_output()
    torch.testing.assert_close(
        (payload["probability_log_receipt"] - 1.0).exp(),
        probs,
    )
    assert torch.equal(payload["indices"], indices)
    assert payload["indices"].dtype == torch.int64
    assert benchmark.get_output_tolerances() == {
        "probability_log_receipt": (0.0, math.log1p(1e-2)),
        "indices": (0.0, 0.0),
    }

    benchmark.apply_target_overrides(["--mode", "fwd_bwd"])
    assert benchmark.get_output_tolerances() == {
        "probability_log_receipt": (0.0, math.log1p(1e-2)),
        "indices": (0.0, 0.0),
        "q_grad": (1e-2, 1e-2),
        "k_grad": (1e-2, 1e-2),
    }


def test_top_k_probability_receipt_passes_the_gate_at_full_k_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(topk_common, "resolve_device", lambda: torch.device("cpu"))
    workload = replace(
        TopKKernelWorkload(),
        batch_size=1,
        q_len=1024,
    )
    inputs = topk_common.build_inputs(workload, torch.device("cpu"))
    with torch.inference_mode():
        block_scores, _, _ = topk_common._run_cuda_reduced_group_block_scores(
            inputs.q,
            inputs.k,
            workload,
        )
        probs, indices = topk_common._finalize_topk_from_block_scores(
            block_scores,
            workload,
        )

    runner = VerifyRunner(persist_golden=False)
    legacy = runner.compare_perf_outputs(
        {"probs": probs, "indices": indices},
        {"probs": probs.clone(), "indices": indices.clone()},
        {"probs": (1e-2, 1e-2), "indices": (0.0, 0.0)},
        require_discriminating_tolerance=True,
    )
    assert not legacy.passed
    assert legacy.rejection_reason == (
        "Tolerance for 'probs' admits zero for most nonzero values"
    )

    outputs = topk_common.TopKKernelOutputs(probs=probs, indices=indices)
    receipt = topk_common.build_verification_outputs(outputs)
    benchmark = TopKKernelBenchmark(backend="baseline", label="topk_probability_receipt")
    benchmark.workload = workload
    admitted = runner.compare_perf_outputs(
        receipt,
        {name: tensor.clone() for name, tensor in receipt.items()},
        benchmark.get_output_tolerances(),
        require_discriminating_tolerance=True,
    )
    assert admitted.passed, admitted

    erased_probs = probs.clone()
    erased_probs[..., 1:] = 0
    erased_receipt = topk_common.build_verification_outputs(
        topk_common.TopKKernelOutputs(probs=erased_probs, indices=indices)
    )
    erased = runner.compare_perf_outputs(
        receipt,
        erased_receipt,
        benchmark.get_output_tolerances(),
        require_discriminating_tolerance=True,
    )
    assert not erased.passed


def test_top_k_benchmark_requires_strict_fp32_backend_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(topk_common, "resolve_device", lambda: torch.device("cpu"))
    benchmark = TopKKernelBenchmark(backend="cuda", label="topk_fp32_policy_test")

    assert benchmark.get_config().backend_policy == "fp32_strict"


def test_top_k_benchmark_detaches_backward_probs_in_place() -> None:
    source = (REPO_ROOT / "labs" / "top_k_kernel" / "top_k_kernel_common.py").read_text(
        encoding="utf-8"
    )
    benchmark_section = source.split("def benchmark_fn", maxsplit=1)[1].split(
        "def capture_verification_payload",
        maxsplit=1,
    )[0]

    assert "q_grad = self.inputs.q.grad" in benchmark_section
    assert "k_grad = self.inputs.k.grad" in benchmark_section
    assert "self._loss_weights_flat: Optional[torch.Tensor] = None" in source
    assert "self._loss_weights_flat = self.inputs.loss_weights.reshape(-1)" in source
    assert "loss = torch.dot(probs.reshape(-1), self._loss_weights_flat)" in benchmark_section
    assert "(probs * self.inputs.loss_weights).sum()" not in benchmark_section
    assert "probs = probs.detach_()" in benchmark_section
    assert "probs.detach()" not in benchmark_section
    assert "probs=probs" in benchmark_section
    assert "indices=indices" in benchmark_section
    assert "self.inputs.q.grad.detach()" not in benchmark_section
    assert "self.inputs.k.grad.detach()" not in benchmark_section
    assert "indices.detach()" not in benchmark_section
    assert "probs=probs.detach()" not in benchmark_section


def test_compare_top_k_matrix_uses_cuda_event_timing() -> None:
    source = (REPO_ROOT / "labs" / "top_k_kernel" / "compare_top_k_matrix.py").read_text(
        encoding="utf-8"
    )
    measure_section = source.split("def _measure_case", maxsplit=1)[1].split(
        "def _print_table",
        maxsplit=1,
    )[0]

    assert measure_section.count("torch.cuda.Event(enable_timing=True)") == 2
    assert "current_stream = torch.cuda.current_stream()" in measure_section
    assert "start.record(current_stream)" in measure_section
    assert "end.record(current_stream)" in measure_section
    assert "start.record()" not in measure_section
    assert "end.record()" not in measure_section
    assert "end.synchronize()" in measure_section
    assert "return start.elapsed_time(end) / iters" in measure_section
    assert "time.perf_counter()" not in measure_section
    assert "time.time()" not in measure_section


def test_cuda_reduced_group_scores_match_dense_grouped_baseline() -> None:
    workload = TopKKernelWorkload(
        batch_size=1,
        heads=4,
        kv_heads=2,
        q_len=5,
        compressed_k_len=8,
        head_dim=8,
        top_k=2,
        selection_block_size=4,
        mode="forward",
        dtype=torch.float16,
    )
    generator = torch.Generator().manual_seed(1234)
    q = torch.randn(
        workload.batch_size,
        workload.heads,
        workload.q_len,
        workload.head_dim,
        generator=generator,
        dtype=torch.float16,
    )
    k = torch.randn(
        workload.batch_size,
        workload.kv_heads,
        workload.compressed_k_len,
        workload.head_dim,
        generator=generator,
        dtype=torch.float16,
    )

    expected_probs, expected_indices = topk_common.baseline_top_k_select(q, k, workload)
    block_scores, q_sum, block_k = topk_common._run_cuda_reduced_group_block_scores(q, k, workload)
    actual_probs, actual_indices = topk_common._finalize_topk_from_block_scores(block_scores, workload)

    assert q_sum.shape == (
        workload.batch_size,
        workload.kv_heads,
        workload.q_len,
        workload.head_dim,
    )
    assert block_k.shape == (
        workload.batch_size,
        workload.kv_heads,
        workload.num_blocks,
        workload.head_dim,
    )
    torch.testing.assert_close(actual_probs, expected_probs, rtol=1e-5, atol=1e-5)
    assert torch.equal(actual_indices, expected_indices)


def test_cutlass_scores_preserve_fp32_rank_and_selection_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workload = TopKKernelWorkload(
        batch_size=2,
        heads=1,
        kv_heads=1,
        q_len=1,
        compressed_k_len=4,
        head_dim=2,
        top_k=2,
        selection_block_size=1,
        mode="forward",
        dtype=torch.float16,
    )
    q_sum = torch.tensor(
        [
            [[[13.715036, 8.508054]]],
            [[[0.7704526, -18.984076]]],
        ],
        dtype=torch.float32,
    )
    block_k = torch.tensor(
        [
            [[
                [18.495701, -17.905348],
                [-5.7566261, -18.740683],
                [-28.500557, 6.1001120],
                [10.429161, -4.8956709],
            ]],
            [[
                [-14.522253, 1.3937563],
                [16.026527, 2.6336253],
                [-32.750984, 15.559925],
                [29.188196, -8.1854630],
            ]],
        ],
        dtype=torch.float32,
    )
    seen_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    class ReferenceExtension:
        @staticmethod
        def matmul_cutlass_topk(a: torch.Tensor, b_rows: torch.Tensor) -> torch.Tensor:
            seen_dtypes.append((a.dtype, b_rows.dtype))
            return a @ b_rows.T

    monkeypatch.setattr(
        "labs.top_k_kernel.top_k_kernel_extension.load_top_k_kernel_extension",
        lambda: ReferenceExtension,
    )

    scores = topk_common._run_cutlass_reduced_group_block_scores(q_sum, block_k, workload)
    expected_scores = torch.matmul(q_sum, block_k.transpose(-1, -2)) * workload.scale
    _probs, indices = topk_common._finalize_topk_from_block_scores(scores, workload)

    assert seen_dtypes == [(torch.float32, torch.float32)] * 2
    torch.testing.assert_close(scores, expected_scores, rtol=1e-6, atol=1e-6)
    assert indices[:, 0, 0].tolist() == [[3, 0], [3, 0]]


def test_dense_rank_refinement_repairs_order_and_selection_boundary() -> None:
    workload = TopKKernelWorkload(
        batch_size=1,
        heads=2,
        kv_heads=1,
        q_len=1,
        compressed_k_len=4,
        head_dim=8,
        top_k=2,
        selection_block_size=1,
        mode="forward",
        dtype=torch.float16,
    )
    generator = torch.Generator().manual_seed(20261128)
    q = torch.randn(
        workload.batch_size,
        workload.heads,
        workload.q_len,
        workload.head_dim,
        generator=generator,
        dtype=torch.float16,
    )
    k = torch.randn(
        workload.batch_size,
        workload.kv_heads,
        workload.compressed_k_len,
        workload.head_dim,
        generator=generator,
        dtype=torch.float16,
    )
    expected_probs, expected_indices = topk_common.baseline_top_k_select(q, k, workload)
    expected_order = expected_indices[0, 0, 0].tolist()
    outsider = next(index for index in range(workload.num_blocks) if index not in expected_order)

    reduced_scores = torch.full(
        (
            workload.batch_size,
            workload.kv_heads,
            workload.q_len,
            workload.num_blocks,
        ),
        -1.0,
        dtype=torch.float32,
    )
    reduced_scores[0, 0, 0, expected_order[0]] = 1.0
    reduced_scores[0, 0, 0, expected_order[1]] = 1.0 - 2.0e-6
    reduced_scores[0, 0, 0, outsider] = 1.0 - 1.0e-6
    _wrong_probs, wrong_indices = topk_common._finalize_topk_from_block_scores(
        reduced_scores,
        workload,
    )
    assert not torch.equal(wrong_indices, expected_indices)

    actual_probs, actual_indices = topk_common._finalize_topk_with_dense_rank_refinement(
        q,
        k,
        reduced_scores,
        workload,
    )

    assert torch.equal(actual_indices, expected_indices)
    torch.testing.assert_close(actual_probs, expected_probs, rtol=0.0, atol=0.0)


def test_dense_rank_refinement_treats_ties_as_ambiguous() -> None:
    ranked_values = torch.tensor(
        [[[[4.0, 3.0, 3.0]], [[4.0, 3.0, 2.0]]]],
        dtype=torch.float32,
    )
    score_error_bound = torch.zeros((1, 2, 1), dtype=torch.float64)

    refine_rows = topk_common._rows_requiring_dense_rank_refinement(
        ranked_values,
        score_error_bound,
    )

    assert refine_rows.tolist() == [[[True], [False]]]


def test_dense_rank_refinement_recovers_baseline_topk_tie_order() -> None:
    workload = TopKKernelWorkload(
        batch_size=1,
        heads=2,
        kv_heads=1,
        q_len=1,
        compressed_k_len=4,
        head_dim=8,
        top_k=2,
        selection_block_size=1,
        mode="forward",
        dtype=torch.float16,
    )
    q = torch.zeros(
        workload.batch_size,
        workload.heads,
        workload.q_len,
        workload.head_dim,
        dtype=torch.float16,
    )
    k = torch.zeros(
        workload.batch_size,
        workload.kv_heads,
        workload.compressed_k_len,
        workload.head_dim,
        dtype=torch.float16,
    )
    reduced_scores = torch.zeros(
        workload.batch_size,
        workload.kv_heads,
        workload.q_len,
        workload.num_blocks,
        dtype=torch.float32,
    )
    expected_probs, expected_indices = topk_common.baseline_top_k_select(q, k, workload)

    actual_probs, actual_indices = topk_common._finalize_topk_with_dense_rank_refinement(
        q,
        k,
        reduced_scores,
        workload,
    )

    assert torch.equal(actual_indices, expected_indices)
    torch.testing.assert_close(actual_probs, expected_probs, rtol=0.0, atol=0.0)


def _duplicate_block_tie_case(
    *,
    ambiguous_rows: int,
    q_len: int,
) -> tuple[TopKKernelWorkload, torch.Tensor, torch.Tensor, torch.Tensor]:
    workload = TopKKernelWorkload(
        batch_size=1,
        heads=1,
        kv_heads=1,
        q_len=q_len,
        compressed_k_len=4,
        head_dim=1,
        top_k=1,
        selection_block_size=1,
        mode="forward",
        dtype=torch.float16,
    )
    q = -torch.ones((1, 1, q_len, 1), dtype=torch.float16)
    q[:, :, :ambiguous_rows] = 1.0
    # Blocks zero and one are intentionally identical. Positive queries put
    # them at the selection boundary, while negative queries have strict ranks.
    k = torch.tensor([1.0, 1.0, -1.0, -2.0], dtype=torch.float16).view(1, 1, 4, 1)
    block_scores = q.float() * k.view(1, 1, 1, 4).float()
    return workload, q, k, block_scores


@pytest.mark.parametrize("ambiguous_rows", (1, 7, 64, 1000))
def test_dense_rank_refinement_matches_full_dense_duplicate_block_ties(
    ambiguous_rows: int,
) -> None:
    workload, q, k, block_scores = _duplicate_block_tie_case(
        ambiguous_rows=ambiguous_rows,
        q_len=1001,
    )
    expected_probs, expected_indices = topk_common.baseline_top_k_select(q, k, workload)

    actual_probs, actual_indices = topk_common._finalize_topk_with_dense_rank_refinement(
        q,
        k,
        block_scores,
        workload,
    )

    assert torch.equal(actual_indices, expected_indices)
    torch.testing.assert_close(actual_probs, expected_probs, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=CUDA_REQUIRED)))
def test_dense_rank_refinement_uses_full_batch_and_heads_for_last_group_tie(monkeypatch, device):
    workload = TopKKernelWorkload(
        batch_size=2,
        heads=4,
        kv_heads=2,
        q_len=33,
        compressed_k_len=8,
        head_dim=32,
        top_k=2,
        selection_block_size=1,
        mode="forward",
        dtype=torch.float16,
    )
    q = torch.ones((2, 4, workload.q_len, workload.head_dim), device=device, dtype=torch.float16)
    k = torch.zeros((2, 2, 8, workload.head_dim), device=device, dtype=torch.float16)
    k[..., 0] = torch.tensor([4, 3, 2, 1, -1, -2, -3, -4], device=device, dtype=k.dtype)
    k[1, 1, 2].copy_(k[1, 1, 1])
    block_scores, _, _ = topk_common._run_cuda_reduced_group_block_scores(q, k, workload)
    dense_select = topk_common.baseline_top_k_select
    expected_probs, expected_indices = dense_select(q, k, workload)
    calls = []

    def capture_dense_attempt(query, key, shape):
        calls.append((query.shape, key.shape, shape))
        return dense_select(query, key, shape)

    monkeypatch.setattr(topk_common, "baseline_top_k_select", capture_dense_attempt)
    actual_probs, actual_indices = topk_common._finalize_topk_with_dense_rank_refinement(
        q, k, block_scores, workload,
    )
    assert calls == [(q.shape, k.shape, workload)]
    assert torch.equal(actual_indices, expected_indices)
    torch.testing.assert_close(actual_probs, expected_probs, rtol=0.0, atol=0.0)


@CUDA_REQUIRED
@pytest.mark.parametrize("ambiguous_rows", (1, 7, 64, 1000))
def test_cuda_dense_rank_refinement_matches_full_dense_duplicate_block_ties(
    ambiguous_rows: int,
) -> None:
    workload, q, k, block_scores = _duplicate_block_tie_case(
        ambiguous_rows=ambiguous_rows,
        q_len=1001,
    )
    q = q.cuda()
    k = k.cuda()
    block_scores = block_scores.cuda()
    expected_probs, expected_indices = topk_common.baseline_top_k_select(q, k, workload)

    actual_probs, actual_indices = topk_common._finalize_topk_with_dense_rank_refinement(
        q,
        k,
        block_scores,
        workload,
    )

    assert torch.equal(actual_indices, expected_indices)
    torch.testing.assert_close(actual_probs, expected_probs, rtol=0.0, atol=0.0)


def test_dense_rank_refinement_does_not_depend_on_ambiguous_subbatch_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workload, q, k, block_scores = _duplicate_block_tie_case(
        ambiguous_rows=7,
        q_len=64,
    )
    real_dense_select = topk_common.baseline_top_k_select
    expected_probs, expected_indices = real_dense_select(q, k, workload)
    observed_shapes: list[tuple[torch.Size, int]] = []

    def shape_sensitive_dense_select(
        active_q: torch.Tensor,
        active_k: torch.Tensor,
        active_workload: TopKKernelWorkload,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probs, indices = real_dense_select(active_q, active_k, active_workload)
        observed_shapes.append((active_q.shape, active_workload.q_len))
        if active_workload.q_len != workload.q_len:
            indices = indices.clone()
            indices[..., 0] = torch.where(indices[..., 0] == 0, 1, 0)
        return probs, indices

    subset_workload = replace(workload, q_len=7)
    _subset_probs, subset_indices = shape_sensitive_dense_select(
        q[:, :, :7].contiguous(),
        k,
        subset_workload,
    )
    assert not torch.equal(subset_indices, expected_indices[:, :, :7])
    observed_shapes.clear()

    monkeypatch.setattr(topk_common, "baseline_top_k_select", shape_sensitive_dense_select)

    actual_probs, actual_indices = topk_common._finalize_topk_with_dense_rank_refinement(
        q,
        k,
        block_scores,
        workload,
    )

    assert observed_shapes == [(torch.Size((1, 1, workload.q_len, 1)), workload.q_len)]
    assert torch.equal(actual_indices, expected_indices)
    torch.testing.assert_close(actual_probs, expected_probs, rtol=0.0, atol=0.0)


def test_triton_forward_refines_ambiguous_order_and_selection_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workload = TopKKernelWorkload(
        batch_size=1,
        heads=2,
        kv_heads=1,
        q_len=1,
        compressed_k_len=4,
        head_dim=8,
        top_k=2,
        selection_block_size=1,
        mode="forward",
        dtype=torch.float16,
    )
    generator = torch.Generator().manual_seed(20261128)
    q = torch.randn(
        workload.batch_size,
        workload.heads,
        workload.q_len,
        workload.head_dim,
        generator=generator,
        dtype=torch.float16,
    )
    k = torch.randn(
        workload.batch_size,
        workload.kv_heads,
        workload.compressed_k_len,
        workload.head_dim,
        generator=generator,
        dtype=torch.float16,
    )
    expected_probs, expected_indices = topk_common.baseline_top_k_select(q, k, workload)
    expected_order = expected_indices[0, 0, 0].tolist()
    outsider = next(index for index in range(workload.num_blocks) if index not in expected_order)
    triton_scores = torch.full(
        (
            workload.batch_size,
            workload.kv_heads,
            workload.q_len,
            workload.num_blocks,
        ),
        -1.0,
        dtype=torch.float32,
    )
    triton_scores[0, 0, 0, expected_order[0]] = 1.0
    triton_scores[0, 0, 0, expected_order[1]] = 1.0 - 2.0e-6
    triton_scores[0, 0, 0, outsider] = 1.0 - 1.0e-6
    _wrong_probs, wrong_indices = topk_common._finalize_topk_from_block_scores(
        triton_scores,
        workload,
    )
    assert not torch.equal(wrong_indices, expected_indices)

    def fake_triton_scores(
        q_group: torch.Tensor,
        block_k: torch.Tensor,
        active_workload: TopKKernelWorkload,
    ) -> torch.Tensor:
        assert q_group.dtype == torch.float32
        assert block_k.dtype == torch.float32
        assert active_workload is workload
        return triton_scores

    monkeypatch.setattr(
        topk_common,
        "_run_triton_group_block_scores",
        fake_triton_scores,
    )

    actual_probs, actual_indices = topk_common.TritonTopKSelectionFunction.apply(
        q,
        k,
        workload,
    )

    assert torch.equal(actual_indices, expected_indices)
    torch.testing.assert_close(actual_probs, expected_probs, rtol=0.0, atol=0.0)


def test_cuda_top_k_forward_scores_reduced_query_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = (REPO_ROOT / "labs" / "top_k_kernel" / "top_k_kernel_common.py").read_text(
        encoding="utf-8"
    )
    cutlass_section = source.split("def _run_cutlass_reduced_group_block_scores", maxsplit=1)[1].split(
        "def _validate_cuda_backend_workload",
        maxsplit=1,
    )[0]
    forward_section = source.split("class CudaTopKSelectionFunction", maxsplit=1)[1].split(
        "def backward",
        maxsplit=1,
    )[0]
    refinement_section = source.split(
        "def _finalize_topk_with_dense_rank_refinement",
        maxsplit=1,
    )[1].split("def _validate_cuda_backend_workload", maxsplit=1)[0]

    assert "q_groups = q_sum.reshape(" in cutlass_section
    assert ".to(dtype=torch.float16)" not in cutlass_section
    assert "block_k_tile = block_groups[group_idx].contiguous()" in cutlass_section
    assert "block_k_tile.contiguous()" not in cutlass_section
    assert "torch.mul(dense_chunk, workload.scale, out=group_scores[q_start:q_end])" in cutlass_section
    assert "needs_backward = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])" in forward_section
    assert "use_cutlass=True" in forward_section
    assert "_run_cutlass_group_block_scores(q_group, block_k, workload)" not in forward_section
    assert "ctx.save_for_backward()" in forward_section
    assert refinement_section.count("torch.topk(") == 1
    assert "candidate_count = min(workload.top_k + 1, workload.num_blocks)" in refinement_section
    assert "ranked_values[..., : workload.top_k]" in refinement_section
    assert "ranked_indices[..., : workload.top_k]" in refinement_section

    workload = TopKKernelWorkload(
        batch_size=1,
        heads=2,
        kv_heads=1,
        q_len=4,
        compressed_k_len=8,
        head_dim=8,
        top_k=2,
        selection_block_size=4,
        mode="fwd_bwd",
        dtype=torch.float16,
    )
    seen: list[tuple[torch.Size, torch.Size]] = []

    def fake_cutlass_reduced_group_block_scores(
        q_sum: torch.Tensor,
        block_k: torch.Tensor,
        active_workload: TopKKernelWorkload,
    ) -> torch.Tensor:
        assert active_workload is workload
        seen.append((q_sum.shape, block_k.shape))
        values = torch.arange(
            workload.batch_size * workload.kv_heads * workload.q_len * workload.num_blocks,
            dtype=torch.float32,
        )
        return values.view(
            workload.batch_size,
            workload.kv_heads,
            workload.q_len,
            workload.num_blocks,
        )

    monkeypatch.setattr(
        topk_common,
        "_run_cutlass_reduced_group_block_scores",
        fake_cutlass_reduced_group_block_scores,
    )

    q = torch.randn(
        workload.batch_size,
        workload.heads,
        workload.q_len,
        workload.head_dim,
        dtype=torch.float16,
    )
    k = torch.randn(
        workload.batch_size,
        workload.kv_heads,
        workload.compressed_k_len,
        workload.head_dim,
        dtype=torch.float16,
    )

    probs, _indices = topk_common.CudaTopKSelectionFunction.apply(q, k, workload)
    reduced_q_shape = (
        workload.batch_size,
        workload.kv_heads,
        workload.q_len,
        workload.head_dim,
    )
    block_k_shape = (
        workload.batch_size,
        workload.kv_heads,
        workload.num_blocks,
        workload.head_dim,
    )
    assert seen == [(torch.Size(reduced_q_shape), torch.Size(block_k_shape))]
    assert not probs.requires_grad

    seen.clear()
    q_with_grad = q.detach().clone().requires_grad_(True)
    probs_with_grad, _indices_with_grad = topk_common.CudaTopKSelectionFunction.apply(
        q_with_grad,
        k,
        workload,
    )
    assert seen == [(torch.Size(reduced_q_shape), torch.Size(block_k_shape))]
    assert probs_with_grad.requires_grad


@CUDA_REQUIRED
def test_forward_benchmark_uses_inference_mode_without_output_clones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench = TopKKernelBenchmark(backend="baseline", label="baseline_topk_runtime_test")
    bench.apply_target_overrides(
        [
            "--batch-size",
            "1",
            "--heads",
            "2",
            "--kv-heads",
            "1",
            "--q-len",
            "64",
            "--compressed-k-len",
            "64",
            "--head-dim",
            "32",
            "--top-k",
            "4",
            "--selection-block-size",
            "16",
            "--mode",
            "forward",
            "--dtype",
            "fp16",
        ]
    )

    bench.setup()
    try:
        probs = torch.randn(1, 2, 64, 4, device="cuda", dtype=torch.float32)
        indices = torch.zeros(1, 2, 64, 4, device="cuda", dtype=torch.long)
        calls = 0

        def fake_select(
            q: torch.Tensor,
            k: torch.Tensor,
            workload: topk_common.TopKKernelWorkload,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal calls
            calls += 1
            assert q is bench.inputs.q
            assert k is bench.inputs.k
            assert workload is bench.workload
            assert torch.is_inference_mode_enabled()
            return probs, indices

        monkeypatch.setattr(topk_common, "baseline_top_k_select", fake_select)

        bench.benchmark_fn()

        assert calls == 1
        assert bench.outputs is not None
        assert bench.outputs.probs.data_ptr() == probs.data_ptr()
        assert bench.outputs.indices.data_ptr() == indices.data_ptr()
    finally:
        bench.teardown()


@pytest.mark.parametrize("backend", ("cuda", "triton"))
def test_top_k_reports_one_refined_row_and_the_full_dense_work(backend, monkeypatch) -> None:
    monkeypatch.setattr(topk_common, "resolve_device", lambda: torch.device("cpu"))
    workload = TopKKernelWorkload(
        batch_size=2, heads=4, kv_heads=2, q_len=2, compressed_k_len=4,
        head_dim=8, top_k=2, selection_block_size=1,
    )
    benchmark = TopKKernelBenchmark(backend=backend, label="cpu_refinement_receipt")
    benchmark.story_metadata = {"pair_role": "comparison"}
    benchmark.workload = workload
    q = torch.zeros((2, 4, 2, 8), dtype=torch.float16)
    k = torch.zeros((2, 2, 4, 8), dtype=torch.float16)
    q[..., 0] = 1
    k[..., 0] = torch.tensor([4, 3, 2, 1], dtype=torch.float16)
    benchmark.inputs = topk_common.TopKKernelInputs(q, k, torch.empty(0))
    dense_select = topk_common.baseline_top_k_select
    dense_calls = []
    count_calls = []

    def track_dense(queries, keys, config):
        dense_calls.append((queries.shape, keys.shape))
        return dense_select(queries, keys, config)

    if backend == "cuda":
        original_scores = topk_common._run_cuda_reduced_group_block_scores
        monkeypatch.setattr(
            topk_common, "_run_cuda_reduced_group_block_scores",
            lambda queries, keys, config, *, use_cutlass: original_scores(queries, keys, config),
        )
    else:
        monkeypatch.setattr(
            topk_common, "_run_triton_group_block_scores",
            lambda grouped, blocks, config: grouped.sum(dim=3) @ blocks.transpose(-1, -2) * config.scale,
        )
    monkeypatch.setattr(topk_common, "baseline_top_k_select", track_dense)
    original_count = torch.count_nonzero

    def track_count(rows):
        count_calls.append(rows.shape)
        return original_count(rows)

    monkeypatch.setattr(torch, "count_nonzero", track_count)

    benchmark.benchmark_fn()
    assert benchmark.get_story_metadata() == {"pair_role": "comparison"}

    for ambiguous in (False, True, False):
        q[1, 2:, 1, 0] = 0 if ambiguous else 1
        expected_probs, expected_indices = dense_select(q, k, workload)
        benchmark.prepare_timed_iteration()
        previous_count_calls = len(count_calls)
        benchmark.benchmark_fn()
        assert len(count_calls) == previous_count_calls
        benchmark.finalize_iteration_metrics()
        torch.testing.assert_close(benchmark.outputs.probs, expected_probs, rtol=0, atol=0)
        assert torch.equal(benchmark.outputs.indices, expected_indices)

    assert dense_calls == [(q.shape, k.shape)]
    assert count_calls == [torch.Size((2, 2, 2))]
    benchmark.capture_verification_payload()
    benchmark.prepare_timed_iteration()
    benchmark.benchmark_fn()
    benchmark.finalize_iteration_metrics()
    benchmark.teardown()
    assert benchmark.get_story_metadata() == {
        "pair_role": "comparison",
        "topk.refined_grouped_rows_per_sample": [0, 1, 0],
        "topk.dense_query_rows_per_sample": [0, 16, 0],
    }
