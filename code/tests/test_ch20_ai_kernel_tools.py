from __future__ import annotations

import builtins
import json
import math
import time
from types import SimpleNamespace

import pytest
import torch

from ch20 import ai_kernel_generator as generator
from ch20 import ai_kernel_workflow_tool as workflow
from ch20.kernel_verification_tool import gelu_reference
from ch20.proofwright_verify_tool import ProofWrightAgent, VerificationStatus


def test_cpu_flex_attention_checks_actual_output_without_triton(monkeypatch):
    monkeypatch.setattr(generator, "_DEVICE", torch.device("cuda"))
    original_import = builtins.__import__

    def reject_triton(name, *args, **kwargs):
        if name.split(".")[0] == "triton":
            pytest.fail("Explicit CPU selection must not import Triton")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", reject_triton)
        generator._ensure_environment("cpu")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        max_error = generator.run_once(
            batch=1, heads=2, seqlen=64, head_dim=32, dtype=torch.float32
        )
    assert 0 <= max_error < 1e-4


def test_fp32_flex_attention_reference_uses_a_float64_oracle_on_cpu() -> None:
    torch.manual_seed(0)
    q = torch.randn((1, 2, 8, 64), dtype=torch.float32) * 10
    k = torch.randn_like(q) * 10
    v = torch.randn_like(q) * 10
    scale = 1.0 / math.sqrt(q.shape[-1])

    observed = generator._reference_attention(q, k, v, scale, causal=True)

    logits = torch.einsum("bhqd,bhkd->bhqk", q.double(), k.double())
    logits.mul_(scale)
    q_pos = torch.arange(q.shape[2]).view(1, 1, q.shape[2], 1)
    kv_pos = torch.arange(k.shape[2]).view(1, 1, 1, k.shape[2])
    logits.add_(q_pos, alpha=1.44269504)
    logits.add_(kv_pos, alpha=-1.44269504)
    logits.masked_fill_(kv_pos > q_pos, float("-inf"))
    expected = torch.einsum(
        "bhqk,bhkd->bhqd",
        torch.softmax(logits, dim=-1),
        v.double(),
    ).float()

    legacy_logits = torch.einsum("bhqd,bhkd->bhqk", q, k)
    legacy_logits.mul_(scale)
    legacy_logits.add_(q_pos, alpha=1.44269504)
    legacy_logits.add_(kv_pos, alpha=-1.44269504)
    legacy_logits.masked_fill_(kv_pos > q_pos, float("-inf"))
    legacy = torch.einsum(
        "bhqk,bhkd->bhqd",
        torch.softmax(legacy_logits, dim=-1),
        v,
    )

    torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
    assert torch.count_nonzero(observed - legacy) > 0
    assert generator.get_dtype_tolerances(torch.float32) == (1e-3, 1e-3)


def test_cuda_selection_fails_when_unavailable_without_relabeling_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(generator, "_DEVICE", torch.device("cpu"))

    with pytest.raises(RuntimeError, match="CUDA device not detected"):
        generator._ensure_environment("cuda")
    assert generator._DEVICE.type == "cpu"


@pytest.mark.parametrize(
    ("device", "dtype", "options"),
    [
        ("cuda", torch.float32, {"BACKEND": "TRITON", "FLOAT32_PRECISION": "'ieee'"}),
        ("cuda", torch.bfloat16, None),
        ("cpu", torch.float32, None),
    ],
)
def test_generator_requests_ieee_arithmetic_for_explicit_cuda_fp32(device, dtype, options):
    tensors = [SimpleNamespace(device=torch.device(device), dtype=dtype) for _ in range(3)]
    mask = object()

    def record_kernel_options(q, k, v, *, score_mod, block_mask, scale, kernel_options):
        assert (q, k, v) == tuple(tensors)
        assert score_mod is generator._relative_position_score
        assert block_mask is mask
        assert scale == 0.125
        return kernel_options

    assert generator._run_attention(record_kernel_options, *tensors, 0.125, mask) == options


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
def test_compiled_cuda_fp32_attention_matches_the_float64_reference(monkeypatch):
    monkeypatch.setattr(generator, "_COMPILED_FLEX", None)
    monkeypatch.setattr(generator, "_DEVICE", torch.device("cuda"))
    generator._ensure_environment("cuda")
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(42)
        error = generator.run_once(
            batch=1, heads=2, seqlen=256, head_dim=64, dtype=torch.float32,
        )
    assert math.isfinite(error)


def test_cpu_and_cuda_attention_do_not_share_the_compiled_cache(monkeypatch):
    monkeypatch.setattr(generator, "_DEVICE", torch.device("cpu"))
    monkeypatch.setattr(generator, "_COMPILED_FLEX", None)
    monkeypatch.setattr(generator, "dynamo_config", None)
    compile_calls = []
    compiled = object()

    def compile_attention(fn, **kwargs):
        compile_calls.append((fn, kwargs))
        return compiled

    monkeypatch.setattr(torch, "compile", compile_attention)

    assert generator._flex_attention_callable() is generator.flex_attention
    assert generator._COMPILED_FLEX is None
    generator._DEVICE = torch.device("cuda", 0)
    assert generator._flex_attention_callable() is compiled
    generator._ensure_environment("cpu")
    assert generator._flex_attention_callable() is generator.flex_attention
    generator._DEVICE = torch.device("cuda", 0)
    assert generator._flex_attention_callable() is compiled
    assert compile_calls == [(generator.flex_attention, {"fullgraph": True, "dynamic": True})]


def test_timed_cpu_attention_reuses_the_prepared_block_mask(monkeypatch):
    monkeypatch.setattr(generator, "_DEVICE", torch.device("cpu"))
    original_create = generator.create_block_mask
    original_run = generator._run_attention
    created = []
    used = []

    def record_create(*args, **kwargs):
        mask = original_create(*args, **kwargs)
        created.append(mask)
        return mask

    def record_run(attention, q, k, v, scale, mask):
        used.append(mask)
        return original_run(attention, q, k, v, scale, mask)

    monkeypatch.setattr(generator, "create_block_mask", record_create)
    monkeypatch.setattr(generator, "_run_attention", record_run)
    generator.benchmark(batch=1, heads=2, seqlen=64, head_dim=32, dtype=torch.float32, repeat=2)

    (mask,) = created
    assert len(used) == 5
    assert all(used_mask is mask for used_mask in used)


def test_proofwright_separates_simulation_from_sampled_gelu_evidence(monkeypatch):
    agent = ProofWrightAgent(device="cpu")
    spec = agent._generate_spec_from_kernel(workflow.KERNEL_SOURCE)
    times = iter((10.0, 10.001, 20.0, 20.002))
    with monkeypatch.context() as context:
        context.setattr(time, "perf_counter", lambda: next(times))
        memory = agent.verify_memory_safety(workflow.KERNEL_SOURCE, spec)
        thread = agent.verify_thread_safety(workflow.KERNEL_SOURCE, spec)

    assert memory.status is thread.status is VerificationStatus.UNKNOWN
    assert memory.evidence == thread.evidence == "simulation"
    assert memory.verification_time_ms == pytest.approx(1)
    assert thread.verification_time_ms == pytest.approx(2)

    numerical = agent.verify_semantic_correctness(workflow._gelu_kernel, gelu_reference, [(2, 2)], "cpu")
    assert numerical.status is VerificationStatus.SAMPLED_PASS
    assert numerical.evidence == "sampled"
    assert numerical.sample_count == 5
    report = agent.generate_verification_report()
    assert report["summary"]["proven"] == 0
    assert report["summary"]["simulated"] == 2
    assert report["sampled_comparison_passed"] is True
    assert report["verification_complete"] is False
    assert report["formal_proof"] is False


def test_workflow_rejects_a_faulty_gelu_result_on_real_cpu_checks(monkeypatch, capsys):
    monkeypatch.setattr(generator, "_DEVICE", torch.device("cuda"))
    monkeypatch.setattr(
        workflow, "_parse_args",
        lambda: SimpleNamespace(device="cpu", dtype="fp32", batch=1, heads=2, seqlen=64, head_dim=32, output_json=None),
    )
    candidate = workflow._gelu_kernel
    monkeypatch.setattr(workflow, "_gelu_kernel", lambda x: candidate(x) + 0.25)

    assert workflow.main() == 1

    result = json.loads(capsys.readouterr().out)
    assert result["kernel_candidate"]["max_abs_error"] < 1e-4
    assert result["manual_verification"]["random_tests"]["passed"] is False
    assert result["proofwright_verification"]["semantic_correctness"]["status"] == "refuted"
    assert result["proofwright_verification"]["semantic_correctness"]["has_counterexample"] is True
    assert result["proofwright_verification"]["formal_proof"] is False
    assert result["sampled_checks_passed"] is False
