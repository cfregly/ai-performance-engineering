from __future__ import annotations

import inspect
from types import SimpleNamespace

import torch

import labs.flashattention4.flashattention4_common as flash_common
from core.benchmark.verification import verification_input_seed
from labs.flashattention4.baseline_flashattention4_dense import (
    BaselineFlashAttention4DenseBenchmark,
)
from labs.flashattention4.optimized_best_available_attention_alibi import (
    OptimizedBestAvailableAttentionAlibiBenchmark,
)
from labs.flashattention4.flashattention4_common import (
    FlashAttention4Inputs,
    FlashAttention4Config,
    _ALIBI_DISTANCE_CACHE,
    _ALIBI_SLOPE_CACHE,
    _DENSE_MASK_POSITION_CACHE,
    _alibi_distance_for,
    _dense_mask_positions_for,
    _experimental_windowed_skip_reason,
    best_available_candidate_providers,
    build_alibi_slopes,
    build_flashattention4_mode_table_payload,
    build_reference_inputs,
    build_dense_attention_mask,
    count_nonmasked_attention_elements,
    emit_flashattention4_mode_table_artifacts,
    estimate_attention_forward_flops,
    flashattention4_claim_type_id,
    flashattention4_provider_id,
    reference_attention,
    resolve_flashattention4_mode_decision,
    select_lowest_latency_provider,
)


def test_flash_backend_value_is_accepted_by_pytorch_kernel_options(monkeypatch) -> None:
    from torch.nn.attention.flex_attention import _apply_kernel_options

    query = torch.zeros(1, 1, 4, 8)
    monkeypatch.setattr(flash_common, "_device_is_blackwell", lambda _device: True)
    providers = flash_common.get_flashattention4_candidate_kernel_options(
        FlashAttention4Config(), device=query.device,
    )
    options = _apply_kernel_options(query, query, query, False, providers["flash_backend"])
    assert options["BACKEND"] == "FLASH"
    assert options["FLOAT32_PRECISION"] == "'ieee'"


def test_flash_backend_adapts_128_block_mask_to_256_without_touching_flex_providers(
    monkeypatch,
) -> None:
    seen_block_sizes: list[int] = []

    def _fake_build_block_mask(config, *, device):
        seen_block_sizes.append(config.block_size)
        return SimpleNamespace(block_size=config.block_size)

    monkeypatch.setattr(flash_common, "build_flex_block_mask", _fake_build_block_mask)
    cfg = FlashAttention4Config(batch=1, heads=2, seq_len=512, head_dim=64, mode="windowed", block_size=128)
    sentinel_mask = SimpleNamespace(block_size=128)
    inputs = FlashAttention4Inputs(
        q=torch.zeros(1, 2, 512, 64),
        k=torch.zeros(1, 2, 512, 64),
        v=torch.zeros(1, 2, 512, 64),
        dense_mask=None,
        block_mask=sentinel_mask,
        alibi_slopes=None,
        softcap_scale=None,
        mode="windowed",
        window_size=256,
        block_size=128,
    )

    flex_inputs = flash_common._inputs_for_provider(inputs, cfg, provider="flex_tma")
    assert flex_inputs is inputs
    assert seen_block_sizes == []

    flash_inputs = flash_common._inputs_for_provider(inputs, cfg, provider="flash_backend")
    assert seen_block_sizes == [256]
    assert flash_inputs.block_size == 256
    assert flash_inputs.block_mask.block_size == 256
    assert flash_inputs.q is inputs.q


def test_dense_attention_mask_for_windowed_mode_is_causal_and_bounded() -> None:
    _DENSE_MASK_POSITION_CACHE.clear()
    mask = build_dense_attention_mask(
        "windowed",
        seq_len=8,
        window_size=3,
        device=torch.device("cpu"),
    )
    first_q_idx, first_kv_idx = _dense_mask_positions_for(8, torch.device("cpu"))
    second_mask = build_dense_attention_mask(
        "windowed",
        seq_len=8,
        window_size=3,
        device=torch.device("cpu"),
    )
    second_q_idx, second_kv_idx = _dense_mask_positions_for(8, torch.device("cpu"))

    assert mask is not None
    assert second_mask is not None
    assert second_mask.data_ptr() != mask.data_ptr()
    assert second_q_idx.data_ptr() == first_q_idx.data_ptr()
    assert second_kv_idx.data_ptr() == first_kv_idx.data_ptr()
    torch.testing.assert_close(mask, second_mask)
    mask_2d = mask[0, 0]
    assert bool(mask_2d[3, 3])
    assert bool(mask_2d[3, 1])
    assert not bool(mask_2d[3, 0])
    assert not bool(mask_2d[3, 4])


def test_reference_inputs_follow_verification_seed_without_changing_default() -> None:
    config = FlashAttention4Config(batch=1, heads=2, seq_len=8, head_dim=4, mode="dense")
    arguments = {"device": torch.device("cpu"), "include_block_mask": False}
    original = build_reference_inputs(config, **arguments)

    def with_seed(seed: int) -> FlashAttention4Inputs:
        token = verification_input_seed.set(seed)
        try:
            return build_reference_inputs(config, **arguments)
        finally:
            verification_input_seed.reset(token)

    first = with_seed(42)
    repeated = with_seed(42)
    different = with_seed(1042)
    restored = build_reference_inputs(config, **arguments)
    for name in ("q", "k", "v"):
        torch.testing.assert_close(getattr(first, name), getattr(repeated, name), atol=0, rtol=0)
        assert not torch.equal(getattr(first, name), getattr(different, name))
        torch.testing.assert_close(getattr(original, name), getattr(restored, name), atol=0, rtol=0)


def test_reference_attention_runs_for_softcap_mode_on_cpu() -> None:
    source = inspect.getsource(reference_attention)
    assert "scores.addcmul_(" in source
    assert "scores.div_(inputs.softcap_scale).tanh_().mul_(inputs.softcap_scale)" in source
    assert 'scores.masked_fill_(~inputs.dense_mask, float("-inf"))' in source
    assert "scores = scores - inputs.alibi_slopes" not in source
    assert "scores = inputs.softcap_scale * torch.tanh" not in source
    assert "scores = scores.masked_fill(" not in source

    cfg = FlashAttention4Config(
        batch=1,
        heads=2,
        seq_len=8,
        head_dim=4,
        mode="softcap",
        dtype=torch.float32,
    )
    inputs = build_reference_inputs(cfg, device=torch.device("cpu"), include_block_mask=False)
    output = reference_attention(inputs)
    assert output.shape == (1, 2, 8, 4)
    assert output.dtype == torch.float32


def test_reference_attention_reuses_alibi_distance_cache_on_cpu() -> None:
    cfg = FlashAttention4Config(
        batch=1,
        heads=2,
        seq_len=8,
        head_dim=4,
        mode="alibi",
        dtype=torch.float32,
    )
    _ALIBI_DISTANCE_CACHE.clear()
    _ALIBI_SLOPE_CACHE.clear()
    inputs = build_reference_inputs(cfg, device=torch.device("cpu"), include_block_mask=False)

    first = reference_attention(inputs)
    first_distance = _alibi_distance_for(cfg.seq_len, inputs.q.device)
    first_slopes = build_alibi_slopes(cfg.heads, device=inputs.q.device)
    second = reference_attention(inputs)
    second_distance = _alibi_distance_for(cfg.seq_len, inputs.q.device)
    second_slopes = build_alibi_slopes(cfg.heads, device=inputs.q.device)

    assert second_distance.data_ptr() == first_distance.data_ptr()
    assert second_slopes.data_ptr() == first_slopes.data_ptr()
    assert inputs.alibi_slopes is not None
    assert first_slopes.data_ptr() == inputs.alibi_slopes.data_ptr()
    torch.testing.assert_close(first, second)


def test_attention_flop_count_matches_dense_and_causal_conventions() -> None:
    dense_nonmasked = count_nonmasked_attention_elements(
        "dense",
        q_seq_len=8,
        kv_seq_len=8,
    )
    causal_nonmasked = count_nonmasked_attention_elements(
        "causal",
        q_seq_len=8,
        kv_seq_len=8,
    )
    assert dense_nonmasked == 64
    assert causal_nonmasked == 36

    dense_flops = estimate_attention_forward_flops(
        batch=2,
        heads=4,
        q_seq_len=8,
        kv_seq_len=8,
        head_dim=16,
        mode="dense",
    )
    causal_flops = estimate_attention_forward_flops(
        batch=2,
        heads=4,
        q_seq_len=8,
        kv_seq_len=8,
        head_dim=16,
        mode="causal",
    )
    assert dense_flops == 4 * 2 * 4 * 16 * 64
    assert causal_flops == 4 * 2 * 4 * 16 * 36


def test_nonmasked_attention_count_closed_form_matches_brute_force() -> None:
    def brute_causal(q_seq_len: int, kv_seq_len: int) -> int:
        return sum(min(kv_seq_len, q_idx + 1) for q_idx in range(q_seq_len))

    def brute_windowed(q_seq_len: int, kv_seq_len: int, window_size: int) -> int:
        total = 0
        for q_idx in range(q_seq_len):
            upper = min(kv_seq_len - 1, q_idx)
            lower = max(0, q_idx - window_size + 1)
            total += max(0, upper - lower + 1)
        return total

    for q_seq_len in (0, 1, 2, 8, 9, 16):
        for kv_seq_len in (0, 1, 3, 8, 11, 16):
            assert count_nonmasked_attention_elements(
                "causal",
                q_seq_len=q_seq_len,
                kv_seq_len=kv_seq_len,
            ) == brute_causal(q_seq_len, kv_seq_len)
            for window_size in (1, 2, 3, 8, 32):
                assert count_nonmasked_attention_elements(
                    "windowed",
                    q_seq_len=q_seq_len,
                    kv_seq_len=kv_seq_len,
                    window_size=window_size,
                ) == brute_windowed(q_seq_len, kv_seq_len, window_size)
                assert count_nonmasked_attention_elements(
                    "alibi_windowed",
                    q_seq_len=q_seq_len,
                    kv_seq_len=kv_seq_len,
                    window_size=window_size,
                ) == brute_windowed(q_seq_len, kv_seq_len, window_size)


def test_windowed_nonmasked_count_respects_window_size() -> None:
    count = count_nonmasked_attention_elements(
        "windowed",
        q_seq_len=8,
        kv_seq_len=8,
        window_size=3,
    )
    assert count == 21


def test_best_available_candidates_include_cudnn_for_dense_and_causal() -> None:
    assert best_available_candidate_providers("dense", include_flash_backend=True) == ("cudnn_sdpa",)
    assert best_available_candidate_providers("causal", include_flash_backend=False) == ("cudnn_sdpa",)


def test_best_available_candidates_exclude_cudnn_for_flex_only_modes() -> None:
    assert best_available_candidate_providers("alibi", include_flash_backend=True) == (
        "flash_backend",
        "flex_tma",
        "flex_compiled",
    )
    assert best_available_candidate_providers("softcap", include_flash_backend=False) == (
        "flex_tma",
        "flex_compiled",
    )


def test_select_lowest_latency_provider_prefers_smallest_median() -> None:
    winner = select_lowest_latency_provider(
        {
            "flash_backend": 0.92,
            "cudnn_sdpa": 0.54,
            "flex_tma": 0.81,
        }
    )
    assert winner == "cudnn_sdpa"


def test_best_available_timing_callbacks_bind_each_candidate(monkeypatch) -> None:
    inputs = SimpleNamespace(
        q=torch.empty(0),
        k=torch.empty(0),
        v=torch.empty(0),
    )
    providers = ("flex_tma", "flex_compiled")
    callbacks = []

    monkeypatch.setattr(
        flash_common,
        "get_flashattention4_candidate_kernel_options",
        lambda config, device: {provider: {} for provider in providers},
    )
    monkeypatch.setattr(
        flash_common,
        "best_available_candidate_providers",
        lambda mode, include_flash_backend: providers,
    )

    def _fake_compile(inputs, config, *, provider):
        return flash_common.FlashAttention4Kernel(
            fn=lambda q, k, v, provider=provider: provider,
            provider=provider,
            kernel_options={},
            notes=(),
        )

    monkeypatch.setattr(flash_common, "compile_flashattention4_provider", _fake_compile)
    monkeypatch.setattr(
        flash_common,
        "_candidate_matches_reference",
        lambda inputs, kernel, reference_output: (True, reference_output, "ok"),
    )

    def _capture_callback(callback, *, warmup, iterations):
        callbacks.append(callback)
        return SimpleNamespace(median_ms=float(len(callbacks)))

    monkeypatch.setattr(flash_common, "measure_flashattention4_latency", _capture_callback)

    flash_common.resolve_best_available_attention_kernel(
        inputs,
        flash_common.FlashAttention4Config(mode="alibi"),
        selection_warmup=0,
        selection_iterations=1,
    )

    assert [callback() for callback in callbacks] == list(providers)


def test_auto_flex_mode_uses_measured_provider_selection(monkeypatch) -> None:
    selected_kernel = flash_common.FlashAttention4Kernel(
        fn=lambda q, k, v: q,
        provider="flex_tma",
        kernel_options={"USE_TMA": True},
        notes=(),
    )
    selection = flash_common.FlashAttention4Selection(
        kernel=selected_kernel,
        candidate_median_ms={"flash_backend": 1.1, "flex_tma": 0.9},
        candidate_errors={},
    )
    monkeypatch.setattr(
        flash_common,
        "resolve_best_available_attention_kernel",
        lambda inputs, config: selection,
    )

    resolved = flash_common.resolve_flashattention4_kernel(
        SimpleNamespace(),
        flash_common.FlashAttention4Config(mode="alibi", backend="auto"),
    )

    assert resolved is selected_kernel


def test_provider_id_encoding_is_stable() -> None:
    assert flashattention4_provider_id("cudnn_sdpa") == 1.0
    assert flashattention4_provider_id("flash_backend") == 2.0
    assert flashattention4_provider_id("flex_tma") == 3.0
    assert flashattention4_provider_id("flex_compiled") == 4.0
    assert flashattention4_provider_id("eager_flex") == 5.0
    assert flashattention4_provider_id("unknown") == 0.0


def test_claim_type_encoding_and_mode_decision_payload() -> None:
    assert flashattention4_claim_type_id("educational") == 1.0
    assert flashattention4_claim_type_id("absolute") == 2.0
    assert flashattention4_claim_type_id("reproduction") == 3.0
    assert flashattention4_claim_type_id("unknown") == 0.0

    decision = resolve_flashattention4_mode_decision("dense")
    assert decision.recommended_backend == "cudnn_sdpa"
    assert decision.recommended_claim_type == "absolute"

    payload = build_flashattention4_mode_table_payload(
        current_mode="alibi",
        run_claim_type="educational",
        target_label="labs/flashattention4:flashattention4",
        selected_provider="flex_tma",
    )
    assert payload["current_run"]["recommended_backend_for_mode"] == "flex_tma"
    assert payload["current_run"]["run_claim_type"] == "educational"
    assert payload["current_run"]["selected_provider"] == "flex_tma"


def test_emit_mode_table_artifacts_writes_json_and_markdown(tmp_path) -> None:
    config = SimpleNamespace(
        subprocess_stderr_dir=str(tmp_path),
        profiling_output_dir=None,
        target_label="labs/flashattention4:best_available_attention",
    )
    paths = emit_flashattention4_mode_table_artifacts(
        config,
        current_mode="dense",
        run_claim_type="absolute",
        selected_provider="cudnn_sdpa",
    )
    assert paths is not None

    json_path = tmp_path / "flashattention4_mode_table__labs_flashattention4_best_available_attention__dense.json"
    md_path = tmp_path / "flashattention4_mode_table__labs_flashattention4_best_available_attention__dense.md"
    assert paths["json"] == str(json_path)
    assert paths["markdown"] == str(md_path)
    assert json_path.exists()
    assert md_path.exists()
    assert '"recommended_backend_for_mode": "cudnn_sdpa"' in json_path.read_text()
    assert "| dense | absolute | cudnn_sdpa |" in md_path.read_text()


def test_explicit_mode_targets_override_default_mode() -> None:
    dense_bench = BaselineFlashAttention4DenseBenchmark()
    alibi_bench = OptimizedBestAvailableAttentionAlibiBenchmark()
    assert dense_bench.config.mode == "dense"
    assert alibi_bench.config.mode == "alibi"


def test_experimental_windowed_skip_reason_requires_nonfinite_failures() -> None:
    assert _experimental_windowed_skip_reason(
        "windowed",
        {"flash_backend": "failed correctness smoke test: non-finite output"},
    ) is not None
    assert _experimental_windowed_skip_reason(
        "windowed",
        {"flash_backend": "failed correctness smoke test: max_diff=1.23"},
    ) is None
    assert _experimental_windowed_skip_reason(
        "causal",
        {"flash_backend": "failed correctness smoke test: non-finite output"},
    ) is None


def test_flashattention_capture_keeps_the_full_output_and_attention_mask() -> None:
    bench = BaselineFlashAttention4DenseBenchmark()
    bench.inputs = FlashAttention4Inputs(
        q=torch.randn(2, 8, 256, 32),
        k=torch.randn(2, 8, 256, 32),
        v=torch.randn(2, 8, 256, 32),
        dense_mask=torch.tril(torch.ones(256, 256, dtype=torch.bool)),
        block_mask=None,
        alibi_slopes=None,
        softcap_scale=None,
        mode="dense",
        window_size=256,
        block_size=128,
    )
    bench.output = torch.randn(2, 8, 256, 32)
    bench._verify_output_buffer = torch.empty_like(bench.output)

    bench.capture_verification_payload()

    verify_output = bench.get_verify_output()
    torch.testing.assert_close(verify_output, bench.output)
    torch.testing.assert_close(bench.get_verify_inputs()["attention_mask"], bench.inputs.dense_mask)
    before = verify_output.clone()
    bench.output[-1, -1, -1, -1] += 3.0
    bench.capture_verification_payload()
    assert not torch.equal(bench.get_verify_output(), before)


def test_flashattention_output_tolerance_rejects_zero_and_passes_verify_runner() -> None:
    from core.benchmark.verification import ToleranceSpec
    from core.benchmark.verify_runner import VerifyRunner

    bench = BaselineFlashAttention4DenseBenchmark()
    cfg = FlashAttention4Config(batch=1, heads=2, seq_len=64, head_dim=32, mode="dense")
    inputs = build_reference_inputs(cfg, device=torch.device("cpu"), include_block_mask=False)
    bench.config = cfg
    bench.inputs = inputs
    bench.output = reference_attention(inputs)
    bench._verify_output_buffer = torch.empty(
        inputs.q.shape, device=torch.device("cpu"), dtype=torch.float32
    )
    bench.capture_verification_payload()

    rtol, atol = bench.get_output_tolerance()
    assert (rtol, atol) == flash_common.FLASHATTENTION4_OUTPUT_TOLERANCE
    tol = ToleranceSpec(rtol=rtol, atol=atol)
    verify_out = bench.get_verify_output()
    runner = VerifyRunner()
    passed = runner._compare_outputs(
        {"output": verify_out},
        {"output": verify_out.clone()},
        tolerance=tol,
        require_discriminating_tolerance=True,
    )
    assert passed.passed, passed.rejection_reason
    zeros_rejected = runner._compare_outputs(
        {"output": verify_out},
        {"output": torch.zeros_like(verify_out)},
        tolerance=tol,
        require_discriminating_tolerance=True,
    )
    assert not zeros_rejected.passed
