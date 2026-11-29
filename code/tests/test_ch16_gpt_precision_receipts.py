import pytest
import torch

from ch16 import gpt_large_benchmark as gpt


def _small_config() -> gpt.GPTConfig:
    return gpt.GPTConfig(
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        d_model=16,
        d_ff=32,
        max_seq_len=8,
        attention_backend="auto",
    )


def test_cpu_gpt_times_the_resolved_precision_and_attention_paths() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        result = gpt.run_workload(
            _small_config(),
            gpt.Workload(1, 8, "CPU eager"),
            devices=[torch.device("cpu")],
            dtype=torch.float16,
            warmup=1,
            iters=2,
            compile_mode="default",
            skip_compile=True,
            fp8_mode="auto",
        )
    assert result.precision_mode == "none"
    assert result.attention_backend == "sdpa"
    assert result.eager_ms > 0
    assert result.speedup is None


def test_attention_window_cannot_disappear_when_auto_selects_sdpa() -> None:
    config = _small_config()
    config.attention_window = 4
    attention = gpt.MultiheadAttentionBackend(config)
    inputs = torch.randn(1, 8, config.d_model)
    with pytest.raises(ValueError, match="positive attention window requires"):
        attention(inputs)


def test_partition_check_rejects_corrupted_model_outputs(monkeypatch) -> None:
    real_model = gpt.GPTModel

    def create_model(config, *, devices, dtype, fp8_mode):
        model = real_model(config, devices=devices, dtype=dtype, fp8_mode=fp8_mode)
        if len(devices) == 2:
            model.register_forward_hook(lambda _module, _inputs, output: output + 1)
        return model

    monkeypatch.setattr(gpt, "GPTModel", create_model)
    with (
        torch.random.fork_rng(devices=[]),
        pytest.raises(RuntimeError, match="Required max error is below 1e-3"),
    ):
        gpt.validate_multi_gpu_equivalence(
            _small_config(), [torch.device("cpu"), torch.device("cpu")], torch.float16,
        )
