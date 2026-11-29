"""CPU regressions for attributed GPU energy measurement windows."""

# ruff: noqa: N801, N802, N818 -- fake methods mirror pynvml's public API.

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ch03 import power_perf_watt_tool, power_tuning_tool
from ch16 import gpt_large_benchmark as gpt
from core.utils import power_sampling
from scripts import precision_power_sweep

GPU_UUIDS = {
    0: "GPU-00000000-0000-0000-0000-000000000010",
    1: "GPU-00000000-0000-0000-0000-000000000020",
}


class FakeNvml:
    class NVMLError_NotSupported(Exception):
        pass

    def __init__(self, *, energy_millijoules=None, energy_supported=True):
        self.energy_millijoules = {
            index: list(values) for index, values in (energy_millijoules or {}).items()
        }
        self.energy_supported = energy_supported
        self.events = []
        self.sessions = 0

    def nvmlInit(self):
        self.sessions += 1

    def nvmlShutdown(self):
        self.sessions -= 1

    def nvmlDeviceGetHandleByIndex(self, index):
        self.events.append(("handle", index))
        return index

    def nvmlDeviceGetUUID(self, handle):
        return GPU_UUIDS[handle]

    def nvmlDeviceGetPowerUsage(self, handle):
        self.events.append(("power", handle))
        return 100_000 + 10_000 * handle

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        self.events.append(("energy", handle))
        if not self.energy_supported:
            raise self.NVMLError_NotSupported()
        return self.energy_millijoules[handle].pop(0)


def test_cumulative_energy_is_attributed_to_the_selected_uuid(monkeypatch) -> None:
    nvml = FakeNvml(energy_millijoules={1: [1_000_000, 1_035_000]})
    monkeypatch.setattr(power_sampling, "pynvml", nvml)

    def measured_work():
        nvml.events.append(("work", 1))
        return "done"

    with power_sampling.PowerSampler([1], interval=10.0) as sampler:
        result, elapsed_s, metrics = power_sampling.measure_powered_work(
            sampler,
            measured_work,
            work_units=70.0,
            work_unit="token",
        )

    assert result == "done"
    assert elapsed_s > 0
    assert metrics["measurement_valid"] is True
    assert metrics["energy_source"] == "nvml_total_energy"
    assert metrics["energy_joules"] == pytest.approx(35.0)
    assert metrics["work_units"] == 70.0
    assert metrics["work_unit"] == "token"
    assert len(metrics["per_device"]) == 1
    device_metrics = metrics["per_device"][0]
    assert device_metrics["gpu_index"] == 1
    assert device_metrics["device_uuid"] == GPU_UUIDS[1]
    assert device_metrics["energy_joules"] == pytest.approx(35.0)
    assert [event for event in nvml.events if event[0] in {"energy", "work"}] == [
        ("energy", 1),
        ("work", 1),
        ("energy", 1),
    ]
    assert nvml.sessions == 0


def test_short_window_withholds_unsupported_sampled_energy(monkeypatch) -> None:
    nvml = FakeNvml(energy_supported=False)
    monkeypatch.setattr(power_sampling, "pynvml", nvml)

    with power_sampling.PowerSampler([0], interval=10.0) as sampler:
        _, _, metrics = power_sampling.measure_powered_work(
            sampler,
            lambda: None,
            work_units=1.0,
            work_unit="operation",
        )

    assert metrics["measurement_valid"] is False
    assert metrics["energy_joules"] is None
    assert metrics["avg_watts"] is None
    assert metrics["max_watts"] is None
    assert "NVML cumulative energy is not supported" in metrics["measurement_reason"]


def test_power_samples_remain_diagnostic_even_with_a_long_window(monkeypatch) -> None:
    nvml = FakeNvml(energy_supported=False)
    monkeypatch.setattr(power_sampling, "pynvml", nvml)

    with power_sampling.PowerSampler([0], interval=0.1) as sampler:
        sampler.samples = [
            (index * 0.1, [100.0], 100.0)
            for index in range(41)
        ]
        sampler._sample_monotonic_s = [sample[0] for sample in sampler.samples]
        sampler._energy_start = sampler._read_total_energy()
        sampler._energy_end = sampler._read_total_energy()
        metrics = sampler._build_metrics(
            work_elapsed_s=4.0,
            work_units=10.0,
            work_unit="operation",
            completed=True,
            require_valid_energy=True,
        )

    assert metrics["sample_intervals"] == 40
    assert metrics["sampled_avg_watts"] == 100.0
    assert metrics["measurement_valid"] is False
    assert metrics["energy_source"] is None
    assert metrics["energy_joules"] is None


class RecordingSampler:
    def __init__(self, metrics=None):
        self.events = []
        self._metrics = metrics or {
            "measurement_valid": True,
            "energy_joules": 1.0,
            "avg_watts": 1.0,
        }
        self.last_metrics = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return None

    @contextmanager
    def control_power_limit(self, gpu_index):
        yield lambda limit_watts: None

    def start(self, **kwargs):
        self.events.append(("start", kwargs))
        self.last_metrics = None

    def stop(self, **kwargs):
        self.events.append(("stop", kwargs))
        self.last_metrics = {**self._metrics, **kwargs}
        return self.last_metrics


def test_power_tuning_warmup_precedes_the_measured_window(monkeypatch) -> None:
    events = []
    sampler = RecordingSampler()
    a = torch.ones(2, 3)
    b = torch.ones(3, 4)

    def matmul(left, right):
        events.append("matmul")
        return torch.ones(left.shape[0], right.shape[1])

    monkeypatch.setattr(torch, "matmul", matmul)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    monkeypatch.setattr(
        sampler,
        "start",
        lambda **kwargs: (
            events.append("start"),
            sampler.events.append(("start", kwargs)),
        ),
    )

    original_stop = sampler.stop

    def stop(**kwargs):
        events.append("stop")
        return original_stop(**kwargs)

    monkeypatch.setattr(sampler, "stop", stop)

    elapsed_s, metrics, output = power_tuning_tool._run_gemm(
        device=torch.device("cuda:0"),
        a=a,
        b=b,
        iterations=3,
        warmup=2,
        sampler=sampler,
    )

    assert output.shape == (2, 4)
    assert elapsed_s > 0
    assert events == [
        "matmul",
        "matmul",
        "sync",
        "start",
        "matmul",
        "matmul",
        "matmul",
        "sync",
        "stop",
    ]
    assert metrics["work_units"] == 144.0
    assert metrics["work_unit"] == "flop"


def test_perf_watt_withholds_efficiency_for_an_invalid_energy_window(monkeypatch, capsys) -> None:
    sampler = RecordingSampler(
        metrics={
            "measurement_valid": False,
            "measurement_reason": "cumulative energy unavailable",
            "energy_joules": None,
            "avg_watts": None,
        }
    )
    real_randn = torch.randn
    monkeypatch.setattr(power_perf_watt_tool, "PowerSampler", lambda *args, **kwargs: sampler)
    monkeypatch.setattr(power_perf_watt_tool, "unwind_on_process_termination", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        torch,
        "randn",
        lambda *shape, device, dtype: real_randn(*shape, dtype=dtype),
    )

    power_perf_watt_tool.run(
        SimpleNamespace(
            m=2,
            n=2,
            k=2,
            iterations=1,
            warmup=0,
            device=0,
            dtype="fp32",
            sample_interval=0.1,
            power_limit_watts=None,
        )
    )

    output = capsys.readouterr().out
    assert "Throughput:" in output
    assert "Energy efficiency: unavailable" in output
    assert "Perf/Watt:" not in output


def test_gpt_power_hook_excludes_warmup_and_counts_timed_tokens() -> None:
    events = []
    sampler = RecordingSampler()

    class Model(nn.Module):
        def forward(self, inputs):
            assert torch.is_inference_mode_enabled()
            events.append("forward")
            return inputs + 1

    @contextmanager
    def precision():
        assert torch.is_inference_mode_enabled()
        events.append("enter precision")
        yield
        events.append("exit precision")

    original_start = sampler.start
    original_stop = sampler.stop

    def start(**kwargs):
        assert torch.is_inference_mode_enabled()
        events.append("start")
        original_start(**kwargs)

    def stop(**kwargs):
        assert torch.is_inference_mode_enabled()
        events.append("stop")
        return original_stop(**kwargs)

    sampler.start = start
    sampler.stop = stop
    metrics, output = gpt.benchmark_model(
        Model(),
        torch.ones(2, 3),
        warmup=2,
        iters=3,
        devices=[torch.device("cpu")],
        precision_ctx_factory=precision,
        power_sampler=sampler,
    )

    assert output.shape == (2, 3)
    assert metrics["throughput"] > 0
    assert events == [
        "enter precision",
        "forward",
        "forward",
        "exit precision",
        "start",
        "enter precision",
        "forward",
        "forward",
        "forward",
        "exit precision",
        "stop",
    ]
    stop_kwargs = sampler.events[-1][1]
    assert stop_kwargs["work_units"] == 18.0
    assert stop_kwargs["work_unit"] == "token"


def test_uninstrumented_gpt_timing_does_not_enter_power_helper(monkeypatch) -> None:
    events = []

    class Model(nn.Module):
        def forward(self, inputs):
            assert torch.is_inference_mode_enabled()
            events.append("forward")
            return inputs + 1

    @contextmanager
    def precision():
        assert torch.is_inference_mode_enabled()
        events.append("enter precision")
        yield
        events.append("exit precision")

    def unexpected_power_measurement(*args, **kwargs):
        raise AssertionError("ordinary benchmark timing entered the power helper")

    monkeypatch.setattr(gpt, "measure_powered_work", unexpected_power_measurement)
    metrics, output = gpt.benchmark_model(
        Model(),
        torch.ones(1, 2),
        warmup=1,
        iters=2,
        devices=[torch.device("cpu")],
        precision_ctx_factory=precision,
    )

    assert output.shape == (1, 2)
    assert metrics["avg_ms"] > 0
    assert events == [
        "enter precision",
        "forward",
        "exit precision",
        "enter precision",
        "forward",
        "forward",
        "exit precision",
    ]


def test_gpt_workload_instruments_only_the_selected_compiled_phase(monkeypatch) -> None:
    sampler = RecordingSampler()
    observed_samplers = []

    class Model:
        def eval(self):
            return self

    def benchmark_model(
        model, inputs, warmup, iters, devices, precision_ctx_factory, power_sampler=None
    ):
        observed_samplers.append(power_sampler)
        return {
            "avg_ms": 1.0,
            "throughput": 8.0,
            "peak_mem_gb": 0.0,
        }, torch.ones(1, 8, 32)

    monkeypatch.setattr(gpt, "GPTModel", lambda *args, **kwargs: Model())
    monkeypatch.setattr(gpt, "compile_model", lambda model, mode: model)
    monkeypatch.setattr(gpt, "benchmark_model", benchmark_model)

    result = gpt.run_workload(
        gpt.GPTConfig(
            vocab_size=32,
            n_layers=1,
            n_heads=2,
            d_model=8,
            d_ff=16,
            max_seq_len=8,
        ),
        gpt.Workload(1, 8, "compiled energy"),
        devices=[torch.device("cpu")],
        dtype=torch.float32,
        warmup=1,
        iters=1,
        compile_mode="default",
        skip_compile=False,
        fp8_mode="none",
        power_sampler=sampler,
        power_phase="compiled",
    )

    assert result.compiled_tps == 8.0
    assert observed_samplers == [None, sampler]


def test_precision_efficiency_uses_measured_tokens_over_measured_energy(monkeypatch) -> None:
    sampler = RecordingSampler()

    def run_workload(*args, power_sampler, power_phase, **kwargs):
        assert power_sampler is sampler
        assert power_phase == "compiled"
        sampler.last_metrics = {
            "measurement_valid": True,
            "energy_joules": 20.0,
            "energy_source": "nvml_total_energy",
            "avg_watts": 10.0,
            "max_watts": None,
            "work_elapsed_s": 2.0,
            "work_units": 60.0,
            "work_unit": "token",
        }
        return gpt.BenchmarkResult(
            config="test",
            batch=1,
            seq_len=8,
            attention_backend="sdpa",
            precision_mode="none",
            eager_ms=2.0,
            eager_tps=500.0,
            compiled_ms=1.0,
            compiled_tps=1_000.0,
            speedup=2.0,
            eager_peak_mem_gb=0.0,
            compiled_peak_mem_gb=0.0,
            notes=[],
        )

    monkeypatch.setattr(precision_power_sweep, "run_workload", run_workload)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)

    result = precision_power_sweep.run_precision_mode(
        mode=precision_power_sweep.AVAILABLE_MODES["fp16"],
        device=torch.device("cuda:0"),
        sequence_length=8,
        batch_size=1,
        warmup=1,
        iters=2,
        compile_mode="default",
        skip_compile=False,
        sampler=sampler,
        electricity_cost=0.2,
        pue=1.0,
        attention_backend="sdpa",
        attention_window=None,
        max_seq_len=8,
        model_layers=1,
        model_d_model=8,
        model_heads=2,
        model_d_ff=16,
        model_vocab_size=32,
    )

    assert result.throughput_tokens_per_s == 1_000.0
    assert result.tokens_per_joule == 3.0
    assert result.energy_joules == 20.0
    assert result.cost_per_million_tokens == pytest.approx(
        (20.0 / 60.0) / 3_600_000.0 * 1_000_000 * 0.2
    )


def test_precision_default_selects_only_the_workload_gpu() -> None:
    assert precision_power_sweep.parse_gpu_list(None, default_index=1) == [1]
    assert precision_power_sweep.parse_gpu_list("1", default_index=0) == [1]


def test_failed_energy_read_during_cleanup_preserves_the_work_interrupt(monkeypatch, caplog):
    sampler = RecordingSampler()

    def interrupt():
        raise KeyboardInterrupt

    def fail_close(**kwargs):
        assert kwargs["completed"] is False
        raise RuntimeError("energy counter disappeared")

    monkeypatch.setattr(sampler, "stop", fail_close)
    with pytest.raises(KeyboardInterrupt):
        power_sampling.measure_powered_work(sampler, interrupt, work_units=10.0, work_unit="token")
    assert "energy counter disappeared" in caplog.text
