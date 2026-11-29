"""CPU regressions for attributed GPU energy measurement windows."""

# ruff: noqa: N801, N802, N818 -- fake methods mirror pynvml's public API.

from __future__ import annotations

import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ch03 import power_perf_watt_tool, power_tuning_tool
from ch16 import gpt_large_benchmark as gpt
from core.tools import tools_commands
from core.utils import power_sampling
from labs.uma_memory import uma_memory_reporting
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
    calibration = power_sampling.EnergyCounterCalibration(
        device_uuid=GPU_UUIDS[1],
        observed_max_update_period_s=1e-9,
        maximum_boundary_time_fraction=0.5,
        calibration_observation_span_s=10.0,
        source="deterministic CPU fake",
    )

    def measured_work():
        nvml.events.append(("work", 1))
        return "done"

    with power_sampling.PowerSampler(
        [1],
        interval=10.0,
        energy_counter_calibration=calibration,
    ) as sampler:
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
    assert metrics["energy_counter_condition_qualification_status"] == (
        "legacy_unavailable"
    )
    assert "does not record driver and power-limit conditions" in metrics[
        "energy_counter_condition_qualification_reason"
    ]
    assert len(metrics["per_device"]) == 1
    device_metrics = metrics["per_device"][0]
    assert device_metrics["gpu_index"] == 1
    assert device_metrics["device_uuid"] == GPU_UUIDS[1]
    assert device_metrics["energy_joules"] == pytest.approx(35.0)
    assert device_metrics["energy_counter_start_millijoules"] == 1_000_000
    assert device_metrics["energy_counter_end_millijoules"] == 1_035_000
    assert device_metrics["energy_counter_calibration_observation_span_s"] == 10.0
    assert metrics["energy_counter_calibration"][
        "calibration_observation_span_s"
    ] == 10.0
    assert "Counter calibration span: 10 s" in (
        power_sampling.energy_measurement_receipt_lines(metrics)
    )
    assert metrics["sampled_max_watts"] == pytest.approx(110.0)
    assert metrics["max_watts"] == pytest.approx(110.0)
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
    assert metrics["max_watts"] == pytest.approx(100.0)
    assert metrics["sampled_max_watts"] == pytest.approx(100.0)
    assert "NVML cumulative energy is not supported" in metrics["measurement_reason"]


def test_counter_step_in_sub_calibration_window_is_withheld(monkeypatch) -> None:
    nvml = FakeNvml(energy_millijoules={0: [1_000, 2_000]})
    monkeypatch.setattr(power_sampling, "pynvml", nvml)
    calibration = power_sampling.EnergyCounterCalibration(
        device_uuid=GPU_UUIDS[0],
        observed_max_update_period_s=0.1,
        maximum_boundary_time_fraction=0.5,
        calibration_observation_span_s=10.0,
        source="100 ms deterministic counter",
    )

    with power_sampling.PowerSampler(
        [0],
        interval=0.001,
        energy_counter_calibration=calibration,
    ) as sampler:
        sampler.samples = [(0.0, [100.0], 100.0), (0.005, [100.0], 100.0)]
        sampler._sample_monotonic_s = [0.0, 0.005]
        sampler._energy_start = [
            power_sampling._EnergyReading(GPU_UUIDS[0], 1_000, 0.0),
        ]
        sampler._energy_end = [
            power_sampling._EnergyReading(GPU_UUIDS[0], 2_000, 0.005),
        ]
        metrics = sampler._build_metrics(
            work_elapsed_s=0.005,
            work_units=1.0,
            work_unit="operation",
            completed=True,
            require_valid_energy=True,
        )

    assert metrics["measurement_valid"] is False
    assert metrics["energy_joules"] is None
    assert metrics["avg_watts"] is None
    assert metrics["energy_window_duration_s"] == pytest.approx(0.005)
    assert metrics["minimum_energy_window_s"] == pytest.approx(0.4)
    assert metrics["energy_counter_periods_covered"] == pytest.approx(0.05)
    assert "shorter than the calibrated minimum" in metrics["measurement_reason"]
    device_metrics = metrics["per_device"][0]
    assert device_metrics["energy_counter_start_millijoules"] == 1_000
    assert device_metrics["energy_counter_end_millijoules"] == 2_000


def test_energy_window_longer_than_the_calibration_span_is_withheld(monkeypatch) -> None:
    nvml = FakeNvml(energy_millijoules={0: [1_000, 2_000]})
    monkeypatch.setattr(power_sampling, "pynvml", nvml)
    calibration = power_sampling.EnergyCounterCalibration(
        device_uuid=GPU_UUIDS[0],
        observed_max_update_period_s=0.1,
        maximum_boundary_time_fraction=0.5,
        calibration_observation_span_s=1.0,
        source="one-second deterministic calibration",
    )

    with power_sampling.PowerSampler(
        [0],
        interval=0.1,
        energy_counter_calibration=calibration,
    ) as sampler:
        sampler.samples = [(0.0, [100.0], 100.0), (2.0, [100.0], 100.0)]
        sampler._sample_monotonic_s = [0.0, 2.0]
        sampler._energy_start = [
            power_sampling._EnergyReading(GPU_UUIDS[0], 1_000, 0.0),
        ]
        sampler._energy_end = [
            power_sampling._EnergyReading(GPU_UUIDS[0], 2_000, 2.0),
        ]
        metrics = sampler._build_metrics(
            work_elapsed_s=2.0,
            work_units=1.0,
            work_unit="operation",
            completed=True,
            require_valid_energy=True,
        )

    assert metrics["measurement_valid"] is False
    assert metrics["energy_joules"] is None
    assert "exceeds the retained calibration observation span 1 s" in metrics[
        "measurement_reason"
    ]
    assert metrics["per_device"][0][
        "energy_counter_calibration_observation_span_s"
    ] == 1.0


def test_energy_calibration_is_bound_to_the_selected_uuid(monkeypatch) -> None:
    nvml = FakeNvml(energy_millijoules={0: [1_000, 2_000]})
    monkeypatch.setattr(power_sampling, "pynvml", nvml)
    calibration = power_sampling.EnergyCounterCalibration(
        device_uuid=GPU_UUIDS[1],
        observed_max_update_period_s=0.01,
        maximum_boundary_time_fraction=0.5,
        calibration_observation_span_s=10.0,
        source="different GPU",
    )

    with power_sampling.PowerSampler(
        [0],
        interval=0.1,
        energy_counter_calibration=calibration,
    ) as sampler:
        sampler.samples = [(0.0, [100.0], 100.0), (1.0, [100.0], 100.0)]
        sampler._sample_monotonic_s = [0.0, 1.0]
        sampler._energy_start = [
            power_sampling._EnergyReading(GPU_UUIDS[0], 1_000, 0.0),
        ]
        sampler._energy_end = [
            power_sampling._EnergyReading(GPU_UUIDS[0], 2_000, 1.0),
        ]
        metrics = sampler._build_metrics(
            work_elapsed_s=1.0,
            work_units=1.0,
            work_unit="operation",
            completed=True,
            require_valid_energy=True,
        )

    assert metrics["measurement_valid"] is False
    assert "does not match selected UUID" in metrics["measurement_reason"]


def test_energy_is_withheld_without_an_observed_cadence_receipt(monkeypatch) -> None:
    nvml = FakeNvml(energy_millijoules={0: [1_000, 2_000]})
    monkeypatch.setattr(power_sampling, "pynvml", nvml)

    with power_sampling.PowerSampler([0], interval=0.1) as sampler:
        sampler.samples = [(0.0, [100.0], 100.0), (1.0, [100.0], 100.0)]
        sampler._sample_monotonic_s = [0.0, 1.0]
        sampler._energy_start = [
            power_sampling._EnergyReading(GPU_UUIDS[0], 1_000, 0.0),
        ]
        sampler._energy_end = [
            power_sampling._EnergyReading(GPU_UUIDS[0], 2_000, 1.0),
        ]
        metrics = sampler._build_metrics(
            work_elapsed_s=1.0,
            work_units=1.0,
            work_unit="operation",
            completed=True,
            require_valid_energy=True,
        )

    assert metrics["measurement_valid"] is False
    assert metrics["energy_joules"] is None
    assert "no energy counter calibration receipt" in metrics["measurement_reason"]


@pytest.mark.parametrize(
    ("with_query_intervals", "expected_upper_bound"),
    [(False, 0.198), (True, 0.208)],
    ids=["point-samples", "timed-nvml-queries"],
)
def test_energy_calibration_receipt_uses_conservative_transition_bracket(
    tmp_path: Path,
    with_query_intervals: bool,
    expected_upper_bound: float,
) -> None:
    receipt = tmp_path / "counter-calibration.json"
    observed = [
        {"monotonic_s": 0.0, "energy_millijoules": 1_000},
        {"monotonic_s": 0.02, "energy_millijoules": 1_000},
        {"monotonic_s": 0.095, "energy_millijoules": 2_000},
        {"monotonic_s": 0.195, "energy_millijoules": 3_000},
        {"monotonic_s": 0.293, "energy_millijoules": 4_000},
        {"monotonic_s": 4.5, "energy_millijoules": 4_000},
    ]
    if with_query_intervals:
        for sample in observed:
            timestamp = sample["monotonic_s"]
            sample["query_started_monotonic_s"] = max(0, timestamp - 0.01)
            sample["query_finished_monotonic_s"] = timestamp
    receipt.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "device_uuid": GPU_UUIDS[0],
                "counter_samples": observed,
                "maximum_boundary_time_fraction": 0.1,
            }
        ),
        encoding="utf-8",
    )

    calibration = power_sampling.load_energy_counter_calibration(receipt)

    assert calibration.device_uuid == GPU_UUIDS[0]
    assert calibration.observed_max_update_period_s == pytest.approx(expected_upper_bound)
    assert calibration.required_window_periods == pytest.approx(20.0)
    assert calibration.minimum_window_s == pytest.approx(expected_upper_bound * 20)
    assert calibration.calibration_observation_span_s == pytest.approx(4.5)
    assert calibration.source == str(receipt.resolve())
    assert len(calibration.source_sha256) == 64
    assert calibration.calibration_sample_count == 6
    assert calibration.observed_transition_count == 3
    assert calibration.condition_evidence_status == "legacy_unavailable"


def _write_conditioned_calibration(
    path: Path,
    *,
    driver_version: str = "capture-driver",
    configured_limit_watts: float = 350.0,
    enforced_limit_watts: float = 350.0,
    stop_reason: str = "operator_keyboard_interrupt",
    capture_error: str | None = None,
) -> None:
    power_state = {
        "configured_power_limit_watts": {
            "status": "observed",
            "value": configured_limit_watts,
            "source": "nvmlDeviceGetPowerManagementLimit",
        },
        "enforced_power_limit_watts": {
            "status": "observed",
            "value": enforced_limit_watts,
            "source": "nvmlDeviceGetEnforcedPowerLimit",
        },
    }
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "device_uuid": GPU_UUIDS[0],
                "counter_samples": [
                    {"monotonic_s": 0.0, "energy_millijoules": 1_000},
                    {"monotonic_s": 1e-9, "energy_millijoules": 2_000},
                    {"monotonic_s": 2e-9, "energy_millijoules": 3_000},
                    {"monotonic_s": 1.0, "energy_millijoules": 3_000},
                ],
                "maximum_boundary_time_fraction": 0.5,
                "capture_metadata": {
                    "nvml_driver_version": driver_version,
                    "stop_reason": stop_reason,
                    "capture_error": capture_error,
                },
                "device_state_boundaries": {
                    "opening": power_state,
                    "closing": power_state,
                },
            }
        ),
        encoding="utf-8",
    )


def test_calibration_loader_retains_exact_driver_and_limit_conditions(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "conditioned-calibration.json"
    _write_conditioned_calibration(receipt)

    calibration = power_sampling.load_energy_counter_calibration(receipt)

    assert calibration.condition_evidence_status == "captured"
    assert calibration.driver_version == "capture-driver"
    assert calibration.configured_power_limit_watts == 350.0
    assert calibration.enforced_power_limit_watts == 350.0
    assert calibration.condition_evidence_reason is None
    assert calibration.capture_stop_reason == "operator_keyboard_interrupt"
    assert calibration.capture_error is None


@pytest.mark.parametrize(
    ("stop_reason", "capture_error", "expected_status", "reason_fragment"),
    [
        ("operator_keyboard_interrupt", None, "captured", None),
        ("signal:SIGTERM", None, "captured", None),
        ("counter_stream_eof", None, "captured", None),
        (
            "nvml_read_error",
            "synthetic NVML read failure",
            "incomplete",
            "synthetic NVML read failure",
        ),
        (
            "capture_error",
            "synthetic closing snapshot failure",
            "incomplete",
            "synthetic closing snapshot failure",
        ),
    ],
)
def test_calibration_loader_qualifies_expected_partial_stops_but_not_errors(
    tmp_path: Path,
    stop_reason: str,
    capture_error: str | None,
    expected_status: str,
    reason_fragment: str | None,
) -> None:
    receipt = tmp_path / "conditioned-calibration.json"
    _write_conditioned_calibration(
        receipt,
        stop_reason=stop_reason,
        capture_error=capture_error,
    )

    calibration = power_sampling.load_energy_counter_calibration(receipt)

    assert calibration.capture_stop_reason == stop_reason
    assert calibration.capture_error == capture_error
    assert calibration.condition_evidence_status == expected_status
    if reason_fragment is None:
        assert calibration.condition_evidence_reason is None
    else:
        assert reason_fragment in calibration.condition_evidence_reason


@pytest.mark.parametrize(
    (
        "runtime_driver",
        "runtime_configured_limit",
        "runtime_enforced_limit",
        "expected_valid",
        "expected_status",
        "reason_fragment",
    ),
    [
        ("capture-driver", 350_000, 350_000, True, "matched", None),
        ("different-driver", 350_000, 350_000, False, "mismatch", "driver version"),
        ("capture-driver", 300_000, 350_000, False, "mismatch", "configured limit"),
        ("capture-driver", 350_000, 300_000, False, "mismatch", "enforced limit"),
    ],
)
def test_energy_qualification_compares_runtime_driver_and_limit_brackets(
    monkeypatch,
    tmp_path: Path,
    runtime_driver: str,
    runtime_configured_limit: int,
    runtime_enforced_limit: int,
    expected_valid: bool,
    expected_status: str,
    reason_fragment: str | None,
) -> None:
    receipt = tmp_path / "conditioned-calibration.json"
    _write_conditioned_calibration(receipt)
    calibration = power_sampling.load_energy_counter_calibration(receipt)
    nvml = FakeNvml(energy_millijoules={0: [1_000, 2_000]})
    nvml.nvmlSystemGetDriverVersion = lambda: runtime_driver
    nvml.nvmlDeviceGetPowerManagementLimit = lambda handle: runtime_configured_limit
    nvml.nvmlDeviceGetEnforcedPowerLimit = lambda handle: runtime_enforced_limit
    monkeypatch.setattr(power_sampling, "pynvml", nvml)

    with power_sampling.PowerSampler(
        [0],
        interval=1.0,
        energy_counter_calibration=calibration,
    ) as sampler:
        _, _, metrics = power_sampling.measure_powered_work(
            sampler,
            lambda: "done",
            work_units=1.0,
            work_unit="operation",
        )

    assert metrics["measurement_valid"] is expected_valid
    assert metrics["energy_counter_condition_qualification_status"] == expected_status
    assert metrics["measurement_driver_version"] == runtime_driver
    assert metrics["measurement_start_power_limits"][0] == {
        "device_uuid": GPU_UUIDS[0],
        "configured_limit_watts": runtime_configured_limit / 1000.0,
        "enforced_limit_watts": runtime_enforced_limit / 1000.0,
    }
    assert metrics["measurement_stop_power_limits"] == metrics[
        "measurement_start_power_limits"
    ]
    if expected_valid:
        assert metrics["energy_joules"] == 1.0
        assert "Calibration capture stop reason: operator_keyboard_interrupt" in (
            power_sampling.energy_measurement_receipt_lines(metrics)
        )
    else:
        assert metrics["energy_joules"] is None
        assert reason_fragment in metrics["measurement_reason"]


def test_power_limit_brackets_enclose_the_energy_counter_reads(monkeypatch) -> None:
    nvml = FakeNvml(energy_millijoules={0: [1_000, 2_000]})

    def read_configured_limit(handle: int) -> int:
        nvml.events.append(("configured_limit", handle))
        return 350_000

    def read_enforced_limit(handle: int) -> int:
        nvml.events.append(("enforced_limit", handle))
        return 350_000

    nvml.nvmlSystemGetDriverVersion = lambda: "capture-driver"
    nvml.nvmlDeviceGetPowerManagementLimit = read_configured_limit
    nvml.nvmlDeviceGetEnforcedPowerLimit = read_enforced_limit
    monkeypatch.setattr(power_sampling, "pynvml", nvml)
    calibration = power_sampling.EnergyCounterCalibration(
        device_uuid=GPU_UUIDS[0],
        observed_max_update_period_s=1e-9,
        maximum_boundary_time_fraction=0.5,
        calibration_observation_span_s=1.0,
        source="order-recording CPU fake",
        condition_evidence_status="captured",
        driver_version="capture-driver",
        configured_power_limit_watts=350.0,
        enforced_power_limit_watts=350.0,
    )

    with power_sampling.PowerSampler(
        [0],
        interval=1.0,
        energy_counter_calibration=calibration,
    ) as sampler:
        power_sampling.measure_powered_work(
            sampler,
            lambda: nvml.events.append(("work", 0)),
            work_units=1.0,
            work_unit="operation",
        )

    assert [
        event
        for event in nvml.events
        if event[0] in {"configured_limit", "enforced_limit", "energy", "work"}
    ] == [
        ("configured_limit", 0),
        ("enforced_limit", 0),
        ("energy", 0),
        ("work", 0),
        ("energy", 0),
        ("configured_limit", 0),
        ("enforced_limit", 0),
    ]


def test_energy_calibration_rejects_a_span_shorter_than_its_derived_window(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "thin-counter-calibration.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "device_uuid": GPU_UUIDS[0],
                "counter_samples": [
                    {"monotonic_s": 0.0, "energy_millijoules": 1_000},
                    {"monotonic_s": 0.002, "energy_millijoules": 2_000},
                    {"monotonic_s": 0.004, "energy_millijoules": 3_000},
                ],
                "maximum_boundary_time_fraction": 0.5,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="observation span"):
        power_sampling.load_energy_counter_calibration(receipt)


def test_energy_calibration_receipt_rejects_boolean_schema_version(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "counter-calibration.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": True,
                "device_uuid": GPU_UUIDS[0],
                "counter_samples": [
                    {"monotonic_s": 0.0, "energy_millijoules": 1_000},
                    {"monotonic_s": 0.1, "energy_millijoules": 2_000},
                    {"monotonic_s": 0.2, "energy_millijoules": 3_000},
                ],
                "maximum_boundary_time_fraction": 0.1,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Energy counter calibration requires schema_version 1",
    ):
        power_sampling.load_energy_counter_calibration(receipt)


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

    def close(self):
        self.events.append(("close", {}))

    @contextmanager
    def control_power_limit(self, gpu_index):
        yield lambda limit_watts: {
            "device_uuid": GPU_UUIDS[0],
            "requested_limit_watts": float(limit_watts),
            "configured_limit_watts": float(limit_watts),
            "enforced_limit_watts": float(limit_watts),
            "minimum_limit_watts": 200.0,
            "maximum_limit_watts": 500.0,
            "configured_matches_requested": True,
            "measurement_start_configured_limit_watts": float(limit_watts),
            "measurement_start_enforced_limit_watts": float(limit_watts),
            "measurement_stop_configured_limit_watts": float(limit_watts),
            "measurement_stop_enforced_limit_watts": float(limit_watts),
        }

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
            "sampled_max_watts": 110.0,
            "per_device": [
                {
                    "device_uuid": GPU_UUIDS[0],
                    "energy_counter_start_millijoules": 1_000,
                    "energy_counter_end_millijoules": 2_000,
                    "energy_duration_s": 0.005,
                    "energy_counter_update_period_s": 0.1,
                    "energy_counter_periods_covered": 0.05,
                    "required_energy_window_s": 0.4,
                }
            ],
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
            energy_counter_calibration=None,
        )
    )

    output = capsys.readouterr().out
    assert "Throughput:" in output
    assert f"Selected UUID: {GPU_UUIDS[0]}" in output
    assert "Counter boundary: 1000 -> 2000 mJ" in output
    assert "Sampled max power: 110.0 W" in output
    assert "Energy efficiency: unavailable" in output
    assert "Perf/Watt:" not in output


def test_perf_watt_withholds_cap_comparison_until_the_cap_is_observed(
    monkeypatch, capsys,
) -> None:
    sampler = RecordingSampler(
        metrics={
            "measurement_valid": True,
            "measurement_reason": None,
            "energy_joules": 2.0,
            "avg_watts": 100.0,
            "sampled_max_watts": 250.0,
            "power_cap_observation_supported": True,
            "software_power_cap_event_observed": False,
            "energy_source": "nvml_total_energy",
            "per_device": [
                {
                    "device_uuid": GPU_UUIDS[0],
                    "energy_counter_start_millijoules": 1_000,
                    "energy_counter_end_millijoules": 3_000,
                    "energy_duration_s": 1.0,
                    "energy_counter_update_period_s": 0.01,
                    "energy_counter_periods_covered": 100.0,
                    "required_energy_window_s": 0.2,
                    "energy_counter_condition_qualification_status": "matched",
                    "energy_counter_condition_qualification_reason": None,
                }
            ],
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
            power_limit_watts=300.0,
            energy_counter_calibration=None,
        )
    )

    output = capsys.readouterr().out
    assert "Configured power limit: 300.0 W" in output
    assert "Enforced power limit: 300.0 W" in output
    assert "Sampled max power: 250.0 W" in output
    assert "Power-cap comparison: unavailable" in output
    assert "did not report the software power-cap clock event" in output
    assert "Perf/Watt:" not in output


def test_perf_watt_withholds_requested_cap_attribution_when_enforced_differs(
    monkeypatch,
    capsys,
) -> None:
    sampler = RecordingSampler(
        metrics={
            "measurement_valid": True,
            "measurement_reason": None,
            "energy_joules": 2.0,
            "avg_watts": 100.0,
            "sampled_max_watts": 250.0,
            "power_cap_observation_supported": True,
            "software_power_cap_event_observed": True,
            "energy_source": "nvml_total_energy",
            "per_device": [
                {
                    "device_uuid": GPU_UUIDS[0],
                    "energy_counter_start_millijoules": 1_000,
                    "energy_counter_end_millijoules": 3_000,
                    "energy_duration_s": 1.0,
                    "energy_counter_update_period_s": 0.01,
                    "energy_counter_periods_covered": 100.0,
                    "required_energy_window_s": 0.2,
                    "clock_event_reason_source": "current",
                    "clock_event_reason_samples": [0x4, 0x0, 0x4, 0x0],
                    "software_power_cap_event_observed": True,
                    "software_power_cap_event_positive_sample_count": 2,
                    "clock_event_reason_sample_count": 4,
                    "software_power_cap_event_sample_fraction": 0.5,
                }
            ],
        }
    )

    @contextmanager
    def distinct_enforced_limit(gpu_index):
        assert gpu_index == 0
        yield lambda limit_watts: {
            "device_uuid": GPU_UUIDS[0],
            "requested_limit_watts": float(limit_watts),
            "configured_limit_watts": float(limit_watts),
            "enforced_limit_watts": 300.0,
            "minimum_limit_watts": 200.0,
            "maximum_limit_watts": 500.0,
            "configured_matches_requested": True,
        }

    real_randn = torch.randn
    monkeypatch.setattr(sampler, "control_power_limit", distinct_enforced_limit)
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
            power_limit_watts=350.0,
            energy_counter_calibration=None,
        )
    )

    output = capsys.readouterr().out
    assert "Configured power limit: 350.0 W" in output
    assert "Enforced power limit: 300.0 W" in output
    assert "Software power-cap clock event: observed in 2/4 samples (50.0%)" in output
    assert "Power-cap comparison: unavailable" in output
    assert "did not match the configured 350.0 W" in output
    assert "Perf/Watt:" not in output


def test_cap_comparison_accepts_an_observed_nvml_power_cap_event() -> None:
    receipt = {
        "device_uuid": GPU_UUIDS[0],
        "requested_limit_watts": 300.0,
        "configured_limit_watts": 300.0,
        "enforced_limit_watts": 300.0,
        "configured_matches_requested": True,
        "measurement_start_configured_limit_watts": 300.0,
        "measurement_start_enforced_limit_watts": 300.0,
        "measurement_stop_configured_limit_watts": 300.0,
        "measurement_stop_enforced_limit_watts": 300.0,
    }
    power = {
        "power_cap_observation_supported": True,
        "software_power_cap_event_observed": True,
        "per_device": [
            {
                "device_uuid": GPU_UUIDS[1],
                "energy_counter_condition_qualification_status": "mismatch",
                "energy_counter_condition_qualification_reason": (
                    "unrelated device conditions did not match"
                ),
            },
            {
                "device_uuid": GPU_UUIDS[0],
                "energy_counter_condition_qualification_status": "matched",
                "energy_counter_condition_qualification_reason": None,
            },
        ],
    }

    assert power_sampling.power_cap_comparison_reason(receipt, power) is None
    assert power_sampling.power_cap_receipt_lines(receipt) == [
        "Requested power limit: 300.0 W",
        "Configured power limit: 300.0 W",
        "Enforced power limit: 300.0 W",
        "Measured start configured power limit: 300.0 W",
        "Measured start enforced power limit: 300.0 W",
        "Measured stop configured power limit: 300.0 W",
        "Measured stop enforced power limit: 300.0 W",
    ]


def test_cap_comparison_rejects_legacy_conditions_for_the_controlled_uuid() -> None:
    receipt = {
        "device_uuid": GPU_UUIDS[0],
        "requested_limit_watts": 300.0,
        "configured_limit_watts": 300.0,
        "enforced_limit_watts": 300.0,
        "configured_matches_requested": True,
        "measurement_start_configured_limit_watts": 300.0,
        "measurement_start_enforced_limit_watts": 300.0,
        "measurement_stop_configured_limit_watts": 300.0,
        "measurement_stop_enforced_limit_watts": 300.0,
    }
    power = {
        "power_cap_observation_supported": True,
        "software_power_cap_event_observed": True,
        "per_device": [
            {
                "device_uuid": GPU_UUIDS[1],
                "energy_counter_condition_qualification_status": "matched",
                "energy_counter_condition_qualification_reason": None,
            },
            {
                "device_uuid": GPU_UUIDS[0],
                "energy_counter_condition_qualification_status": (
                    "legacy_unavailable"
                ),
                "energy_counter_condition_qualification_reason": (
                    "the legacy receipt does not record device conditions"
                ),
            },
        ],
    }

    reason = power_sampling.power_cap_comparison_reason(receipt, power)

    assert GPU_UUIDS[0] in reason
    assert "legacy_unavailable" in reason
    assert "legacy receipt" in reason


@pytest.mark.parametrize(
    ("tool", "argv"),
    [
        (power_tuning_tool, ["power_tuning_tool", "--power-limits", "300"]),
        (power_perf_watt_tool, ["power_perf_watt_tool"]),
        (uma_memory_reporting, ["uma_memory_reporting"]),
    ],
)
def test_cuda_hidden_tools_return_a_structured_skip(
    monkeypatch, capsys, tool, argv,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", argv)

    assert tool.main() == 3

    output = capsys.readouterr()
    assert "SKIPPED:" in output.out


def test_power_tool_registry_describes_attributed_energy_receipts() -> None:
    perf_description = tools_commands.TOOLS["perf-per-watt"].description
    tuning_description = tools_commands.TOOLS["power-tuning"].description

    assert "cumulative energy" in perf_description
    assert "calibration receipt" in perf_description
    assert "enforced cap" in tuning_description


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
            "sampled_max_watts": 12.0,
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
    assert result.sampled_max_power_watts == 12.0
    assert "max_power_watts" not in result.__dict__
    assert result.cross_precision_accuracy_status == "not_evaluated"
    assert result.cross_precision_accuracy_reference_mode is None
    assert result.efficiency_comparison_scope == "within_mode_only"
    assert any(
        "Cross-precision accuracy was not evaluated" in note
        for note in result.notes
    )
    assert result.cost_per_million_tokens == pytest.approx(
        (20.0 / 60.0) / 3_600_000.0 * 1_000_000 * 0.2
    )


def test_precision_console_never_substitutes_zero_for_missing_sampled_max(
    monkeypatch, capsys,
) -> None:
    args = SimpleNamespace(
        sequence_length=8,
        batch_size=1,
        warmup=1,
        iters=1,
        compile_mode="default",
        skip_compile=False,
        modes=["fp16"],
        device="cuda:0",
        gpus=None,
        sample_interval=0.2,
        energy_counter_calibration=None,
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
        output_json=None,
        output_markdown=None,
    )
    sampler = RecordingSampler()
    monkeypatch.setattr(precision_power_sweep, "parse_args", lambda: args)
    monkeypatch.setattr(
        precision_power_sweep,
        "resolve_requested_device",
        lambda requested: torch.device("cuda:0"),
    )
    monkeypatch.setattr(
        precision_power_sweep,
        "PowerSampler",
        lambda *args, **kwargs: sampler,
    )
    monkeypatch.setattr(
        precision_power_sweep,
        "run_precision_mode",
        lambda **kwargs: precision_power_sweep.PrecisionRunResult(
            mode="fp16",
            dtype="float16",
            fp8_mode="none",
            throughput_tokens_per_s=1_000.0,
            latency_ms=1.0,
            avg_power_watts=100.0,
            sampled_max_power_watts=None,
            duration_s=2.0,
            energy_joules=200.0,
            tokens_per_joule=10.0,
            cost_per_million_tokens=0.01,
            notes=[],
            status="success",
            raw_power={
                "sampled_max_watts": None,
                "per_device": [
                    {
                        "device_uuid": GPU_UUIDS[0],
                        "energy_counter_start_millijoules": 1_000,
                        "energy_counter_end_millijoules": 2_000,
                        "energy_duration_s": 1.0,
                        "energy_counter_update_period_s": 0.1,
                    }
                ],
            },
        ),
    )

    precision_power_sweep.main()

    output = capsys.readouterr().out
    assert f"Selected UUID: {GPU_UUIDS[0]}" in output
    assert "Counter boundary: 1000 -> 2000 mJ" in output
    assert "sampled max unavailable" in output
    assert "max 0.0 W" not in output


def test_precision_markdown_keeps_notes_in_its_seventh_column(
    monkeypatch,
    tmp_path: Path,
) -> None:
    output_markdown = tmp_path / "precision-power.md"
    args = SimpleNamespace(
        sequence_length=8,
        batch_size=1,
        warmup=1,
        iters=1,
        compile_mode="default",
        skip_compile=False,
        modes=["fp16"],
        device="cuda:0",
        gpus=None,
        sample_interval=0.2,
        energy_counter_calibration=None,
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
        output_json=None,
        output_markdown=output_markdown,
    )
    monkeypatch.setattr(precision_power_sweep, "parse_args", lambda: args)
    monkeypatch.setattr(
        precision_power_sweep,
        "resolve_requested_device",
        lambda requested: torch.device("cuda:0"),
    )
    monkeypatch.setattr(
        precision_power_sweep,
        "PowerSampler",
        lambda *args, **kwargs: RecordingSampler(),
    )
    monkeypatch.setattr(
        precision_power_sweep,
        "run_precision_mode",
        lambda **kwargs: precision_power_sweep.PrecisionRunResult(
            mode="fp16",
            dtype="float16",
            fp8_mode="none",
            throughput_tokens_per_s=1_000.0,
            latency_ms=1.0,
            avg_power_watts=100.0,
            sampled_max_power_watts=110.0,
            duration_s=2.0,
            energy_joules=200.0,
            tokens_per_joule=10.0,
            cost_per_million_tokens=0.01,
            notes=["Cross-precision accuracy was not evaluated", "withheld | reason"],
            status="success",
        ),
    )

    precision_power_sweep.main()

    rows = [
        line
        for line in output_markdown.read_text(encoding="utf-8").splitlines()
        if line.startswith("| fp16 ")
    ]
    assert len(rows) == 1
    row = rows[0]
    assert row.replace(r"\|", "").count("|") == 8
    assert "Cross-precision accuracy was not evaluated<br>withheld \\| reason" in row


def test_precision_default_selects_only_the_workload_gpu() -> None:
    assert precision_power_sweep.parse_gpu_list(None, default_index=1) == [1]
    assert precision_power_sweep.parse_gpu_list("1", default_index=0) == [1]


def test_power_documentation_exposes_calibration_and_accuracy_limits() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    chapter_16 = (repo_root / "code" / "ch16" / "README.md").read_text(encoding="utf-8")
    dean_skill = (
        repo_root / ".agents" / "skills" / "dean-performance-review" / "SKILL.md"
    ).read_text(encoding="utf-8")

    assert "--energy-counter-calibration" in chapter_16
    assert "cross-precision accuracy" in chapter_16.lower()
    assert "exact UUID-bound calibration receipt" in dean_skill
    assert "positive sample count and share" in dean_skill.replace("\n", " ")
    assert "configured read-back mismatch immediately after setting ends the run" in (
        dean_skill.replace("\n", " ")
    )
    assert "measurement-bracket mismatch" in dean_skill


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
