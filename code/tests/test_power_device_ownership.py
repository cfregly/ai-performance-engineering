"""CPU regressions for CUDA-to-NVML identity and power-control ownership."""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ch03 import mig_mps_tool, power_perf_watt_tool, power_tuning_tool
from core.harness import benchmark_harness
from core.utils import power_sampling


GPU_UUIDS = {
    0: "GPU-00000000-0000-0000-0000-000000000010",
    1: "GPU-00000000-0000-0000-0000-000000000020",
}
ORIGINAL_LIMITS = {0: 400_000, 1: 450_000}
ORIGINAL_CLOCKS = {0: (1100, 3000), 1: (1200, 3100)}
MIG_UUID = "MIG-00000000-0000-0000-0000-000000000030"


class FakeNvml:
    NVML_CLOCK_SM = 0
    NVML_CLOCK_MEM = 1
    nvmlClocksEventReasonSwPowerCap = 0x4

    class NVMLError_NotFound(Exception):
        pass

    def __init__(self):
        self.sessions = 0
        self.events = []
        self.limits = ORIGINAL_LIMITS.copy()
        self.fail_limit = None
        self.ignore_limit = None
        self.enforced_limits = {}
        self.total_energy_millijoules = {0: 1_000, 1: 1_000}
        self.clock_event_reasons = 0x4
        self.clocks = ORIGINAL_CLOCKS.copy()
        self.persistence = {0: False, 1: False}
        self.has_mig_instance = False

    def _assert_open(self):
        assert self.sessions > 0, "NVML session was closed prematurely"

    def nvmlInit(self):
        self.events.append(("init",))
        self.sessions += 1

    def nvmlShutdown(self):
        self._assert_open()
        self.events.append(("shutdown",))
        self.sessions -= 1

    def nvmlDeviceGetHandleByIndex(self, index):
        self._assert_open()
        self.events.append(("index", index))
        return index

    def nvmlDeviceGetHandleByUUID(self, uuid):
        self._assert_open()
        self.events.append(("uuid", uuid))
        if self.has_mig_instance and uuid == MIG_UUID:
            return "mig1"
        for index, value in GPU_UUIDS.items():
            if uuid == value:
                return index
        raise self.NVMLError_NotFound(uuid)

    def nvmlDeviceGetPowerManagementLimit(self, handle):
        self._assert_open()
        self.events.append(("get_limit", handle))
        return self.limits[handle]

    def nvmlSystemGetDriverVersion(self):
        self._assert_open()
        self.events.append(("driver_version",))
        return "CPU-only cap selection driver"

    def nvmlDeviceGetPowerManagementLimitConstraints(self, handle):
        self._assert_open()
        self.events.append(("constraints", handle))
        return 200_000, 500_000

    def nvmlDeviceGetEnforcedPowerLimit(self, handle):
        self._assert_open()
        self.events.append(("enforced_limit", handle))
        return self.enforced_limits.get(handle, self.limits[handle])

    def nvmlDeviceSetPowerManagementLimit(self, handle, limit):
        self._assert_open()
        self.events.append(("set_limit", handle, limit))
        if limit != self.ignore_limit:
            self.limits[handle] = limit
        if limit == self.fail_limit:
            raise RuntimeError("cap setter failed after applying the cap")

    def nvmlDeviceGetPowerUsage(self, handle):
        self._assert_open()
        self.events.append(("sample", handle))
        return 150_000 + handle * 100_000

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        observed = self.total_energy_millijoules[handle]
        self.total_energy_millijoules[handle] += 2_000
        return observed

    def nvmlDeviceGetCurrentClocksEventReasons(self, handle):
        self._assert_open()
        self.events.append(("clock_events", handle))
        return self.clock_event_reasons

    def nvmlDeviceGetApplicationsClock(self, handle, clock):
        self._assert_open()
        self.events.append(("clock_state", handle))
        return self.clocks[handle][clock]

    nvmlDeviceGetClockInfo = nvmlDeviceGetApplicationsClock

    def nvmlDeviceGetPersistenceMode(self, handle):
        self._assert_open()
        return int(self.persistence[handle])

    def nvmlDeviceGetName(self, handle):
        self._assert_open()
        self.events.append(("name", handle))
        return f"test GPU {handle}"

    def nvmlDeviceGetMigMode(self, handle):
        self._assert_open()
        self.events.append(("mig_mode", handle))
        assert isinstance(handle, int)
        return (1, 1) if self.has_mig_instance and handle == 1 else (0, 0)

    def nvmlDeviceGetUUID(self, handle):
        self._assert_open()
        return MIG_UUID if handle == "mig1" else GPU_UUIDS[handle]

    def nvmlDeviceGetDeviceHandleFromMigDeviceHandle(self, handle):
        assert handle == "mig1"
        return 1

    def nvmlDeviceGetMaxMigDeviceCount(self, handle):
        assert handle == 1
        return 1

    def nvmlDeviceGetMigDeviceHandleByIndex(self, handle, index):
        assert (handle, index) == (1, 0)
        return "mig1"

    def nvmlDeviceGetMPSComputeRunningProcesses_v3(self, handle):
        self._assert_open()
        self.events.append(("mps", handle))
        return []

    def nvidia_smi(self, args):
        self._assert_open()
        flag, selector, *options = args
        assert flag == "-i"
        index = int(selector) if selector.isdecimal() else next(
            index for index, uuid in GPU_UUIDS.items() if uuid == selector
        )
        self.events.append(("smi", selector, *options))
        if options[0].startswith("--query-gpu="):
            return b"1800, 3600\n"
        if options[0] == "-pm":
            self.persistence[index] = options[1] == "1"
        else:
            name, pair = options[0].split("=")
            assert name == "--applications-clocks"
            memory, sm = map(int, pair.split(","))
            self.clocks[index] = (sm, memory)
        return b""


@pytest.fixture
def fake_cuda(monkeypatch):
    nvml = FakeNvml()
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(power_sampling, "pynvml", nvml)
    monkeypatch.setattr(mig_mps_tool, "pynvml", nvml)
    monkeypatch.setattr(benchmark_harness, "_nvidia_smi", nvml.nvidia_smi)
    monkeypatch.setattr(power_tuning_tool, "ramp_gpu_clocks", lambda device: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(multi_processor_count=100),
    )
    randn = torch.randn
    monkeypatch.setattr(torch, "randn", lambda *dims, device, dtype: randn(*dims, dtype=dtype))
    return nvml


def _set_cli(monkeypatch, tool, *extra):
    monkeypatch.setattr(
        sys, "argv",
        [tool, "--m", "2", "--n", "2", "--k", "2", "--dtype", "fp32",
         "--warmup", "0", "--iterations", "1", *extra],
    )


def _write_cap_calibration(
    path: Path,
    power_limit_watts: float | None,
    *,
    device_uuid: str = GPU_UUIDS[1],
) -> None:
    payload = {
        "schema_version": 1,
        "device_uuid": device_uuid,
        "counter_samples": [
            {"monotonic_s": 0.0, "energy_millijoules": 1_000},
            {"monotonic_s": 1e-9, "energy_millijoules": 2_000},
            {"monotonic_s": 2e-9, "energy_millijoules": 3_000},
            {"monotonic_s": 1.0, "energy_millijoules": 3_000},
        ],
        "maximum_boundary_time_fraction": 0.5,
    }
    if power_limit_watts is not None:
        limit_state = {
            "configured_power_limit_watts": {
                "status": "observed",
                "value": power_limit_watts,
                "source": "nvmlDeviceGetPowerManagementLimit",
            },
            "enforced_power_limit_watts": {
                "status": "observed",
                "value": power_limit_watts,
                "source": "nvmlDeviceGetEnforcedPowerLimit",
            },
        }
        payload.update(
            {
                "capture_metadata": {
                    "nvml_driver_version": "CPU-only cap selection driver",
                    "stop_reason": "operator_keyboard_interrupt",
                    "capture_error": None,
                },
                "device_state_boundaries": {
                    "opening": limit_state,
                    "closing": limit_state,
                },
            }
        )
    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def _assert_restored(nvml, *new_limits, one_nvml_reference=True):
    sets = [event for event in nvml.events if event[0] == "set_limit"]
    assert sets == [
        ("set_limit", 1, limit) for limit in (*new_limits, ORIGINAL_LIMITS[1])
    ]
    assert {event[1] for event in nvml.events if event[0] == "sample"} <= {1}
    assert nvml.limits == ORIGINAL_LIMITS
    assert nvml.sessions == 0
    assert nvml.events.count(("init",)) == nvml.events.count(("shutdown",))
    if one_nvml_reference:
        assert nvml.events.count(("init",)) == 1
    assert nvml.events[-1] == ("shutdown",)


@pytest.mark.parametrize(
    ("use_uuid", "fail_second_gemm"),
    [(True, False), (False, False), (True, True)],
    ids=["uuid", "numeric", "uuid-fault"],
)
def test_tuning_sweep_keeps_target_through_power_and_clock_restore(
    fake_cuda, monkeypatch, use_uuid, fail_second_gemm,
):
    nvml = fake_cuda
    if use_uuid:
        # Actual CUDA identity takes precedence over a different visibility token.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setattr(
            torch.cuda, "get_device_properties",
            lambda index: SimpleNamespace(uuid=GPU_UUIDS[1][4:], multi_processor_count=100),
        )
    _set_cli(monkeypatch, "power_tuning_tool", "--power-limits", "300,350")

    if fail_second_gemm:
        matmul = torch.matmul
        calls = 0

        def fail_on_second_gemm(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("second measured GEMM fault")
            return matmul(*args)

        monkeypatch.setattr(torch, "matmul", fail_on_second_gemm)
        with pytest.raises(RuntimeError, match="second measured GEMM fault"):
            power_tuning_tool.main()
    else:
        power_tuning_tool.main()

    _assert_restored(nvml, 300_000, 350_000, one_nvml_reference=False)
    assert nvml.events.count(("sample", 1)) >= (3 if fail_second_gemm else 4)
    assert {event[1] for event in nvml.events if event[0] == "clock_state"} == {1}
    selector = GPU_UUIDS[1] if use_uuid else "1"
    commands = [event[1:] for event in nvml.events if event[0] == "smi"]
    assert commands == [
        (selector, "--query-gpu=clocks.max.sm,clocks.max.memory", "--format=csv,noheader,nounits"),
        (selector, "-pm", "1"),
        (selector, "--applications-clocks=3600,1800"),
        (selector, "--applications-clocks=3100,1200"),
        (selector, "-pm", "0"),
    ]
    assert nvml.clocks == ORIGINAL_CLOCKS
    assert nvml.persistence == {0: False, 1: False}
    lookup_events = {event for event in nvml.events if event[0] in {"uuid", "index"}}
    assert lookup_events == ({("uuid", GPU_UUIDS[1])} if use_uuid else {("index", 1)})


def test_multi_cap_sweep_matches_repeated_receipts_by_observed_limit(
    fake_cuda,
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    calibration_300 = tmp_path / "cap-300.json"
    calibration_350 = tmp_path / "cap-350.json"
    _write_cap_calibration(calibration_300, 300.0)
    _write_cap_calibration(calibration_350, 350.0)
    _set_cli(
        monkeypatch,
        "power_tuning_tool",
        "--power-limits",
        "300,350",
        "--sample-interval",
        "0.000001",
        "--iterations",
        "100",
        "--energy-counter-calibration",
        str(calibration_350),
        "--energy-counter-calibration",
        str(calibration_300),
    )

    assert power_tuning_tool.main() == 0

    output = capsys.readouterr().out
    arms = output.split("\n-\n")[1:]
    assert len(arms) == 2
    assert str(calibration_300.resolve()) in arms[0]
    assert str(calibration_350.resolve()) in arms[1]
    assert output.count("Calibration capture stop reason: operator_keyboard_interrupt") == 2
    assert output.count("Perf/Watt:") == 2
    _assert_restored(fake_cuda, 300_000, 350_000, one_nvml_reference=False)


def test_multi_cap_sweep_preserves_single_receipt_invocation(
    fake_cuda,
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    calibration_300 = tmp_path / "cap-300.json"
    _write_cap_calibration(calibration_300, 300.0)
    _set_cli(
        monkeypatch,
        "power_tuning_tool",
        "--power-limits",
        "300,350",
        "--sample-interval",
        "0.000001",
        "--iterations",
        "100",
        "--energy-counter-calibration",
        str(calibration_300),
    )

    assert power_tuning_tool.main() == 0

    output = capsys.readouterr().out
    assert output.count(str(calibration_300.resolve())) == 2
    assert output.count("Perf/Watt:") == 1
    assert "does not match calibration 300.0 W" in output
    _assert_restored(fake_cuda, 300_000, 350_000, one_nvml_reference=False)


def test_legacy_receipt_withholds_requested_cap_comparison_on_every_arm(
    fake_cuda,
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    legacy_calibration = tmp_path / "legacy-calibration.json"
    _write_cap_calibration(legacy_calibration, None)
    _set_cli(
        monkeypatch,
        "power_tuning_tool",
        "--power-limits",
        "300,350",
        "--sample-interval",
        "0.000001",
        "--iterations",
        "100",
        "--energy-counter-calibration",
        str(legacy_calibration),
    )

    assert power_tuning_tool.main() == 0

    output = capsys.readouterr().out
    assert output.count("Throughput:") == 2
    assert output.count("Energy:") == 2
    assert output.count("Calibration condition qualification: legacy_unavailable") == 2
    assert output.count("Power-cap comparison: unavailable") == 2
    assert GPU_UUIDS[1] in output
    assert "are legacy_unavailable" in output
    assert "Perf/Watt:" not in output
    _assert_restored(fake_cuda, 300_000, 350_000, one_nvml_reference=False)


def test_uncapped_perf_watt_preserves_legacy_diagnostic_energy(
    fake_cuda,
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    legacy_calibration = tmp_path / "legacy-calibration.json"
    _write_cap_calibration(legacy_calibration, None)
    _set_cli(
        monkeypatch,
        "power_perf_watt_tool",
        "--sample-interval",
        "0.000001",
        "--iterations",
        "100",
        "--energy-counter-calibration",
        str(legacy_calibration),
    )

    assert power_perf_watt_tool.main() == 0

    output = capsys.readouterr().out
    assert "Throughput:" in output
    assert "Energy:" in output
    assert "Calibration condition qualification: legacy_unavailable" in output
    assert "Power-cap comparison:" not in output
    assert "Perf/Watt:" in output
    assert not [event for event in fake_cuda.events if event[0] == "set_limit"]
    assert fake_cuda.sessions == 0


def test_multi_cap_receipts_require_one_exact_condition_match_per_arm(
    tmp_path: Path,
) -> None:
    first_300 = tmp_path / "first-300.json"
    second_300 = tmp_path / "second-300.json"
    _write_cap_calibration(first_300, 300.0)
    _write_cap_calibration(second_300, 300.0)

    with pytest.raises(ValueError, match="350.0 W has no exact calibration receipt"):
        power_tuning_tool._load_calibrations_for_limits(
            [300.0, 350.0],
            [first_300, second_300],
        )


@pytest.mark.parametrize(
    ("tool", "tool_name", "cap_arguments", "one_nvml_reference"),
    [
        (
            power_perf_watt_tool,
            "power_perf_watt_tool",
            ("--power-limit-watts", "300"),
            True,
        ),
        (
            power_tuning_tool,
            "power_tuning_tool",
            ("--power-limits", "300"),
            False,
        ),
    ],
    ids=["perf-per-watt", "power-tuning"],
)
def test_public_cap_tools_withhold_wrong_uuid_before_the_shared_gate(
    fake_cuda,
    monkeypatch,
    tmp_path: Path,
    capsys,
    tool,
    tool_name: str,
    cap_arguments: tuple[str, str],
    one_nvml_reference: bool,
) -> None:
    calibration = tmp_path / "wrong-uuid-calibration.json"
    _write_cap_calibration(
        calibration,
        300.0,
        device_uuid=GPU_UUIDS[0],
    )
    _set_cli(
        monkeypatch,
        tool_name,
        *cap_arguments,
        "--sample-interval",
        "0.000001",
        "--iterations",
        "100",
        "--energy-counter-calibration",
        str(calibration),
    )
    monkeypatch.setattr(
        tool,
        "power_cap_comparison_reason",
        lambda *_args: pytest.fail("wrong-UUID energy must stop before the cap gate"),
    )

    assert tool.main() == 0

    output = capsys.readouterr().out
    assert "Energy efficiency: unavailable" in output
    assert "does not match selected UUID" in output
    assert "Power-cap comparison:" not in output
    assert "Perf/Watt:" not in output
    _assert_restored(
        fake_cuda,
        300_000,
        one_nvml_reference=one_nvml_reference,
    )


@pytest.mark.parametrize("corrupt", [False, True])
def test_power_caps_use_identical_inputs_and_validate_measured_output(fake_cuda, monkeypatch, corrupt):
    _set_cli(monkeypatch, "power_tuning_tool", "--power-limits", "300,350")
    matmul = torch.matmul
    operands = []

    def measure(a, b):
        operands.append((a, b))
        output = matmul(a, b)
        return output + 1 if corrupt and len(operands) == 2 else output

    monkeypatch.setattr(torch, "matmul", measure)
    if corrupt:
        with pytest.raises(RuntimeError, match="Measured GEMM output changed"):
            power_tuning_tool.main()
    else:
        power_tuning_tool.main()
    assert len(operands) == 2
    assert operands[0][0] is operands[1][0]
    assert operands[0][1] is operands[1][1]
    _assert_restored(fake_cuda, 300_000, 350_000, one_nvml_reference=False)


def test_power_tool_restores_cap_on_real_sigterm(fake_cuda, monkeypatch):
    _set_cli(monkeypatch, "power_perf_watt_tool", "--power-limit-watts", "300")

    def stop_after_cap(*_args):
        assert fake_cuda.limits[1] == 300_000
        signal.raise_signal(signal.SIGTERM)
        pytest.fail("SIGTERM did not unwind the tool")

    monkeypatch.setattr(torch, "matmul", stop_after_cap)
    old_handler = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with pytest.raises(SystemExit) as observed:
            power_perf_watt_tool.main()
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    assert observed.value.code == 128 + signal.SIGTERM
    _assert_restored(fake_cuda, 300_000)


def test_numeric_remapped_workload_fault_restores_before_nvml_shutdown(fake_cuda, monkeypatch):
    nvml = fake_cuda
    _set_cli(monkeypatch, "power_perf_watt_tool", "--power-limit-watts", "300")

    def fail_workload(*args):
        raise RuntimeError("measured GEMM fault")

    monkeypatch.setattr(torch, "matmul", fail_workload)
    with pytest.raises(RuntimeError, match="measured GEMM fault"):
        power_perf_watt_tool.main()

    _assert_restored(nvml, 300_000)
    assert nvml.events.count(("index", 1)) == 1
    assert ("sample", 1) in nvml.events


def test_numeric_remapped_partial_setter_fault_still_restores(fake_cuda, monkeypatch):
    nvml = fake_cuda
    nvml.fail_limit = 300_000
    _set_cli(monkeypatch, "power_perf_watt_tool", "--power-limit-watts", "300")

    with pytest.raises(RuntimeError, match="cap setter failed after applying the cap"):
        power_perf_watt_tool.main()

    _assert_restored(nvml, 300_000)
    assert ("sample", 1) not in nvml.events


def test_power_limit_setter_returns_configured_and_enforced_receipt(fake_cuda):
    with power_sampling.PowerSampler([0], interval=1.0, index_kind="logical") as sampler:
        with sampler.control_power_limit(0) as set_power_limit:
            receipt = set_power_limit(300.0)
            sampler.start()
            sampler._sample_once(observe_power_cap_event=True)
            metrics = sampler.stop()

    assert receipt == {
        "device_uuid": GPU_UUIDS[1],
        "requested_limit_watts": 300.0,
        "configured_limit_watts": 300.0,
        "enforced_limit_watts": 300.0,
        "minimum_limit_watts": 200.0,
        "maximum_limit_watts": 500.0,
        "configured_matches_requested": True,
        "measurement_start_configured_limit_watts": 300.0,
        "measurement_start_enforced_limit_watts": 300.0,
        "measurement_stop_configured_limit_watts": 300.0,
        "measurement_stop_enforced_limit_watts": 300.0,
    }
    assert metrics["power_cap_observation_supported"] is True
    assert metrics["software_power_cap_event_observed"] is True
    assert metrics["software_power_cap_event_positive_sample_count"] == 1
    assert metrics["clock_event_reason_sample_count"] == 1
    assert metrics["software_power_cap_event_sample_fraction"] == 1.0
    assert metrics["per_device"][0]["clock_event_reason_samples"] == [0x4]
    assert metrics["per_device"][0]["software_power_cap_event_positive_sample_count"] == 1
    assert metrics["per_device"][0]["clock_event_reason_sample_count"] == 1
    assert metrics["per_device"][0]["software_power_cap_event_sample_fraction"] == 1.0
    _assert_restored(fake_cuda, 300_000)


def test_power_limit_receipt_preserves_a_distinct_enforced_limit(fake_cuda):
    fake_cuda.enforced_limits[1] = 275_000
    with power_sampling.PowerSampler([0], interval=1.0, index_kind="logical") as sampler:
        with sampler.control_power_limit(0) as set_power_limit:
            receipt = set_power_limit(300.0)

    assert receipt["configured_limit_watts"] == 300.0
    assert receipt["enforced_limit_watts"] == 275.0
    _assert_restored(fake_cuda, 300_000)


def test_real_perf_watt_path_withholds_a_distinct_enforced_cap(
    fake_cuda,
    monkeypatch,
    tmp_path,
    capsys,
):
    receipt = tmp_path / "counter-calibration.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "device_uuid": GPU_UUIDS[1],
                "counter_samples": [
                    {"monotonic_s": 0.0, "energy_millijoules": 1_000},
                    {"monotonic_s": 1e-9, "energy_millijoules": 2_000},
                    {"monotonic_s": 2e-9, "energy_millijoules": 3_000},
                    {"monotonic_s": 1.0, "energy_millijoules": 3_000},
                ],
                "maximum_boundary_time_fraction": 0.5,
            }
        ),
        encoding="utf-8",
    )
    fake_cuda.enforced_limits[1] = 300_000
    _set_cli(
        monkeypatch,
        "power_perf_watt_tool",
        "--power-limit-watts",
        "350",
        "--sample-interval",
        "0.000001",
        "--iterations",
        "100",
        "--energy-counter-calibration",
        str(receipt),
    )

    assert power_perf_watt_tool.main() == 0

    output = capsys.readouterr().out
    assert "Configured power limit: 350.0 W" in output
    assert "Enforced power limit: 300.0 W" in output
    assert "Software power-cap clock event: observed in" in output
    assert "samples (100.0%)" in output
    assert "Power-cap comparison: unavailable" in output
    assert "did not match the configured 350.0 W" in output
    assert "Perf/Watt:" not in output
    _assert_restored(fake_cuda, 350_000)


def test_perf_watt_rechecks_enforced_cap_after_warmup(
    fake_cuda,
    monkeypatch,
    tmp_path,
    capsys,
):
    receipt = tmp_path / "counter-calibration.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "device_uuid": GPU_UUIDS[1],
                "counter_samples": [
                    {"monotonic_s": 0.0, "energy_millijoules": 1_000},
                    {"monotonic_s": 1e-9, "energy_millijoules": 2_000},
                    {"monotonic_s": 2e-9, "energy_millijoules": 3_000},
                    {"monotonic_s": 1.0, "energy_millijoules": 3_000},
                ],
                "maximum_boundary_time_fraction": 0.5,
            }
        ),
        encoding="utf-8",
    )
    enforced_reads = iter([350_000, 300_000, 300_000])

    def read_enforced_limit(handle):
        fake_cuda._assert_open()
        fake_cuda.events.append(("enforced_limit", handle))
        return next(enforced_reads)

    monkeypatch.setattr(
        fake_cuda,
        "nvmlDeviceGetEnforcedPowerLimit",
        read_enforced_limit,
    )
    _set_cli(
        monkeypatch,
        "power_perf_watt_tool",
        "--power-limit-watts",
        "350",
        "--sample-interval",
        "0.000001",
        "--iterations",
        "100",
        "--energy-counter-calibration",
        str(receipt),
    )

    assert power_perf_watt_tool.main() == 0

    output = capsys.readouterr().out
    assert "Configured power limit: 350.0 W" in output
    assert "Enforced power limit: 350.0 W" in output
    assert "Measured start enforced power limit: 300.0 W" in output
    assert "Measured stop enforced power limit: 300.0 W" in output
    assert "Power-cap comparison: unavailable" in output
    assert "measurement start enforced limit 300.0 W did not match" in output
    assert "Perf/Watt:" not in output
    _assert_restored(fake_cuda, 350_000)


def test_power_limit_readback_rejects_an_unapplied_request(fake_cuda):
    fake_cuda.ignore_limit = 300_000
    with power_sampling.PowerSampler([0], interval=1.0, index_kind="logical") as sampler:
        with pytest.raises(RuntimeError, match="power limit read-back failed"):
            with sampler.control_power_limit(0) as set_power_limit:
                set_power_limit(300.0)

    _assert_restored(fake_cuda, 300_000)


def test_perf_watt_without_cap_only_samples_selected_gpu(fake_cuda, monkeypatch):
    _set_cli(monkeypatch, "power_perf_watt_tool")

    power_perf_watt_tool.main()

    sample_events = [event for event in fake_cuda.events if event[0] == "sample"]
    assert len(sample_events) >= 2
    assert set(sample_events) == {("sample", 1)}
    assert [event for event in fake_cuda.events if event[0] != "sample"] == [
        ("init",), ("index", 1), ("shutdown",),
    ]


def test_mig_mps_uses_numeric_remap(fake_cuda, monkeypatch, capsys):
    nvml = fake_cuda
    monkeypatch.setattr(sys, "argv", ["mig_mps_tool", "--device", "0"])

    mig_mps_tool.main()

    assert nvml.events == [
        ("init",), ("index", 1), ("name", 1), ("mig_mode", 1), ("mps", 1), ("shutdown",),
    ]
    assert "Device: 0 (test GPU 1)" in capsys.readouterr().out


def test_mig_mps_keeps_mps_query_instance_specific(fake_cuda, monkeypatch, capsys):
    nvml = fake_cuda
    nvml.has_mig_instance = True
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", MIG_UUID)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(uuid=MIG_UUID[4:]),
    )
    monkeypatch.setattr(sys, "argv", ["mig_mps_tool", "--device", "0"])

    mig_mps_tool.main()

    assert ("mig_mode", 1) in nvml.events
    assert [event for event in nvml.events if event[0] == "mps"] == [("mps", "mig1")]
    assert nvml.sessions == 0
    assert "mode and inventory are for its parent GPU" in capsys.readouterr().out


def test_power_samplers_keep_independent_references_and_index_meanings(fake_cuda):
    nvml = fake_cuda
    with power_sampling.PowerSampler([0], interval=1.0) as physical:
        assert physical.device_handle(0) == 0
        with power_sampling.PowerSampler([0], interval=1.0, index_kind="logical") as logical:
            assert logical.device_handle(0) == 1
            logical.start()
            metrics = logical.stop()
            assert metrics["avg_watts"] == 250.0
            assert metrics["per_device"][0]["gpu_index"] == 0
        assert nvml.sessions == 1
        physical.start()
        assert physical.stop()["avg_watts"] == 150.0
    assert nvml.sessions == 0


def test_full_cuda_nvml_resolution_returns_canonical_identity(fake_cuda, monkeypatch):
    nvml = fake_cuda
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(uuid=GPU_UUIDS[1][4:]),
    )

    nvml.nvmlInit()
    try:
        handle, nvml_uuid = power_sampling.resolve_full_cuda_nvml_device(nvml, 0)
    finally:
        nvml.nvmlShutdown()

    assert handle == 1
    assert nvml_uuid == GPU_UUIDS[1]


def test_precision_sweep_samples_the_visible_logical_gpu(fake_cuda, monkeypatch):
    with monkeypatch.context() as cpu_import:
        cpu_import.setattr(torch.cuda, "is_available", lambda: False)
        from scripts import precision_power_sweep

    monkeypatch.setattr(sys, "argv", ["precision_power_sweep", "--device", "cuda:0", "--modes", "fp16"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    def record_power(*, sampler, **kwargs):
        sampler.start()
        assert sampler.stop()["avg_watts"] == 250.0
        return SimpleNamespace(
            status="success", throughput_tokens_per_s=1.0, latency_ms=0.0,
            avg_power_watts=250.0, sampled_max_power_watts=250.0, tokens_per_joule=None,
            cross_precision_accuracy_status="not_evaluated", notes=[],
        )

    monkeypatch.setattr(precision_power_sweep, "run_precision_mode", record_power)

    precision_power_sweep.main()

    assert {event for event in fake_cuda.events if event[0] == "index"} == {("index", 1)}
    assert fake_cuda.sessions == 0


def test_arithmetic_observer_preserves_physical_identity_and_releases_its_reference(fake_cuda, monkeypatch):
    from core.profiling import gpu_telemetry
    from labs.arithmetic_intensity_b200.kernel_optimization_tool import _NominalGapObserver

    monkeypatch.setattr(gpu_telemetry, "query_gpu_telemetry", lambda *args, **kwargs: {})
    observer = _NominalGapObserver(
        logical_device_index=0, expected_device_uuid=GPU_UUIDS[1], interval_s=1.0,
    )
    try:
        observer.start()
        assert observer.physical_device_index == 1
        assert observer.power_sampler_nvml_device_uuid == GPU_UUIDS[1]
    finally:
        observer.close()
    assert fake_cuda.events.count(("index", 1)) == 1
    assert fake_cuda.sessions == 0

    with pytest.raises(RuntimeError, match="does not match the selected CUDA device UUID"):
        _NominalGapObserver(
            logical_device_index=0, expected_device_uuid=GPU_UUIDS[0], interval_s=1.0,
        )
    assert fake_cuda.sessions == 0
