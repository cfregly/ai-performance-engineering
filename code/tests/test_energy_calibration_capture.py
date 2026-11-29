"""CPU driver-path proof for the read-only energy calibration command."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from core.utils.power_sampling import load_energy_counter_calibration


DEVICE_UUID = "GPU-aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"


def test_capture_cli_writes_an_exact_uuid_loader_usable_receipt(tmp_path: Path) -> None:
    fake_module_dir = tmp_path / "fake_nvml"
    fake_module_dir.mkdir()
    (fake_module_dir / "pynvml.py").write_text(
        """
DEVICE_UUID = "GPU-aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
READINGS = iter([1000, 1000, 2000, 3000, 4000] + [4000] * 10)

def nvmlInit():
    return None

def nvmlShutdown():
    return None

def nvmlDeviceGetHandleByUUID(device_uuid):
    if device_uuid != DEVICE_UUID:
        raise RuntimeError(f"unexpected UUID: {device_uuid}")
    return device_uuid

def nvmlDeviceGetUUID(handle):
    return handle

def nvmlSystemGetDriverVersion():
    return "CPU-only NVML stand-in"

def nvmlDeviceGetTotalEnergyConsumption(handle):
    try:
        return next(READINGS)
    except StopIteration as exc:
        raise KeyboardInterrupt from exc
""".lstrip(),
        encoding="utf-8",
    )
    output = tmp_path / "counter-calibration.json"
    repo_code = Path(__file__).resolve().parents[1]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath_parts = [str(fake_module_dir), str(repo_code)]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(pythonpath_parts),
    }

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ch03.capture_energy_counter_calibration",
            "--device-uuid",
            DEVICE_UUID,
            "--poll-interval-seconds",
            "0.001",
            "--maximum-boundary-time-fraction",
            "0.9",
            "--condition",
            "workload=CPU-only CLI stand-in",
            "--condition",
            "device_settings=no GPU touched",
            "--output",
            str(output),
        ],
        cwd=repo_code,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert f"Capturing {DEVICE_UUID}" in completed.stdout
    assert "Qualifying span:" in completed.stdout
    payload = json.loads(output.read_text(encoding="utf-8"))
    calibration = load_energy_counter_calibration(output)
    assert payload["device_uuid"] == DEVICE_UUID
    assert payload["observation_conditions"]["workload"] == "CPU-only CLI stand-in"
    assert payload["observation_conditions"]["nvml_driver_version"] == (
        "CPU-only NVML stand-in"
    )
    assert len(payload["counter_samples"]) == 15
    assert {
        "monotonic_s",
        "query_started_monotonic_s",
        "query_finished_monotonic_s",
        "energy_millijoules",
    } <= payload["counter_samples"][0].keys()
    assert calibration.device_uuid == DEVICE_UUID
    assert calibration.calibration_observation_span_s >= calibration.minimum_window_s
