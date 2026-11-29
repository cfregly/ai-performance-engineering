"""CPU driver-path proof for the read-only energy calibration command."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from ch03 import capture_energy_counter_calibration
from core.utils.power_sampling import load_energy_counter_calibration


DEVICE_UUID = "GPU-aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"


def _write_capture_custody_fake(module_dir: Path) -> None:
    module_dir.mkdir()
    (module_dir / "pynvml.py").write_text(
        """
import os
import signal
from pathlib import Path

DEVICE_UUID = "GPU-aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
READINGS = [1000, 1000, 2000, 3000, 4000] + [4000] * 20
READ_INDEX = 0
CONFIGURED_READS = 0
NVML_CLOCK_SM = 0
NVML_CLOCK_MEM = 1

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
    return "CPU-only custody stand-in"

def nvmlDeviceGetPowerManagementLimit(handle):
    global CONFIGURED_READS
    CONFIGURED_READS += 1
    if os.environ["CAPTURE_CUSTODY_MODE"] == "second_signal" and CONFIGURED_READS == 2:
        os.kill(os.getpid(), signal.SIGTERM)
    return 350000

def nvmlDeviceGetEnforcedPowerLimit(handle):
    return 350000

def nvmlDeviceGetApplicationsClock(handle, clock):
    return 1200 if clock == NVML_CLOCK_SM else 1600

def nvmlDeviceGetPersistenceMode(handle):
    return 1

def nvmlDeviceGetTotalEnergyConsumption(handle):
    global READ_INDEX
    mode = os.environ["CAPTURE_CUSTODY_MODE"]
    if mode == "preflight":
        Path(os.environ["CAPTURE_POLL_MARKER"]).write_text("polled", encoding="utf-8")
        raise KeyboardInterrupt
    if READ_INDEX == 15:
        if mode == "read_error":
            raise RuntimeError("synthetic NVML read failure")
        if mode == "clean_eof":
            raise StopIteration
        if mode == "second_signal":
            os.kill(os.getpid(), signal.SIGTERM)
    value = READINGS[READ_INDEX]
    READ_INDEX += 1
    return value
""".lstrip(),
        encoding="utf-8",
    )


def _run_capture_custody_cli(
    *,
    module_dir: Path,
    mode: str,
    output: Path,
    marker: Path,
) -> subprocess.CompletedProcess[str]:
    repo_code = Path(__file__).resolve().parents[1]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath_parts = [str(module_dir), str(repo_code)]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    return subprocess.run(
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
            "--output",
            str(output),
        ],
        cwd=repo_code,
        env={
            **os.environ,
            "CAPTURE_CUSTODY_MODE": mode,
            "CAPTURE_POLL_MARKER": str(marker),
            "PYTHONPATH": os.pathsep.join(pythonpath_parts),
        },
        check=False,
        capture_output=True,
        text=True,
    )


def test_receipt_publish_does_not_overwrite_a_concurrent_capture(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output = tmp_path / "counter-calibration.json"
    original_exists = Path.exists
    precheck_barrier = threading.Barrier(2)
    start_barrier = threading.Barrier(2)

    def synchronized_exists(path: Path) -> bool:
        if path == output:
            precheck_barrier.wait()
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", synchronized_exists)

    def publish(capture_id: str) -> str:
        start_barrier.wait()
        capture_energy_counter_calibration._write_receipt(
            output,
            {"schema_version": 1, "capture_id": capture_id},
        )
        return capture_id

    successes: list[str] = []
    failures: list[Exception] = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(publish, capture_id) for capture_id in ("a", "b")]
        for future in futures:
            try:
                successes.append(future.result())
            except Exception as exc:
                failures.append(exc)

    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], FileExistsError)
    assert json.loads(output.read_text(encoding="utf-8"))["capture_id"] in successes
    pending_path = getattr(failures[0], "pending_path", None)
    assert isinstance(pending_path, Path)
    assert pending_path.parent == tmp_path
    assert json.loads(pending_path.read_text(encoding="utf-8"))["capture_id"] not in successes
    assert list(tmp_path.glob(".counter-calibration.json.*.tmp")) == [pending_path]


def test_receipt_publish_preserves_a_preexisting_file(tmp_path: Path) -> None:
    output = tmp_path / "counter-calibration.json"
    original = b'{"owner": "first capture"}\n'
    output.write_bytes(original)

    failure = None
    try:
        capture_energy_counter_calibration._write_receipt(
            output,
            {"schema_version": 1, "capture_id": "late capture"},
        )
    except FileExistsError as exc:
        failure = exc
    else:
        raise AssertionError("a preexisting receipt was overwritten")

    assert output.read_bytes() == original
    pending_path = getattr(failure, "pending_path", None)
    assert isinstance(pending_path, Path)
    assert json.loads(pending_path.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "capture_id": "late capture",
    }
    assert list(tmp_path.glob(".counter-calibration.json.*.tmp")) == [pending_path]


def test_receipt_publish_retains_fsynced_pending_file_on_link_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output = tmp_path / "counter-calibration.json"

    def reject_link(_source: Path, _destination: Path) -> None:
        raise OSError("hard links unavailable")

    monkeypatch.setattr(os, "link", reject_link)

    with pytest.raises(OSError, match="hard links unavailable") as failure:
        capture_energy_counter_calibration._write_receipt(
            output,
            {"schema_version": 1, "capture_id": "retained pending capture"},
        )

    pending_path = getattr(failure.value, "pending_path", None)
    assert isinstance(pending_path, Path)
    assert not output.exists()
    assert json.loads(pending_path.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "capture_id": "retained pending capture",
    }


def test_capture_cli_prints_the_retained_pending_path(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda device_uuid: device_uuid,
        nvmlDeviceGetUUID=lambda handle: handle,
        nvmlSystemGetDriverVersion=lambda: "CPU-only publication stand-in",
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    monkeypatch.setattr(
        capture_energy_counter_calibration,
        "_iter_energy_samples",
        lambda *_args, **_kwargs: iter(()),
    )
    pending_path = tmp_path / ".receipt.json.retained.tmp"
    pending_path.write_text('{"schema_version": 1}\n', encoding="utf-8")

    def fail_publish(_output: Path, _receipt: dict[str, object]) -> None:
        failure = OSError("synthetic publication failure")
        setattr(failure, "pending_path", pending_path)
        raise failure

    monkeypatch.setattr(
        capture_energy_counter_calibration,
        "_write_receipt",
        fail_publish,
    )

    exit_code = capture_energy_counter_calibration.main(
        [
            "--device-uuid",
            DEVICE_UUID,
            "--poll-interval-seconds",
            "0.001",
            "--maximum-boundary-time-fraction",
            "0.9",
            "--output",
            str(tmp_path / "receipt.json"),
        ]
    )

    assert exit_code == 2
    stderr = capsys.readouterr().err
    assert "synthetic publication failure" in stderr
    assert f"Fsynced pending receipt retained at: {pending_path}" in stderr


def test_capture_validates_destination_before_polling(tmp_path: Path) -> None:
    module_dir = tmp_path / "fake_nvml"
    _write_capture_custody_fake(module_dir)
    blocked_parent = tmp_path / "not-a-directory"
    blocked_parent.write_text("occupied", encoding="utf-8")
    marker = tmp_path / "poll-marker"

    completed = _run_capture_custody_cli(
        module_dir=module_dir,
        mode="preflight",
        output=blocked_parent / "receipt.json",
        marker=marker,
    )

    assert completed.returncode == 2
    assert "destination directory" in completed.stderr.lower()
    assert not marker.exists()


@pytest.mark.parametrize(
    ("mode", "expected_exit", "expected_reason"),
    [
        ("read_error", 1, "nvml_read_error"),
        ("clean_eof", 0, "counter_stream_eof"),
    ],
)
def test_capture_distinguishes_read_failure_from_clean_eof(
    tmp_path: Path,
    mode: str,
    expected_exit: int,
    expected_reason: str,
) -> None:
    module_dir = tmp_path / "fake_nvml"
    _write_capture_custody_fake(module_dir)
    output = tmp_path / "receipt.json"

    completed = _run_capture_custody_cli(
        module_dir=module_dir,
        mode=mode,
        output=output,
        marker=tmp_path / "unused-marker",
    )

    assert completed.returncode == expected_exit, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    calibration = load_energy_counter_calibration(output)
    assert len(payload["counter_samples"]) == 15
    assert payload["capture_metadata"]["stop_reason"] == expected_reason
    assert f"Capture stop reason: {expected_reason}" in completed.stdout
    assert calibration.capture_stop_reason == expected_reason
    if mode == "read_error":
        assert "synthetic NVML read failure" in payload["capture_metadata"][
            "capture_error"
        ]
        assert "synthetic NVML read failure" in completed.stderr
        assert calibration.condition_evidence_status == "incomplete"
        assert "synthetic NVML read failure" in calibration.condition_evidence_reason
    else:
        assert payload["capture_metadata"]["capture_error"] is None
        assert calibration.condition_evidence_status == "captured"
        assert calibration.capture_error is None


def test_second_signal_is_deferred_through_snapshot_and_publication(
    tmp_path: Path,
) -> None:
    module_dir = tmp_path / "fake_nvml"
    _write_capture_custody_fake(module_dir)
    output = tmp_path / "receipt.json"

    completed = _run_capture_custody_cli(
        module_dir=module_dir,
        mode="second_signal",
        output=output,
        marker=tmp_path / "unused-marker",
    )

    assert completed.returncode in {-signal.SIGTERM, 128 + signal.SIGTERM}
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert len(payload["counter_samples"]) == 15
    assert payload["capture_metadata"]["stop_reason"] == "signal:SIGTERM"


def test_capture_cli_writes_an_exact_uuid_loader_usable_receipt(tmp_path: Path) -> None:
    fake_module_dir = tmp_path / "fake_nvml"
    fake_module_dir.mkdir()
    (fake_module_dir / "pynvml.py").write_text(
        """
DEVICE_UUID = "GPU-aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
READINGS = iter([1000, 1000, 2000, 3000, 4000] + [4000] * 10)
NVML_CLOCK_SM = 0
NVML_CLOCK_MEM = 1
CONFIGURED_LIMITS = iter([350000, 360000])
ENFORCED_LIMITS = iter([300000, 310000])
SM_CLOCKS = iter([1200, 1250])
MEMORY_CLOCKS = iter([1600, 1650])
PERSISTENCE_MODES = iter([1, 0])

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

def nvmlDeviceGetPowerManagementLimit(handle):
    return next(CONFIGURED_LIMITS)

def nvmlDeviceGetEnforcedPowerLimit(handle):
    return next(ENFORCED_LIMITS)

def nvmlDeviceGetApplicationsClock(handle, clock):
    if clock == NVML_CLOCK_SM:
        return next(SM_CLOCKS)
    if clock == NVML_CLOCK_MEM:
        return next(MEMORY_CLOCKS)
    raise RuntimeError(f"unexpected clock domain: {clock}")

def nvmlDeviceGetPersistenceMode(handle):
    return next(PERSISTENCE_MODES)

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

    assert completed.returncode == 3, completed.stderr
    assert f"Capturing {DEVICE_UUID}" in completed.stdout
    assert "Qualifying span:" in completed.stdout
    assert "Capture stop reason: operator_keyboard_interrupt" in completed.stdout
    assert "Condition evidence: incomplete" in completed.stdout
    assert "INCOMPLETE: retained receipt condition evidence is incomplete" in (
        completed.stderr
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    calibration = load_energy_counter_calibration(output)
    assert payload["device_uuid"] == DEVICE_UUID
    assert payload["operator_supplied_context"] == {
        "device_settings": "no GPU touched",
        "workload": "CPU-only CLI stand-in",
    }
    assert payload["capture_metadata"]["nvml_driver_version"] == "CPU-only NVML stand-in"
    assert payload["capture_metadata"]["stop_reason"] == "operator_keyboard_interrupt"
    assert payload["comparison_qualification"]["status"] == "not_evaluated"
    opening = payload["device_state_boundaries"]["opening"]
    closing = payload["device_state_boundaries"]["closing"]
    assert opening["configured_power_limit_watts"] == {
        "status": "observed",
        "value": 350.0,
        "source": "nvmlDeviceGetPowerManagementLimit",
    }
    assert opening["enforced_power_limit_watts"]["value"] == 300.0
    assert opening["sm_clock_mhz"]["value"] == 1200
    assert opening["sm_clock_mhz"]["source"] == "nvmlDeviceGetApplicationsClock"
    assert opening["memory_clock_mhz"]["value"] == 1600
    assert opening["persistence_mode_enabled"]["value"] is True
    assert closing["configured_power_limit_watts"]["value"] == 360.0
    assert closing["enforced_power_limit_watts"]["value"] == 310.0
    assert closing["sm_clock_mhz"]["value"] == 1250
    assert closing["memory_clock_mhz"]["value"] == 1650
    assert closing["persistence_mode_enabled"]["value"] is False
    assert len(payload["counter_samples"]) == 15
    assert {
        "monotonic_s",
        "query_started_monotonic_s",
        "query_finished_monotonic_s",
        "energy_millijoules",
    } <= payload["counter_samples"][0].keys()
    assert calibration.device_uuid == DEVICE_UUID
    assert calibration.calibration_observation_span_s >= calibration.minimum_window_s
    assert calibration.condition_evidence_status == "incomplete"
    assert "changed between opening and closing" in calibration.condition_evidence_reason


def test_device_state_labels_unavailable_nvml_values() -> None:
    state = capture_energy_counter_calibration._capture_device_state(
        SimpleNamespace(),
        object(),
    )

    assert state["configured_power_limit_watts"]["status"] == "unavailable"
    assert state["configured_power_limit_watts"]["value"] is None
    assert state["enforced_power_limit_watts"]["status"] == "unavailable"
    assert state["sm_clock_mhz"]["status"] == "unavailable"
    assert state["memory_clock_mhz"]["status"] == "unavailable"
    assert state["persistence_mode_enabled"]["status"] == "unavailable"
    assert all(field["reason"] for field in state.values())


def test_device_state_uses_current_clock_when_application_clock_is_unavailable() -> None:
    nvml = SimpleNamespace(
        NVML_CLOCK_SM=0,
        NVML_CLOCK_MEM=1,
        nvmlDeviceGetClockInfo=lambda _handle, clock: 1200 + clock * 400,
    )

    state = capture_energy_counter_calibration._capture_device_state(nvml, object())

    assert state["sm_clock_mhz"] == {
        "status": "observed",
        "value": 1200,
        "source": "nvmlDeviceGetClockInfo",
    }
    assert state["memory_clock_mhz"] == {
        "status": "observed",
        "value": 1600,
        "source": "nvmlDeviceGetClockInfo",
    }


CAPTURE_SIGNALS = [signal.SIGTERM]
if hasattr(signal, "SIGHUP"):
    CAPTURE_SIGNALS.append(signal.SIGHUP)


@pytest.mark.parametrize("stop_signal", CAPTURE_SIGNALS)
def test_capture_cli_preserves_partial_receipt_on_termination_signal(
    tmp_path: Path,
    stop_signal: signal.Signals,
) -> None:
    fake_module_dir = tmp_path / "fake_nvml"
    fake_module_dir.mkdir()
    (fake_module_dir / "pynvml.py").write_text(
        """
import os
import signal

DEVICE_UUID = "GPU-aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
READINGS = [1000, 1000, 2000, 3000, 4000] + [4000] * 20
READ_INDEX = 0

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
    return "CPU-only signal stand-in"

def nvmlDeviceGetTotalEnergyConsumption(handle):
    global READ_INDEX
    if READ_INDEX == 15:
        os.kill(os.getpid(), getattr(signal, os.environ["CAPTURE_TEST_SIGNAL"]))
    value = READINGS[READ_INDEX]
    READ_INDEX += 1
    return value
""".lstrip(),
        encoding="utf-8",
    )
    output = tmp_path / "partial-counter-calibration.json"
    repo_code = Path(__file__).resolve().parents[1]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath_parts = [str(fake_module_dir), str(repo_code)]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    environment = {
        **os.environ,
        "CAPTURE_TEST_SIGNAL": stop_signal.name,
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
            "workload=CPU-only signal stand-in",
            "--output",
            str(output),
        ],
        cwd=repo_code,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 128 + stop_signal.value, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert len(payload["counter_samples"]) == 15
    assert payload["capture_metadata"]["stop_reason"] == f"signal:{stop_signal.name}"
    assert payload["operator_supplied_context"] == {
        "workload": "CPU-only signal stand-in"
    }
