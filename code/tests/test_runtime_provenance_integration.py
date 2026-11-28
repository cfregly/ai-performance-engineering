"""Runtime identity must belong to the worker that executed the real workload."""

import importlib
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.benchmark.models import BenchmarkRun
from core.benchmark.run_manifest import require_runtime_provenance_parity
from core.benchmark.runtime_comparison import compare_executed_runtime_provenance
from core.utils.chapter_compare_template import get_last_load_error, load_benchmark
from tests.test_evaluation_harness_integration import _benchmark, _harness


@pytest.mark.parametrize("subprocess_mode", [False, True])
def test_harness_result_and_manifest_retain_execution_process(tmp_path, subprocess_mode):
    run = _harness(subprocess_mode=subprocess_mode).benchmark_with_manifest(_benchmark(tmp_path))
    assert not run.result.errors, run.result.errors
    assert run.result.timing.iterations > 0
    runtime = run.result.runtime_provenance
    assert runtime is not None
    assert run.result.execution_process_ids == {0: runtime.process_id}
    assert run.result.local_world_size == 1
    assert run.result.device == "cpu"
    if subprocess_mode:
        assert runtime.process_id != os.getpid()
    else:
        assert runtime.process_id == os.getpid()
    assert run.manifest is not None
    assert run.manifest.runtime_provenance == runtime
    restored = BenchmarkRun.model_validate_json(run.model_dump_json())
    assert restored.result.local_world_size == 1
    assert restored.manifest.runtime_provenance == runtime
    assert require_runtime_provenance_parity(run.manifest, restored.manifest, target="cpu").matches
    for invalid_count in (True, 0, -1, "1", 1.5):
        corrupted = run.model_dump(mode="json")
        corrupted["result"]["local_world_size"] = invalid_count
        with pytest.raises(ValidationError, match="local_world_size"):
            BenchmarkRun.model_validate_json(json.dumps(corrupted))


def test_pair_gate_uses_real_worker_snapshot_and_rejects_drift(tmp_path):
    baseline = _harness().benchmark_with_manifest(_benchmark(tmp_path))
    candidate = _harness(subprocess_mode=True).benchmark_with_manifest(_benchmark(tmp_path))
    assert not baseline.result.errors and not candidate.result.errors
    assert compare_executed_runtime_provenance(baseline, candidate).matches

    # Explicit receipt corruption exercises the admission policy; these values
    # are never presented as observations from a different installed runtime.
    corrupted = candidate.model_copy(deep=True)
    corrupted.result.runtime_provenance.torch_version += "-unexpected"
    corrupted.manifest.runtime_provenance = corrupted.result.runtime_provenance.model_copy(deep=True)
    parity = compare_executed_runtime_provenance(baseline, corrupted)
    assert not parity.matches
    assert "torch_version" in parity.runtime_parity.mismatched_fields
    assert parity.target == "cpu"

    missing = candidate.model_copy(deep=True)
    missing.manifest.runtime_provenance = None
    missing.result.runtime_provenance = None
    parity = compare_executed_runtime_provenance(baseline, missing)
    assert not parity.matches and parity.integrity_failures

    substituted = candidate.model_copy(deep=True)
    substituted.manifest.runtime_provenance = baseline.manifest.runtime_provenance.model_copy(deep=True)
    assert not compare_executed_runtime_provenance(baseline, substituted).matches


@pytest.mark.parametrize(
    ("corruption", "expected_error"),
    [
        ("pid", "Runtime provenance PID does not match the launched benchmark worker"),
        ("device", "Executed child device does not match the dispatched benchmark device"),
    ],
)
def test_subprocess_transport_rejects_corrupted_real_worker_receipt(
    tmp_path, monkeypatch, corruption, expected_error,
):
    """Corrupt only transport data from an actual completed child invocation."""
    real_popen = subprocess.Popen
    corrupted_worker_pids = []

    class CorruptingTransport(real_popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if "core.harness.isolated_runner" not in self.args:
                return
            worker_stdout = kwargs["stdout"]
            read_worker_stdout = worker_stdout.read

            def read_corrupted_stdout():
                assert self.returncode == 0
                stdout = read_worker_stdout().decode("utf-8")
                start = stdout.rindex('{"success"')
                record, end = json.JSONDecoder().raw_decode(stdout[start:])
                assert record["success"], record
                result = json.loads(record["result_json"])
                assert result["runtime_provenance"]["process_id"] == self.pid
                assert result["device"] == "cpu"
                if corruption == "pid":
                    result["runtime_provenance"]["process_id"] = os.getpid()
                else:
                    result["device"] = "cuda:0"
                record["result_json"] = json.dumps(result)
                corrupted_worker_pids.append(self.pid)
                return (stdout[:start] + json.dumps(record) + stdout[start + end:]).encode("utf-8")

            monkeypatch.setattr(worker_stdout, "read", read_corrupted_stdout)

    monkeypatch.setattr(subprocess, "Popen", CorruptingTransport)
    run = _harness(subprocess_mode=True).benchmark_with_manifest(_benchmark(tmp_path))
    assert len(corrupted_worker_pids) == 1
    assert run.result.timing.iterations == 0
    assert any(expected_error in error for error in run.result.errors)


def _write_checkout_probe(root: Path, package: str, helper_value: int) -> Path:
    (root / "core" / "common").mkdir(parents=True)
    package_dir = root / package
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "helper.py").write_text(f"VALUE = {helper_value}\n", encoding="utf-8")
    module = package_dir / f"{package}_benchmark.py"
    module.write_text(textwrap.dedent(f"""\
        from pathlib import Path
        import torch
        from core.benchmark.verification_mixin import VerificationPayloadMixin
        from core.harness.benchmark_harness import BaseBenchmark

        class WorkerProbe(VerificationPayloadMixin, BaseBenchmark):
            allow_cpu = True

            def setup(self):
                from {package} import helper
                self.values = torch.full((8,), helper.VALUE, dtype=torch.float32)
                Path(__file__).with_suffix(".helper").write_text(helper.__file__, encoding="utf-8")

            def benchmark_fn(self):
                self.output = self.values.square()

            def capture_verification_payload(self):
                self._set_verification_payload(
                    inputs={{"values": self.values}}, output=self.output, batch_size=8, parameter_count=0,
                )

        def get_benchmark():
            return WorkerProbe()
        """), encoding="utf-8")
    return module


def test_isolated_worker_prefers_selected_checkout_helpers(tmp_path, monkeypatch):
    package = "aisp_worker_source_probe"
    other_root = tmp_path / "other"
    _write_checkout_probe(other_root, package, helper_value=1)
    module = _write_checkout_probe(tmp_path / "selected", package, helper_value=2)
    monkeypatch.chdir(other_root)
    monkeypatch.setenv("PYTHONPATH", str(other_root))
    benchmark = load_benchmark(module)
    assert benchmark is not None, get_last_load_error()

    run = _harness(subprocess_mode=True).benchmark_with_manifest(benchmark)

    assert not run.result.errors, run.result.errors
    assert Path(module.with_suffix(".helper").read_text(encoding="utf-8")) == module.parent / "helper.py"
    assert (benchmark._subprocess_verify_output == 4).all().item()


def test_loader_rejects_a_cached_package_from_another_checkout(tmp_path, monkeypatch):
    package = "aisp_parent_source_probe"
    other_root = tmp_path / "other"
    _write_checkout_probe(other_root, package, helper_value=1)
    module = _write_checkout_probe(tmp_path / "selected", package, helper_value=2)
    monkeypatch.syspath_prepend(str(other_root))
    helper = importlib.import_module(f"{package}.helper")
    try:
        assert helper.VALUE == 1
        assert load_benchmark(module) is None
        error = get_last_load_error()
        assert error is not None and "already loaded from another source tree" in error
        assert str(other_root) in error and str(module.parent) in error
    finally:
        sys.modules.pop(f"{package}.helper", None)
        sys.modules.pop(package, None)


def test_runtime_collection_occurs_after_work_with_separate_grace(tmp_path, monkeypatch):
    from core.benchmark import run_manifest

    benchmark = _benchmark(tmp_path)
    actual_capture = run_manifest.capture_runtime_provenance
    calls = []

    def delayed_capture():
        assert benchmark.benchmark_calls > 5
        assert benchmark.output is not None
        calls.append(benchmark.benchmark_calls)
        time.sleep(0.3)  # Metadata latency, not fabricated benchmark execution.
        return actual_capture()

    monkeypatch.setattr(run_manifest, "capture_runtime_provenance", delayed_capture)
    harness = _harness()
    harness.config.measurement_timeout_seconds = 0.2
    run = harness.benchmark_with_manifest(benchmark)
    assert not run.result.errors, run.result.errors
    assert run.result.timing.iterations > 0
    assert len(calls) == 1


def test_runtime_collection_rejects_an_exceeded_receipt_budget(tmp_path, monkeypatch):
    from core.benchmark import run_manifest
    from core.harness import benchmark_harness

    actual_capture = run_manifest.capture_runtime_provenance

    def delayed_capture():
        time.sleep(0.15)
        return actual_capture()

    monkeypatch.setattr(run_manifest, "capture_runtime_provenance", delayed_capture)
    monkeypatch.setattr(benchmark_harness, "_RUNTIME_PROVENANCE_TIMEOUT_SECONDS", 0.1)
    run = _harness().benchmark_with_manifest(_benchmark(tmp_path))
    assert run.result.timing.iterations == 0
    assert run.result.errors
    assert run.result.timeout_stage == "runtime_provenance"
    assert run.result.timeout_limit_seconds == 0.1
    assert run.result.timeout_duration_seconds >= 0.1
