from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from core.benchmark.expectations import COMPARISON_VERIFICATION_VERSION, ExpectationEntry, ExpectationsStore, RunProvenance
from scripts import full_virtualized_rerun as rerun
from scripts.full_virtualized_rerun import (
    _best_optimization,
    _build_entry,
    _canonicalize_state,
    _initialize_state,
    _write_eligible_expectation,
)
from tests.comparison_fixtures import comparison_receipts


def _sample_entry() -> ExpectationEntry:
    return ExpectationEntry(
        example="performance",
        type="python",
        optimization_goal="speed",
        baseline_time_ms=2.0,
        best_optimized_time_ms=1.0,
        provenance=RunProvenance(
            git_commit="deadbeef",
            hardware_key="b200",
            profile_name="none",
            timestamp="2026-03-24T00:00:00+00:00",
            iterations=5,
            warmup_iterations=5,
            execution_environment="virtualized",
            validity_profile="portable",
        ),
    )


def test_portable_rerun_state_tracks_expectation_write_opt_in(tmp_path: Path) -> None:
    state = _initialize_state(
        run_root=tmp_path / "runs",
        queue_root=tmp_path / "queue",
        profile="none",
        suite_timeout=0,
        gpu_sm_clock_mhz=1965,
        gpu_mem_clock_mhz=3996,
        allow_portable_expectations_update=True,
    )

    assert state["allow_portable_expectations_update"] is True
    assert _canonicalize_state({})["allow_portable_expectations_update"] is False


def test_portable_rerun_does_not_write_expectations_without_explicit_opt_in(tmp_path: Path) -> None:
    repo_root = tmp_path
    (repo_root / "ch01").mkdir(parents=True)

    action, reasons, details = _write_eligible_expectation(
        repo_root=repo_root,
        target="ch01:performance",
        bench={"example": "performance", "type": "python"},
        entry=_sample_entry(),
        allow_portable_expectations_update=False,
    )

    assert action == "queued"
    assert reasons == ["portable_expectation_write_not_allowed"]
    assert details["allow_portable_expectations_update"] is False
    assert not (repo_root / "ch01" / "expectations_b200.json").exists()


def _benchmark_with_candidates(*candidates: dict) -> dict:
    return {
        "example": "performance", "type": "python", "status": "succeeded",
        "baseline_time_ms": 2.0, "hardware_key": "b200",
        "optimizations": [{"hardware_key": "b200", **candidate} for candidate in candidates],
    }


def _store_reference(
    tmp_path: Path, *, version: int | None, hardware_key: str = "b200", floor: float | None = None,
) -> Path:
    sample = _sample_entry()
    entry = replace(
        sample, provenance=replace(sample.provenance, hardware_key=hardware_key),
        comparison_verification_version=version,
        minimum_required_speedup=floor,
    )
    store = ExpectationsStore(tmp_path / "ch01", hardware_key)
    store.data["examples"][entry.example] = entry.to_dict()
    store.save(force=True)
    return store.path


def _try_write(tmp_path: Path, bench: dict, entry: ExpectationEntry):
    return _write_eligible_expectation(
        repo_root=tmp_path, target="ch01:performance", bench=bench, entry=entry,
        allow_portable_expectations_update=True,
    )


@pytest.mark.parametrize("evidence", [{}, {**comparison_receipts(), "comparison_verification_version": 2}])
def test_portable_rerun_cannot_write_an_unverified_or_previous_contract_candidate(tmp_path: Path, evidence: dict) -> None:
    path = _store_reference(tmp_path, version=None)
    prior = path.read_bytes()
    variant = {**evidence, "file": "optimized_performance.py", "status": "succeeded", "time_ms": 1.0, "speedup": 2.0}
    bench = _benchmark_with_candidates(variant)
    assert _best_optimization(bench) is None

    forged_entry = replace(_sample_entry(), comparison_verification_version=COMPARISON_VERIFICATION_VERSION)
    action, reasons, _ = _try_write(tmp_path, bench, forged_entry)
    assert (action, reasons) == ("queued", ["missing_current_comparison_evidence"])
    assert path.read_bytes() == prior


def test_portable_writer_holds_invalid_recorded_floor(tmp_path: Path) -> None:
    path = _store_reference(tmp_path, version=COMPARISON_VERIFICATION_VERSION, floor=1.005)
    prior = path.read_bytes()
    bench = _benchmark_with_candidates({
        **comparison_receipts(), "status": "succeeded", "time_ms": 1.0, "speedup": 2.0,
    })
    bench["minimum_required_speedup"] = "1.02"
    entry = replace(_sample_entry(), comparison_verification_version=COMPARISON_VERIFICATION_VERSION)

    action, reasons, _ = _try_write(tmp_path, bench, entry)

    assert (action, reasons) == ("queued", ["invalid_minimum_required_speedup"])
    assert path.read_bytes() == prior


def test_portable_rerun_selects_current_evidence_and_stamps_the_written_row(tmp_path: Path) -> None:
    outdated = {**comparison_receipts(), "comparison_verification_version": 2,
                "file": "faster_old.py", "status": "succeeded", "time_ms": 0.5, "speedup": 4.0}
    current = {**comparison_receipts(), "file": "verified.py", "status": "succeeded",
               "time_ms": 0.99, "speedup": 2.0 / 0.99}
    bench = _benchmark_with_candidates(outdated, current)
    assert _best_optimization(bench)["file"] == current["file"]
    entry = _build_entry(
        bench=bench, best_opt=current, hardware_key="b200", profile_name="none", git_commit="measured",
        execution_environment="virtualized", dmi_product_name=None,
        validity_profile="portable", iterations=5, warmup_iterations=2,
    )
    assert entry.has_current_comparison

    historical_path = _store_reference(tmp_path, version=2)
    prior = historical_path.read_bytes()
    action, reasons, details = _try_write(tmp_path, bench, entry)
    assert (action, reasons) == ("queued", ["advisory_expectation"])
    assert "old_score" not in details
    assert historical_path.read_bytes() == prior

    _store_reference(tmp_path, version=COMPARISON_VERIFICATION_VERSION)
    substituted = replace(entry, best_optimized_time_ms=0.5)
    action, reasons, _ = _try_write(tmp_path, bench, substituted)
    assert (action, reasons) == ("queued", ["expectation_measurement_mismatch"])
    substituted_hardware = replace(entry, provenance=replace(entry.provenance, hardware_key="2x_b200"))
    action, reasons, details = _try_write(tmp_path, bench, substituted_hardware)
    assert (action, reasons) == ("queued", ["expectation_measurement_mismatch"])
    assert "expectation_path" not in details
    action, reasons, _ = _try_write(tmp_path, bench, entry)
    assert (action, reasons) == ("written", [])
    written = ExpectationsStore(tmp_path / "ch01", "b200").get_entry("performance")
    assert written.has_current_comparison
    assert written.best_optimization_file == "verified.py"
    assert written.best_optimized_time_ms == 0.99


@pytest.mark.parametrize(
    ("baseline_key", "optimized_key", "diagnostic", "floor_mode"),
    [
        ("b200", "b200", None, "archive"),
        ("b200", "b200", None, "explicit"),
        ("b200", "b200", None, "null"),
        ("b200", "b200", None, "no_floor"),
        (None, "b200", "baseline has no measured hardware cohort", "archive"),
        ("b200", None, "same measured hardware cohort as the baseline", "archive"),
        ("b200", "2x_b200", "same measured hardware cohort as the baseline", "archive"),
        ("../../unexpected", "../../unexpected", "baseline has no measured hardware cohort", "archive"),
        ("unavailable", "unavailable", "baseline has no measured hardware cohort", "archive"),
    ],
    ids=[
        "one-gpu-on-two-gpu-host", "explicit-floor", "null-floor", "no-default-floor", "missing-baseline",
        "missing-optimization", "disagreement", "invalid-key", "unknown",
    ],
)
def test_portable_worker_promotes_only_a_proven_measured_hardware_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    baseline_key: str | None, optimized_key: str | None, diagnostic: str | None, floor_mode: str,
) -> None:
    repo_root = tmp_path / "code"
    queue_root = tmp_path / "queue"
    run_root = tmp_path / "runs"
    queue_root.mkdir()
    single_floor = None if floor_mode == "no_floor" else 1.005
    single = _store_reference(repo_root, version=COMPARISON_VERIFICATION_VERSION, floor=single_floor)
    dual = _store_reference(repo_root, version=COMPARISON_VERIFICATION_VERSION, hardware_key="2x_b200", floor=1.07)
    prior = {path: path.read_bytes() for path in (single, dual)}
    monkeypatch.setattr(rerun, "__file__", str(repo_root / "scripts" / "full_virtualized_rerun.py"))
    monkeypatch.setattr(rerun, "detect_expectation_key", lambda: "2x_b200")
    monkeypatch.setattr(rerun, "_git_commit", lambda root: "measured-commit")
    monkeypatch.setattr(rerun, "detect_execution_environment", lambda: SimpleNamespace(kind="virtualized"))
    queue = _initialize_state(
        run_root=run_root, queue_root=queue_root, profile="none", suite_timeout=0,
        gpu_sm_clock_mhz=1965, gpu_mem_clock_mhz=3996, allow_portable_expectations_update=True,
    )
    queue["pending_targets"] = ["ch01:performance"]
    paths = rerun._queue_paths(queue_root)
    paths["state"].write_text(json.dumps(queue), encoding="utf-8")

    def write_measured_fixture(cmd, *, cwd, log_path):
        assert cwd == repo_root
        artifact = Path(cmd[cmd.index("--artifacts-dir") + 1]) / cmd[cmd.index("--run-id") + 1]
        results = artifact / "results" / "benchmark_test_results.json"
        results.parent.mkdir(parents=True)
        candidate = {
            **comparison_receipts(), "file": "optimized_performance.py", "status": "succeeded",
            "time_ms": 0.99, "speedup": 2.0 / 0.99, "hardware_key": optimized_key,
        }
        bench = _benchmark_with_candidates(candidate)
        bench.update(hardware_key=baseline_key, validity_profile="portable")
        if floor_mode == "explicit":
            bench["minimum_required_speedup"] = 1.02
        elif floor_mode == "null":
            bench["minimum_required_speedup"] = None
        results.write_text(json.dumps({
            "hardware_key": "2x_b200", "results": [{"chapter": "ch01", "benchmarks": [bench]}],
        }), encoding="utf-8")
        return 0

    monkeypatch.setattr(rerun, "_run_command", write_measured_fixture)
    monkeypatch.setattr(sys, "argv", ["full_virtualized_rerun", "run-worker", "--queue-root", str(queue_root)])
    if diagnostic is not None:
        def unexpected_store(*_args, **_kwargs):
            pytest.fail("An unattributed measurement tried to open an expectation store")

        monkeypatch.setattr(rerun, "ExpectationsStore", unexpected_store)

    assert rerun.main() == 0

    assert dual.read_bytes() == prior[dual], "the visible-inventory expectation file was overwritten"
    assert set((repo_root / "ch01").glob("expectations_*.json")) == {single, dual}
    if diagnostic is None:
        assert single.read_bytes() != prior[single]
        entry = ExpectationsStore(repo_root / "ch01", "b200").get_entry("performance")
        assert entry.provenance.hardware_key == "b200"
        assert entry.best_optimized_time_ms == 0.99
        assert entry.minimum_required_speedup == (1.02 if floor_mode == "explicit" else single_floor)
        (write,) = [json.loads(line) for line in paths["writes"].read_text().splitlines()]
        assert Path(write["expectation_path"]) == single
        assert write["measured_hardware_key"] == "b200"
    else:
        assert single.read_bytes() == prior[single]
        (problem,) = [json.loads(line) for line in paths["problems"].read_text().splitlines()]
        assert problem["queue_reasons"] == ["hardware_cohort_unavailable"]
        assert diagnostic in problem["hardware_attribution_error"]
        assert "expectation_path" not in problem
