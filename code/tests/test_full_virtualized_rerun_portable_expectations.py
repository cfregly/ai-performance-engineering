from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from core.benchmark.expectations import COMPARISON_VERIFICATION_VERSION, ExpectationEntry, ExpectationsStore, RunProvenance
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
        hardware_key="b200",
        allow_portable_expectations_update=False,
    )

    assert action == "queued"
    assert reasons == ["portable_expectation_write_not_allowed"]
    assert details["allow_portable_expectations_update"] is False
    assert not (repo_root / "ch01" / "expectations_b200.json").exists()


def _benchmark_with_candidates(*candidates: dict) -> dict:
    return {
        "example": "performance", "type": "python", "status": "succeeded",
        "baseline_time_ms": 2.0, "optimizations": list(candidates),
    }


def _store_reference(tmp_path: Path, *, version: int | None) -> Path:
    entry = replace(_sample_entry(), comparison_verification_version=version)
    store = ExpectationsStore(tmp_path / "ch01", "b200")
    store.data["examples"][entry.example] = entry.to_dict()
    store.save(force=True)
    return store.path


def _try_write(tmp_path: Path, bench: dict, entry: ExpectationEntry):
    return _write_eligible_expectation(
        repo_root=tmp_path, target="ch01:performance", bench=bench, entry=entry,
        hardware_key="b200", allow_portable_expectations_update=True,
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


def test_portable_rerun_selects_current_evidence_and_stamps_the_written_row(tmp_path: Path) -> None:
    outdated = {**comparison_receipts(), "comparison_verification_version": 2,
                "file": "faster_old.py", "status": "succeeded", "time_ms": 0.5, "speedup": 4.0}
    current = {**comparison_receipts(), "file": "verified.py", "status": "succeeded",
               "time_ms": 0.99, "speedup": 2.0 / 0.99}
    bench = _benchmark_with_candidates(outdated, current)
    assert _best_optimization(bench) is current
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
    action, reasons, _ = _try_write(tmp_path, bench, entry)
    assert (action, reasons) == ("written", [])
    written = ExpectationsStore(tmp_path / "ch01", "b200").get_entry("performance")
    assert written.has_current_comparison
    assert written.best_optimization_file == "verified.py"
    assert written.best_optimized_time_ms == 0.99
