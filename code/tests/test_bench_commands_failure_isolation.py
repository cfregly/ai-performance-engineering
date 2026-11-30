"""Continuation-mode failure isolation for the real benchmark command loop."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
import signal
from pathlib import Path

import pytest
from typer.testing import CliRunner

from core.analysis.performance_analyzer import load_benchmark_data
from core.benchmark import bench_commands
from core.benchmark.e2e_sweep import _benchmark_stage_details_from_output, _E2EAbort
from core.harness import run_benchmarks as run_benchmarks_module


def _write_pair(chapter_dir: Path, example: str) -> None:
    chapter_dir.mkdir(parents=True, exist_ok=True)
    source = "def get_benchmark():\n    raise RuntimeError('GPU execution is not used by this test')\n"
    (chapter_dir / f"baseline_{example}.py").write_text(source, encoding="utf-8")
    (chapter_dir / f"optimized_{example}.py").write_text(source, encoding="utf-8")


def _prepare_cuda_hidden_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(bench_commands, "BENCHMARK_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "TEST_FUNCTIONS_AVAILABLE", True)
    monkeypatch.setattr(bench_commands, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(bench_commands, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks_module.torch.cuda, "is_available", lambda: False)


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="requires a POSIX suite alarm")
@pytest.mark.parametrize("exit_on_failure", (False, True))
def test_suite_deadline_stops_remaining_targets_and_retains_partial_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_on_failure: bool,
) -> None:
    bench_root = tmp_path / "bench"
    _write_pair(bench_root / "ch01", "slow")
    _write_pair(bench_root / "ch02", "later")
    _prepare_cuda_hidden_control(monkeypatch)
    attempted = []

    def run_chapter(*, chapter_dir, deadline_checkpoint, **kwargs):
        attempted.append(chapter_dir.name)
        assert chapter_dir.name == "ch01"
        deadline_checkpoint.planned_examples = ["done", "slow", "pending"]
        deadline_checkpoint.results.append({"example": "done", "status": "succeeded"})
        deadline_checkpoint.active_result = {
            "example": "slow", "type": "cuda", "baseline_file": "baseline_slow.py",
            "torchrun_attempt": {"requested_local_world_size": 2, "requested_nodes": "1"},
        }
        signal.pause()  # The configured one-shot alarm must unwind the real suite.
        raise AssertionError("The suite deadline did not interrupt the active chapter")

    monkeypatch.setattr(bench_commands, "test_chapter", run_chapter)
    artifacts = tmp_path / "artifacts"
    options = dict(
        targets=["ch01:slow", "ch02:later"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=1,
        validity_profile="portable",
        artifacts_dir=str(artifacts),
        run_id="suite-deadline-control",
        exit_on_failure=exit_on_failure,
    )
    previous_handler = signal.getsignal(signal.SIGALRM)
    if exit_on_failure:
        with pytest.raises(SystemExit) as stopped:
            bench_commands._execute_benchmarks(**options)
        assert stopped.value.code == 1
    else:
        result = bench_commands._execute_benchmarks(**options)
        assert result["status"] == "timed_out"
        assert result["total_failed"] == result["total_successful"] == 1
    assert signal.getsignal(signal.SIGALRM) == previous_handler
    assert attempted == ["ch01"]

    root = artifacts / "suite-deadline-control"
    payload = json.loads((root / "results/benchmark_test_results.json").read_text())
    assert payload["status"] == "timed_out"
    assert payload["suite_timeout"]["interrupted"] == {"chapter": "ch01", "example": "slow"}
    assert payload["suite_timeout"]["not_run"] == [
        {"chapter": "ch01", "examples": ["pending"]}, {"chapter": "ch02", "examples": ["later"]},
    ]
    completed, interrupted = payload["results"][0]["benchmarks"]
    assert completed == {"example": "done", "status": "succeeded"}
    assert interrupted["example"] == "slow"
    assert interrupted["status"] == "failed_suite_timeout"
    assert interrupted["type"] == "cuda"
    assert interrupted["torchrun_attempt"]["requested_local_world_size"] == 2
    assert interrupted["hardware_key"] is None
    assert datetime.fromisoformat(payload["timestamp"]).utcoffset() == timedelta(0)
    assert datetime.fromisoformat(interrupted["attempt_timestamp"]).utcoffset() == timedelta(0)
    triage = load_benchmark_data(data_file=root / "results/benchmark_test_results.json")
    assert triage["incomplete_runs"][0]["suite_timeout"] == payload["suite_timeout"]
    (diagnostic,) = triage["unattributed_failures"]
    assert diagnostic["status"] == "failed_suite_timeout"
    assert diagnostic["requested_world_size"] == 2
    events = [json.loads(line) for line in (root / "logs/benchmark_events.jsonl").read_text().splitlines()]
    assert [(event["event_type"], event.get("status")) for event in events if event["event_type"] == "run_end"] == [
        ("run_end", "timed_out")
    ]


@pytest.mark.parametrize(
    "mode",
    [
        "ctrl_c",
        "sigterm",
        pytest.param("sighup", marks=pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="requires SIGHUP")),
        "e2e_abort",
    ],
)
def test_suite_interrupt_retains_completed_rows_and_original_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    bench_root = tmp_path / "bench"
    _write_pair(bench_root / "ch01", "slow")
    _write_pair(bench_root / "ch02", "later")
    _prepare_cuda_hidden_control(monkeypatch)
    signum = signal.SIGHUP if mode == "sighup" else signal.SIGTERM
    original_handler = signal.getsignal(signum)

    def abort_e2e(signum, _frame):
        raise _E2EAbort(f"received {signal.Signals(signum).name}")

    def run_chapter(*, chapter_dir, deadline_checkpoint, **_kwargs):
        assert chapter_dir.name == "ch01"
        deadline_checkpoint.results.append({"example": "done", "status": "succeeded"})
        deadline_checkpoint.active_result = {"example": "slow", "type": "python"}
        signal.raise_signal(signal.SIGINT if mode == "ctrl_c" else signum)
        pytest.fail("Suite continued after its cancellation signal")

    monkeypatch.setattr(bench_commands, "test_chapter", run_chapter)
    expected = {"ctrl_c": KeyboardInterrupt, "sigterm": SystemExit, "sighup": SystemExit, "e2e_abort": _E2EAbort}[mode]
    if expected is SystemExit:
        signal.signal(signum, signal.SIG_DFL)
    elif mode == "e2e_abort":
        signal.signal(signum, abort_e2e)
    try:
        with pytest.raises(expected) as stopped:
            bench_commands._execute_benchmarks(
                targets=["ch01:slow", "ch02:later"], bench_root=bench_root,
                profile_type="none", output_format="json", suite_timeout=0,
                validity_profile="portable", artifacts_dir=str(tmp_path / "artifacts"),
                run_id="cancelled",
            )
        if expected is SystemExit:
            assert stopped.value.code == 128 + signum
            assert signal.getsignal(signum) == signal.SIG_DFL
        if mode == "e2e_abort":
            assert str(stopped.value) == "received SIGTERM"
            assert signal.getsignal(signum) == abort_e2e
    finally:
        signal.signal(signum, original_handler)

    source = tmp_path / "artifacts/cancelled/results/benchmark_test_results.json"
    payload = json.loads(source.read_text())
    assert payload["status"] == "interrupted"
    completed, interrupted = payload["results"][0]["benchmarks"]
    assert completed["example"] == "done"
    assert interrupted["status"] == "failed_interrupted"
    assert interrupted["example"] == "slow"
    if expected is SystemExit:
        assert payload["suite_interruption"]["error"] == f"received {signum.name}"
    assert payload["suite_interruption"]["not_run"] == [{"chapter": "ch02", "examples": ["later"]}]
    triage = load_benchmark_data(data_file=source)
    assert triage["incomplete_runs"][0]["status"] == "interrupted"
    assert triage["unattributed_failures"][0]["status"] == "failed_interrupted"


def test_portable_run_start_reports_effective_clock_control_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench_root = tmp_path / "bench"
    chapter_dir = bench_root / "ch01"
    _write_pair(chapter_dir, "portable_control")
    _prepare_cuda_hidden_control(monkeypatch)

    run_start_payloads: list[dict[str, object]] = []
    real_emit_event = bench_commands.emit_event

    def capture_event(event_logger, logger, event_type, **payload):
        if event_type == "run_start":
            run_start_payloads.append(payload)
        return real_emit_event(event_logger, logger, event_type, **payload)

    monkeypatch.setattr(bench_commands, "emit_event", capture_event)
    monkeypatch.setattr(
        bench_commands,
        "test_chapter",
        lambda **_kwargs: {
            "chapter": "ch01",
            "benchmarks": [],
            "manifests": [],
            "summary": {"successful": 0, "failed": 0, "total_skipped": 0},
        },
    )

    result = bench_commands._execute_benchmarks(
        targets=["ch01:portable_control"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        validity_profile="portable",
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="portable_clock_control_provenance",
        exit_on_failure=False,
    )

    assert result["total_failed"] == 0
    assert len(run_start_payloads) == 1
    assert run_start_payloads[0]["validity_profile"] == "portable"
    assert run_start_payloads[0]["gpu_clock_lock_enabled"] is False


def test_bench_run_forwards_explicit_pm_sampling_interval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cli.aisp import app

    bench_root = tmp_path / "bench"
    _write_pair(bench_root / "ch01", "sampling")
    _prepare_cuda_hidden_control(monkeypatch)
    monkeypatch.setenv("VERIFY_ENFORCEMENT_PHASE", "gate")
    intervals = []

    def capture_sampling_interval(**kwargs):
        intervals.append(kwargs["pm_sampling_interval"])
        return {
            "chapter": "ch01",
            "benchmarks": [],
            "manifests": [],
            "summary": {"successful": 0, "failed": 0, "total_skipped": 0},
        }

    monkeypatch.setattr(bench_commands, "test_chapter", capture_sampling_interval)
    arguments = [
        "bench", "run", "--bench-root", str(bench_root), "--targets", "ch01:sampling",
        "--profile", "none", "--validity-profile", "portable",
        "--pm-sampling-interval", "40000", "--format", "json",
        "--artifacts-dir", str(tmp_path / "artifacts"),
    ]
    runner = CliRunner()
    plan = runner.invoke(app, [*arguments, "--dry-run"])
    assert plan.exit_code == 0, plan.output
    assert json.loads(plan.output)["pm_sampling_interval"] == 40000

    invocation = runner.invoke(app, arguments)
    assert invocation.exit_code == 0, invocation.output
    assert intervals == [40000]


def test_continuation_records_one_target_preflight_and_attempts_the_next(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench_root = tmp_path / "bench"
    chapter_dir = bench_root / "ch01"
    _write_pair(chapter_dir, "blocked")
    _write_pair(chapter_dir, "later")
    _prepare_cuda_hidden_control(monkeypatch)

    preflight_calls: list[tuple[set[str], bool]] = []

    def selective_preflight(
        _chapter_dirs,
        chapter_filters,
        *,
        validate_target_overrides=True,
        **_kwargs,
    ):
        examples = {
            example
            for selected in chapter_filters.values()
            for example in selected
        }
        preflight_calls.append((examples, validate_target_overrides))
        if not validate_target_overrides and examples == {"blocked"}:
            return ["ch01: synthetic target preflight failure"]
        return []

    attempted_examples: list[list[str] | None] = []
    real_test_chapter = bench_commands.test_chapter

    def tracking_test_chapter(**kwargs):
        attempted_examples.append(kwargs["only_examples"])
        return real_test_chapter(**kwargs)

    monkeypatch.setattr(
        bench_commands,
        "_preflight_target_coverage_and_assets",
        selective_preflight,
    )
    monkeypatch.setattr(bench_commands, "test_chapter", tracking_test_chapter)

    result = bench_commands._execute_benchmarks(
        targets=["ch01:blocked", "ch01:later"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="target_preflight_isolation",
        exit_on_failure=False,
    )

    assert preflight_calls == [
        ({"blocked", "later"}, True),
        ({"blocked"}, False),
        ({"later"}, False),
    ]
    assert attempted_examples == [["later"]]
    assert result["total_failed"] == 1
    assert result["preflight_failed"] is True
    assert [entry["status"] for entry in result["results"]] == [
        "failed_preflight",
        "skipped",
    ]
    failed_target = result["results"][0]["benchmarks"][0]
    assert failed_target["example"] == "blocked"
    assert failed_target["status"] == "failed_error"
    assert "synthetic target preflight failure" in failed_target["error"]

    persisted = json.loads(Path(result["output_json"]).read_text(encoding="utf-8"))
    assert persisted["results"] == result["results"]
    stage_details = _benchmark_stage_details_from_output(result["output_json"])
    assert stage_details is not None
    assert stage_details["target_outcomes"] == [
        {"target": "ch01:blocked", "status": "failed_error"}
    ]


@pytest.mark.parametrize("split_across_chapters", [False, True])
def test_continuation_records_ordinary_exception_and_attempts_later_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    split_across_chapters: bool,
) -> None:
    bench_root = tmp_path / "bench"
    first_chapter = bench_root / "ch01"
    later_chapter = bench_root / ("ch02" if split_across_chapters else "ch01")
    _write_pair(first_chapter, "first")
    _write_pair(later_chapter, "later")
    _prepare_cuda_hidden_control(monkeypatch)

    attempted: list[tuple[str, list[str] | None]] = []
    real_test_chapter = bench_commands.test_chapter

    def fault_then_real_test_chapter(**kwargs):
        call = (kwargs["chapter_dir"].name, kwargs["only_examples"])
        attempted.append(call)
        if len(attempted) == 1:
            raise RuntimeError("synthetic ordinary chapter failure")
        return real_test_chapter(**kwargs)

    monkeypatch.setattr(bench_commands, "test_chapter", fault_then_real_test_chapter)
    targets = (
        ["ch01:first", "ch02:later"]
        if split_across_chapters
        else ["ch01:first", "ch01:later"]
    )

    result = bench_commands._execute_benchmarks(
        targets=targets,
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id=f"exception_isolation_{int(split_across_chapters)}",
        exit_on_failure=False,
    )

    assert len(attempted) == 2
    assert attempted[0] == ("ch01", ["first"])
    assert attempted[1] == (
        "ch02" if split_across_chapters else "ch01",
        ["later"],
    )
    assert result["total_failed"] == 1
    assert [entry["status"] for entry in result["results"]] == [
        "failed_error",
        "skipped",
    ]
    failed_target = result["results"][0]["benchmarks"][0]
    assert failed_target["example"] == "first"
    assert failed_target["status"] == "failed_error"
    assert failed_target["error"] == "RuntimeError: synthetic ordinary chapter failure"

    persisted = json.loads(Path(result["output_json"]).read_text(encoding="utf-8"))
    assert persisted["results"] == result["results"]


@pytest.mark.parametrize(
    "abort",
    [KeyboardInterrupt(), SystemExit(17), _E2EAbort("synthetic e2e abort")],
)
def test_failure_boundary_does_not_capture_run_level_abort(
    monkeypatch: pytest.MonkeyPatch,
    abort: BaseException,
) -> None:
    def raise_abort(**_kwargs):
        raise abort

    monkeypatch.setattr(bench_commands, "test_chapter", raise_abort)

    with pytest.raises(type(abort)):
        bench_commands._run_test_chapter_with_failure_boundary(isolate_failures=True)


def test_execute_benchmarks_restores_owner_env_markers_after_return_and_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AISP_BENCHMARK_OWNER_RUN_ID", raising=False)
    monkeypatch.delenv("AISP_BENCHMARK_OWNER_PID", raising=False)
    _prepare_cuda_hidden_control(monkeypatch)

    bench_root = tmp_path / "bench_root"
    _write_pair(bench_root / "ch01", "owner_env_demo")
    seen_during_run: dict[str, str | None] = {}

    def record_owner_env(**_kwargs):
        seen_during_run["run_id"] = os.environ.get("AISP_BENCHMARK_OWNER_RUN_ID")
        seen_during_run["pid"] = os.environ.get("AISP_BENCHMARK_OWNER_PID")
        return {
            "chapter": "ch01",
            "status": "completed",
            "benchmarks": [],
            "manifests": [],
            "summary": {
                "total_benchmarks": 0,
                "successful": 0,
                "failed": 0,
                "skipped_hardware": 0,
                "skipped_input": 0,
            },
        }

    monkeypatch.setattr(bench_commands, "test_chapter", record_owner_env)
    result = bench_commands._execute_benchmarks(
        targets=["ch01:owner_env_demo"],
        bench_root=bench_root,
        output_format="json",
        profile_type="none",
        suite_timeout=0,
        artifacts_dir=str(tmp_path / "artifacts"),
        run_id="owner_env_restore_check",
        exit_on_failure=False,
    )
    assert result["run_id"] == "owner_env_restore_check"
    assert seen_during_run == {
        "run_id": "owner_env_restore_check",
        "pid": str(os.getpid()),
    }
    assert "AISP_BENCHMARK_OWNER_RUN_ID" not in os.environ
    assert "AISP_BENCHMARK_OWNER_PID" not in os.environ

    monkeypatch.setenv("AISP_BENCHMARK_OWNER_RUN_ID", "outer-run")
    monkeypatch.setenv("AISP_BENCHMARK_OWNER_PID", "999999")
    with pytest.raises(SystemExit):
        bench_commands._execute_benchmarks(
            targets=["ch01:nonexistent_target"],
            bench_root=bench_root,
            output_format="json",
            profile_type="none",
            suite_timeout=0,
            artifacts_dir=str(tmp_path / "artifacts_exit"),
            run_id="owner_env_restore_exit",
            exit_on_failure=True,
        )
    assert os.environ["AISP_BENCHMARK_OWNER_RUN_ID"] == "outer-run"
    assert os.environ["AISP_BENCHMARK_OWNER_PID"] == "999999"
