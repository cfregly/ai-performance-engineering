"""Exercise chapter verification on timed CPU outputs from isolated workers."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.harness import run_benchmarks
from tests.test_e2e_failure_isolation_resume import _write_real_cpu_pair


def _allow_cpu_chapter(monkeypatch: pytest.MonkeyPatch) -> None:
    # Open only the chapter gate. Isolated workers still execute on CPU tensors.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    actual_is_available = run_benchmarks.torch.cuda.is_available

    def chapter_cuda_gate() -> bool:
        if sys._getframe(1).f_code is run_benchmarks._test_chapter_impl.__code__:
            return True
        return actual_is_available()

    monkeypatch.setattr(run_benchmarks.torch.cuda, "is_available", chapter_cuda_gate)
    monkeypatch.setattr(run_benchmarks, "dump_environment_and_capabilities", lambda: None)


@pytest.mark.parametrize("policy", ["write", "preview", "portable-disabled", "unattributed"])
def test_chapter_uses_expectations_for_the_measured_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str,
) -> None:
    chapter = tmp_path / "ch92"
    chapter.mkdir()
    _write_real_cpu_pair(chapter)
    visible_expectations = chapter / "expectations_2x_b200.json"
    visible_data = json.dumps({
        "hardware_key": "2x_b200",
        "examples": {"real_cpu": {"metadata": {"minimum_required_speedup": 2.0}}},
    })
    visible_expectations.write_text(visible_data)
    actual_expectations = chapter / "expectations_cpu.json"
    actual_data = json.dumps({
        "hardware_key": "cpu",
        "examples": {
            "real_cpu": {
                "metrics": {"baseline_time_ms": 0.01, "best_optimized_time_ms": 10.0},
                "metadata": {"optimization_goal": "memory", "minimum_required_speedup": 1.07},
            },
        },
    })
    actual_expectations.write_text(actual_data)
    if policy == "write":
        optimized = chapter / "optimized_real_cpu.py"
        optimized.write_text(optimized.read_text().replace(
            "    def get_optimization_goal(self):",
            "    def get_min_speedup_for_success(self):\n"
            "        return 1.02\n\n"
            "    def get_optimization_goal(self):",
        ))

    _allow_cpu_chapter(monkeypatch)
    monkeypatch.setattr(run_benchmarks, "detect_expectation_key", lambda: "2x_b200", raising=False)
    if policy == "unattributed":
        record_device = run_benchmarks._record_baseline_device

        def hide_measured_cohort(observation, *args, **kwargs):
            record_device(observation, *args, **kwargs)
            observation["hardware_key"] = None

        monkeypatch.setattr(run_benchmarks, "_record_baseline_device", hide_measured_cohort)

    result = run_benchmarks.test_chapter(
        chapter,
        only_examples=["real_cpu"],
        iterations=1,
        warmup=5,
        enforce_environment_validation=False,
        validity_profile="portable",
        allow_portable_expectations_update=policy != "portable-disabled",
        update_expectations=policy != "preview",
    )
    entry, = result["benchmarks"]
    variant, = entry["optimizations"]
    assert variant["comparison_verified"] is True
    assert visible_expectations.read_text() == visible_data
    assert entry["optimization_goal"] == "comparison"
    assert entry["hardware_key"] == (None if policy == "unattributed" else "cpu")
    assert entry["minimum_required_speedup"] == {
        "write": 1.02, "preview": 1.07, "portable-disabled": 1.07, "unattributed": None,
    }[policy]
    outcome = entry["expectation"]
    if policy == "write":
        actual = json.loads(actual_expectations.read_text())
        assert actual["hardware_key"] == "cpu"
        stored, = actual["examples"].values()
        assert stored["provenance"]["hardware_key"] == "cpu"
        assert stored["metadata"]["optimization_goal"] == "comparison"
        assert stored["metadata"]["minimum_required_speedup"] == 1.02
        return
    assert actual_expectations.read_text() == actual_data
    if policy == "preview":
        assert outcome["persisted"] is False
        assert outcome["entry"]["provenance"]["hardware_key"] == "cpu"
        assert "preview only" in outcome["message"]
    elif policy == "portable-disabled":
        assert outcome["status"] == "skipped"
    else:
        assert outcome["status"] == "unavailable"
        assert outcome["persisted"] is False
        assert "no measured hardware cohort" in outcome["message"]


@pytest.mark.parametrize("reverse", [False, True], ids=["fast-first", "slow-first"])
@pytest.mark.parametrize(
    ("winner_floor", "other_goal", "other_offset"),
    [(1.02, "speed", 0), (None, "speed", 0), (1.02, "comparison", 0), (1.02, "comparison", 1)],
    ids=["winner-explicit", "cohort-fallback", "conflicting-goals", "rejected-conflict"],
)
def test_chapter_variant_policy_uses_the_selected_measured_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reverse: bool,
    winner_floor: float | None, other_goal: str, other_offset: int,
) -> None:
    _allow_cpu_chapter(monkeypatch)
    chapter = tmp_path / "ch92"
    chapter.mkdir()
    _write_real_cpu_pair(chapter)
    baseline = chapter / "baseline_real_cpu.py"
    slower_body = "        self.output = (self.input + 1.0).square()\n        for _ in range(512):\n            self.output = self.output + 0.0"
    expression = "        self.output = (self.input + 1.0).square()"
    baseline.write_text(baseline.read_text().replace(expression, slower_body))

    fast = chapter / "optimized_real_cpu.py"
    fast_variant = chapter / "optimized_real_cpu_alpha.py"
    fast.rename(fast_variant)
    template = fast_variant.read_text()
    fast_code = template.replace('return "comparison"', 'return "speed"')
    if winner_floor is not None:
        fast_code = fast_code.replace(
            "    def get_optimization_goal(self):",
            f"    def get_min_speedup_for_success(self):\n        return {winner_floor}\n\n    def get_optimization_goal(self):",
        )
    fast_variant.write_text(fast_code)
    slow = chapter / "optimized_real_cpu_beta.py"
    slow.write_text(
        template.replace('return "comparison"', f'return "{other_goal}"')
        .replace(expression, slower_body + f"\n        self.output = self.output + {other_offset}.0")
        .replace("expected = (self.input + 1.0).square()", f"expected = (self.input + 1.0).square() + {other_offset}.0")
        .replace(
            "    def get_optimization_goal(self):",
            "    def get_min_speedup_for_success(self):\n        return 1000000.0\n\n    def get_optimization_goal(self):",
        )
    )
    expectations = chapter / "expectations_cpu.json"
    stored = json.dumps({
        "hardware_key": "cpu",
        "examples": {"real_cpu": {
            "metrics": {"baseline_time_ms": 0.01, "best_optimized_time_ms": 10.0},
            "metadata": {"optimization_goal": "speed", "minimum_required_speedup": 1.005},
        }},
    })
    expectations.write_text(stored)

    discover = run_benchmarks.discover_benchmarks

    def ordered_discovery(*args, **kwargs):
        return [(path, sorted(variants, reverse=reverse), name) for path, variants, name in discover(*args, **kwargs)]

    monkeypatch.setattr(run_benchmarks, "discover_benchmarks", ordered_discovery)
    conflicting_goals = other_goal != "speed" and not other_offset
    result = run_benchmarks.test_chapter(
        chapter, only_examples=["real_cpu"], iterations=1, warmup=5,
        enforce_environment_validation=False, validity_profile="portable",
        allow_portable_expectations_update=True, update_expectations=conflicting_goals,
    )

    entry, = result["benchmarks"]
    variants = entry["optimizations"]
    assert [variant["file"] for variant in variants] == [path.name for path in sorted([fast_variant, slow], reverse=reverse)]
    by_file = {variant["file"]: variant for variant in variants}
    assert by_file[fast_variant.name]["comparison_verified"] is True
    assert expectations.read_text() == stored
    if other_offset:
        assert by_file[slow.name]["status"] == "failed_verification"
    else:
        assert by_file[slow.name]["comparison_verified"] is True
        assert by_file[fast_variant.name]["speedup"] > by_file[slow.name]["speedup"]

    if conflicting_goals:
        assert entry["status"] == "comparison_unavailable"
        assert "conflicting optimization goals" in entry["error"]
        assert fast_variant.name in entry["error"] and slow.name in entry["error"]
        assert entry["best_speedup"] is None
        assert "entry" not in entry["expectation"]
        return
    assert entry["status"] == "succeeded"
    assert entry["optimization_goal"] == "speed"
    expected_floor = winner_floor if winner_floor is not None else 1.005
    assert entry["minimum_required_speedup"] == expected_floor
    preview = entry["expectation"]["entry"]["metadata"]
    assert preview["best_optimization_file"] == fast_variant.name
    assert preview["minimum_required_speedup"] == expected_floor


@pytest.mark.parametrize(
    ("chapter_name", "optimized_tolerance", "offset", "matching_map", "status"),
    [
        ("ch93", (0.0, 0.0), 2.0, True, "failed_verification"),
        ("ch94", (0.0, 0.0), 0.5, False, "failed_verification"),
        ("ch95", (0.0, 2.0), 0.0, False, "failed_verification"),
        ("ch96", (1e-2, 0.0), 0.0, True, "failed_verification"),
        ("ch97", (0.0, 1.0), 0.5, False, "succeeded"),
        ("ch98", (0.0, 0.0), 0.5, True, "succeeded"),
        ("ch99", (0.0, 0.0), 0.0, False, "comparison_unavailable"),
    ],
    ids=[
        "map-mismatch", "stricter", "looser-absolute", "looser-relative-with-map",
        "equal", "matching-map", "optimized-comparison-unavailable",
    ],
)
def test_chapter_applies_pair_output_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chapter_name: str,
    optimized_tolerance: tuple[float, float], offset: float, matching_map: bool, status: str,
) -> None:
    chapter = tmp_path / chapter_name
    chapter.mkdir()
    _write_real_cpu_pair(chapter)
    baseline = chapter / "baseline_real_cpu.py"
    optimized = chapter / "optimized_real_cpu.py"
    per_output = ', output_tolerances={"output": (0.0, 1.0)}' if matching_map else ""
    for path, tolerance, arm_offset in (
        (baseline, (0.0, 1.0), 0.0),
        (optimized, optimized_tolerance, offset),
    ):
        path.write_text(
            path.read_text()
            .replace(
                "        super().__init__()",
                '        super().__init__()\n        self.story_metadata = {"source": "parent"}',
            )
            .replace("    def setup(self):", "    def setup(self):\n        self.story_metadata = None")
            .replace("(self.input + 1.0).square()", f"(self.input + 1.0).square() + {arm_offset}")
            .replace("output_tolerance=(0.0, 0.0)", f"output_tolerance={tolerance}{per_output}")
            .replace(
                "            enable_memory_tracking=False,",
                "            enable_memory_tracking=False,\n"
                "            pm_sampling_interval=20000,\n"
                "            graph_capture_cheat_ratio_threshold=12.0,\n"
                "            graph_capture_memory_threshold_mb=90.0,",
            )
        )

    unavailable_reason = "The optimized workload needs an output calibration"
    if status == "comparison_unavailable":
        optimized.write_text(optimized.read_text().replace(
            "    allow_cpu = True",
            f"    allow_cpu = True\n    comparison_unavailable_reason = {unavailable_reason!r}",
        ))

    # Allow the chapter control plane to reach its CPU-enabled fixture.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    actual_torch = run_benchmarks.torch

    class ChapterTorch:
        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)

        def __getattr__(self, name):
            return getattr(actual_torch, name)

    monkeypatch.setattr(run_benchmarks, "torch", ChapterTorch())
    monkeypatch.setattr(run_benchmarks, "dump_environment_and_capabilities", lambda: None)
    monkeypatch.setattr(run_benchmarks, "get_gpu_state", lambda **_kwargs: {})
    monkeypatch.setattr(run_benchmarks, "reset_cuda_state", lambda **_kwargs: None)
    monkeypatch.setattr(run_benchmarks, "reset_gpu_state", lambda: None)
    monkeypatch.setattr(run_benchmarks, "clean_build_directories", lambda _path: None)

    result = run_benchmarks.test_chapter(
        chapter,
        only_examples=["real_cpu"],
        iterations=1,
        warmup=5,
        pm_sampling_interval=40000,
        graph_capture_ratio_threshold=15.0,
        graph_capture_memory_threshold_mb=120.0,
        enforce_environment_validation=False,
        validity_profile="portable",
    )

    entry, = result["benchmarks"]
    assert entry["status"] == status, entry
    variant, = entry["optimizations"]
    if status == "comparison_unavailable":
        assert entry["error"] == variant["error"] == unavailable_reason
        assert variant["status"] == status
        assert "timing_configuration" not in variant
        assert "speedup" not in variant
        return
    assert "baseline_story_metadata" not in entry
    assert "story_metadata" not in variant
    for timing in (entry["baseline_timing_configuration"], variant["timing_configuration"]):
        assert timing["applied_config"]["pm_sampling_interval"] == 40000
        assert timing["applied_config"]["graph_capture_cheat_ratio_threshold"] == 15.0
        assert timing["applied_config"]["graph_capture_memory_threshold_mb"] == 120.0
    receipt = variant["verification"]
    optimized_rtol, optimized_atol = optimized_tolerance
    assert receipt["passed"] == (status == "succeeded")
    assert ("speedup" in variant) == receipt["passed"]
    assert variant["comparison_verified"] == receipt["passed"]
    assert (entry["best_speedup"] is not None) == receipt["passed"]
    assert variant["time_ms"] > 0
    assert receipt["baseline_tolerance"]["atol"] == 1.0
    assert receipt["optimized_tolerance"]["rtol"] == optimized_rtol
    assert receipt["optimized_tolerance"]["atol"] == optimized_atol
    if optimized_rtol > 0.0 or optimized_atol > 1.0:
        assert "cannot be looser" in variant["error"]
    elif matching_map:
        assert "rtol" not in receipt and "atol" not in receipt
        assert receipt["output_tolerances"] == {"output": {"rtol": 0.0, "atol": 1.0}}
    else:
        assert receipt["atol"] == optimized_atol
        if status == "failed_verification":
            assert receipt["max_diff"] == pytest.approx(offset)
