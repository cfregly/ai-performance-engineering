from pathlib import Path

from core.analysis.analyze_expectations import classify_entry
from core.benchmark.expectations import select_best_optimization


def test_classify_entry_treats_failed_no_speedup_as_fail(tmp_path: Path) -> None:
    repo_root = tmp_path
    chapter_dir = repo_root / "ch01"
    chapter_dir.mkdir(parents=True)
    (chapter_dir / "baseline_example.py").write_text("print('baseline')\n", encoding="utf-8")
    (chapter_dir / "optimized_example.py").write_text("print('ok')\n", encoding="utf-8")

    benchmark = {
        "example": "flat_speed",
        "status": "failed_no_speedup",
        "best_speedup": 1.02,
        "optimization_goal": "speed",
        "baseline_file": "baseline_example.py",
        "optimizations": [{"file": "optimized_example.py", "status": "succeeded", "speedup": 1.02}],
        "error": "Best speedup 1.02x below required 1.05x threshold for speed-goal benchmark",
    }

    entry = classify_entry(
        chapter_name="ch01",
        benchmark=benchmark,
        artifact_dir="runs/test",
        threshold=1.05,
        repo_root=repo_root,
    )

    assert entry is not None
    assert entry.severity == "fail"
    assert entry.optimization_goal == "speed"


def test_unverified_raw_timing_cannot_rank_or_create_a_speedup_issue(tmp_path: Path) -> None:
    chapter = tmp_path / "ch01"
    chapter.mkdir()
    (chapter / "baseline_example.py").touch()
    (chapter / "optimized_example.py").touch()
    baseline = {
        "example": "raw_timing",
        "status": "succeeded",
        "baseline_time_ms": 10.0,
        "baseline_file": "baseline_example.py",
    }
    variant = {
        "file": "optimized_example.py",
        "status": "succeeded",
        "time_ms": 3.0,
        "memory_mb": 4.0,
        "comparison_verified": False,
    }

    assert select_best_optimization([variant]) is None
    assert select_best_optimization([variant], goal="memory") is None
    unverified = classify_entry(
        "ch01", {**baseline, "optimizations": [variant]}, "runs/test", 1.05, tmp_path,
    )
    assert unverified is not None
    assert unverified.severity == "unverified"
    assert unverified.best_improvement is None

    legacy = {key: value for key, value in variant.items() if key != "comparison_verified"}
    legacy["speedup"] = 10.0 / 3.0
    assert select_best_optimization([legacy]) is None

    entry = classify_entry(
        "ch01",
        {**baseline, "optimizations": [variant], "status": "failed_verification"},
        "runs/test",
        1.05,
        tmp_path,
    )
    assert entry is not None
    assert entry.severity == "fail"
    assert entry.best_improvement is None
